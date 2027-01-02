"""Delegated turn entry for the hermes-agy ACP provider.

Admission runs before any child is spawned. Permission workers stay inside
``session_proc``. Mid-turn steers are sent to the active ACP session via a
concurrent ``session/prompt`` request (never ``session/steer``); when no
prompt is steerable, steer text is recorded and returned to Hermes so the core
requeues it.

The turn's projected transcript rows come from ``event_projector`` through
``session_proc``. They are scrubbed for storage, spliced into the caller's
message list, and flushed before the session binding is written, so a binding
never names a turn that was not persisted.
"""

from __future__ import annotations

import copy
import logging
import math
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any

from agent.interrupt_control import register_delegated_interrupt_hooks
from agent.turn_recovery import activate_delegated_runtime_fallback

try:
    from .acp_client import AcpWriteUncertainError
except ImportError:
    from acp_client import AcpWriteUncertainError

try:
    from .approval_policy import (
        admit,
        is_background_review_attempt,
        is_ephemeral_turn,
        is_native_background_review,
    )
except ImportError:
    from approval_policy import (
        admit,
        is_background_review_attempt,
        is_ephemeral_turn,
        is_native_background_review,
    )

try:
    from .errors import (
        AcpRejectedError,
        AgyAcpError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        CallerKindRefusedError,
        LoginBoundaryPersistenceError,
        LoginUnavailable,
        classify_error_text,
        classify_native_failure_text,
        classify_native_warning,
        is_auth_failure_text,
        native_warning_reset_seconds,
    )
except ImportError:
    from errors import (
        AcpRejectedError,
        AgyAcpError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        CallerKindRefusedError,
        LoginBoundaryPersistenceError,
        LoginUnavailable,
        classify_error_text,
        classify_native_failure_text,
        classify_native_warning,
        is_auth_failure_text,
        native_warning_reset_seconds,
    )

try:
    from . import login_accounts as _login_accounts
except ImportError:
    import login_accounts as _login_accounts

from agent.delegated_mcp_scope import derive_caller_kind

try:
    from .history_seed import seed_turn
except ImportError:
    from history_seed import seed_turn

try:
    from .prompt_blocks import apply_history_seed, build_acp_prompt
except ImportError:
    from prompt_blocks import apply_history_seed, build_acp_prompt

try:
    from .mcp_attach import attachment_secrets
except ImportError:
    from mcp_attach import attachment_secrets

try:
    from .session_config import resolve_prompt_timeout
except ImportError:
    from session_config import resolve_prompt_timeout

try:
    from .session_proc import (
        PROMPT_TIMEOUT,
        TransportSignal,
        active_turn,
        cancel,
        clear_binding,
        close_session as close_proc,
        compact_session,
        ensure,
        fork_session,
        get_session_tier,
        list_commands,
        mark_login_history_crossed,
        persist_binding,
        prompt,
        resolve_configured_max_timeout,
        steer as steer_proc,
        _accepted_stop_reason,
    )
except ImportError:
    from session_proc import (
        PROMPT_TIMEOUT,
        TransportSignal,
        active_turn,
        cancel,
        clear_binding,
        close_session as close_proc,
        compact_session,
        ensure,
        fork_session,
        get_session_tier,
        list_commands,
        mark_login_history_crossed,
        persist_binding,
        prompt,
        resolve_configured_max_timeout,
        steer as steer_proc,
        _accepted_stop_reason,
    )

try:
    from .turn_accounting import (
        apply_output_hooks,
        consume_user_interrupt,
        map_legacy_usage,
        record_turn_usage,
        redact_projected_messages,
        run_post_turn_hooks,
        scrub_exact_text,
    )
except ImportError:
    from turn_accounting import (
        apply_output_hooks,
        consume_user_interrupt,
        map_legacy_usage,
        record_turn_usage,
        redact_projected_messages,
        run_post_turn_hooks,
        scrub_exact_text,
    )

__all__ = [
    "activate_fallback",
    "close_session",
    "compact_session",
    "requeued_steers",
    "run_turn",
]

logger = logging.getLogger(__name__)

_STOP_NOTICES = {
    "max_tokens": "Antigravity stopped this turn because it hit the output token limit.",
    "max_turn_requests": "Antigravity stopped this turn because it hit the request limit.",
    "refusal": "Antigravity refused to continue this turn.",
}


def _current_user_texts(user_message: Any, original_user_message: Any) -> set[str]:
    """Normalized text candidates for the current user turn's trailing row."""
    texts: set[str] = set()
    if isinstance(user_message, (str, list)):
        texts.add(_message_content_text(user_message))
    if isinstance(original_user_message, list):
        texts.add(_message_content_text(original_user_message))
    elif isinstance(original_user_message, str) and original_user_message:
        texts.add(_message_content_text(original_user_message))
    if not texts:
        texts.add("")
    return texts


def _prior_transcript_present(
    messages: Any, user_message: Any, original_user_message: Any = ""
) -> bool:
    """True when ``messages`` carries rows older than the current user turn.

    The current user row may trail ``messages`` with multimodal list content or
    with notes appended to the effective message. It is trimmed only when the
    last row is a ``user`` row whose normalized content matches the normalized
    effective message or the normalized original message; older assistant,
    tool, system or user rows are never discarded by text equality.
    """
    if not isinstance(messages, (list, tuple)):
        return bool(messages)
    rows = list(messages)
    if not rows:
        return False
    last = rows[-1]
    if (
        isinstance(last, dict)
        and str(last.get("role") or "").strip().lower() == "user"
        and _message_content_text(last.get("content"))
        in _current_user_texts(user_message, original_user_message)
    ):
        rows = rows[:-1]
    return bool(rows)


def _message_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _cold_boundary_notice(ensured: Any, reason: str) -> str:
    proc = getattr(ensured, "proc", None)
    label = str(getattr(proc, "login_label", "") or "")
    target = label or "the selected login"
    if reason == "login_root_changed":
        return (
            f"Login account changed for this session ({target}); starting cold "
            "without carrying the prior transcript."
        )
    if reason == "history_crossed":
        return (
            f"Prior transcript was not carried into this new cold session on {target} "
            "because this session's prior login history is unproven or belongs to "
            "another login."
        )
    return (
        "Prior transcript was not carried into this new cold session because its "
        "login identity could not be verified."
    )


def _emit_public_warning(agent: Any, message: str) -> None:
    """Surface a stop-reason notice through public callbacks only."""
    if agent is None or not message:
        return
    callback = getattr(agent, "status_callback", None)
    if callable(callback):
        try:
            callback("warn", message)
            return
        except Exception:
            logger.debug("status callback did not accept the stop notice", exc_info=True)
    notice = getattr(agent, "notice_callback", None)
    if callable(notice):
        try:
            notice(message)
        except Exception:
            logger.debug("notice callback did not accept the stop notice", exc_info=True)

_DEFAULT_CLOSE_PROC = close_proc
_DEFAULT_PROMPT = prompt
_DEFAULT_PROMPT_TIMEOUT = PROMPT_TIMEOUT
_STEER_LIMIT = 32
requeued_steers: list[str] = []

_CHECKPOINT_BLOCKED = (
    "BLOCKED_MISSING_PREREQUISITE: required pre-compress checkpoint unavailable: "
    "agy_acp_delegated owns the authoritative thread and compacts it "
    "without a truthful pre-compaction transcript boundary"
)

_RATE_REASONS = frozenset({"rate_limit", "billing", "upstream_rate_limit", "overloaded"})
_RPC_REJECT = frozenset({-32601, -32602, "-32601", "-32602"})
_ACP_STARTUP_METHODS = frozenset(
    {
        "initialize",
        "session/new",
        "session/resume",
        "session/load",
        "session/set_model",
        "session/set_config_option",
    }
)


def run_turn(
    agent: Any,
    user_message: str = "",
    original_user_message: str = "",
    messages: Any = (),
    effective_task_id: str | None = None,
    should_review_memory: bool = False,
    turn_id: str | None = None,
) -> dict:
    """Run one delegated turn. Accepts the delegated-runtime positional and keyword forms."""
    del effective_task_id
    if getattr(agent, "compression_checkpoint_required", False) is True:
        # ``agy`` owns the thread and compacts it itself. A pre-compaction
        # transcript boundary Hermes never observed cannot be promised, so the
        # turn stops before a child is spawned rather than reporting a false one.
        raise RuntimeError(_CHECKPOINT_BLOCKED)
    copied = _copy_messages(messages)
    ephemeral = is_ephemeral_turn(agent)
    is_review = is_native_background_review(agent)
    try:
        admit(agent, on_refuse_close=close_proc)
    except CallerKindRefusedError as exc:
        return _refusal(exc, copied)

    def _request_steer(text: str) -> bool:
        try:
            if steer_proc(agent, text):
                return True
        except AcpWriteUncertainError:
            logger.warning("delegated steer write delivery is uncertain; not requeuing")
            return True
        except Exception:
            logger.debug("delegated steer failed; falling back to requeue", exc_info=True)
        _remember_steer(text)
        return False

    dispose = register_delegated_interrupt_hooks(
        agent,
        request_interrupt=lambda: cancel(agent),
        request_steer=_request_steer,
    )
    turn_proc: Any = None
    try:
        with active_turn(agent, close_on_exit=ephemeral):
            try:
                model = getattr(agent, "model", None)
                prior_present = _prior_transcript_present(
                    copied, user_message, original_user_message
                )
                ensured = ensure(
                    agent, model=model, history_present=prior_present
                )
                turn_proc = ensured.proc
                login_notice = str(getattr(ensured, "login_notice", "") or "")
                if login_notice:
                    _emit_public_warning(agent, login_notice)
                plain, blocks = build_acp_prompt(user_message)
                if ensured.is_new_session and not is_review:
                    seed_allowed = (
                        getattr(ensured, "history_seed_allowed", True) is not False
                    )
                    seed_reason = str(
                        getattr(ensured, "seed_blocked_reason", "") or ""
                    )
                    if not seed_allowed and (
                        seed_reason == "login_root_changed" or prior_present
                    ):
                        _emit_public_warning(
                            agent, _cold_boundary_notice(ensured, seed_reason)
                        )
                        with suppress(Exception):
                            mark_login_history_crossed(agent)
                    if seed_allowed:
                        secrets = attachment_secrets(ensured.proc.attachment or {})
                        seed = seed_turn(plain, list(copied), extra_secrets=secrets)
                        if seed:
                            blocks = apply_history_seed(blocks, seed)
                turn_timeout, from_config = _resolve_turn_timeout_info()
                if prompt is _DEFAULT_PROMPT:
                    turn_max_timeout = (
                        resolve_configured_max_timeout() if from_config else None
                    )
                    outcome = prompt(
                        agent,
                        ensured.proc,
                        blocks,
                        timeout=turn_timeout,
                        max_timeout=turn_max_timeout,
                    )
                else:
                    outcome = prompt(agent, ensured.proc, blocks, timeout=turn_timeout)
                # A warning-only "completed" turn whose whole reply is agy's own
                # one-line ⚠ quota wall / sign-out notice is a failed turn, never
                # an assistant answer.
                warning = _native_warning_exception(outcome, ensured.proc, agent)
                if warning is not None:
                    warning._api_calls = 1
                    return _failure(warning, copied, agent=agent, proc=ensured.proc)
                live = messages if isinstance(messages, list) else copied
                return _success(
                    live,
                    outcome,
                    agent,
                    proc=ensured.proc,
                    original_user_message=original_user_message or user_message,
                    should_review_memory=should_review_memory,
                    turn_id=turn_id,
                )
            except Exception as exc:
                return _failure(exc, copied, agent=agent, proc=turn_proc)
    finally:
        dispose()
        if ephemeral:
            # Teardown must not replace the turn's result or error.
            with suppress(Exception):
                if close_proc is _DEFAULT_CLOSE_PROC:
                    if turn_proc is not None:
                        close_proc(agent, proc=turn_proc)
                else:
                    close_proc(agent)


def close_session(agent: Any) -> None:
    """Idempotent teardown delegated to the process owner."""
    close_proc(agent)


def activate_fallback(agent: Any, result: dict[str, Any]) -> bool:
    """Delegate fallback activation to core unless the current turn already ran tools.

    Hermes's delegated-runtime fallback discards the failed turn's returned
    ``result`` and retries the user prompt from ``s.messages``. Once the
    current turn has observed tool activity, refusing automatic same-turn
    fallback lets Hermes preserve the partial tool rows and emit
    ``PARTIAL_FAILED_TURN_NOTICE`` instead of blindly replaying side effects.
    """
    if is_background_review_attempt(agent):
        return False
    if isinstance(result, dict):
        if result.get("partial_tool_activity"):
            return False
        # Login loss / quota exhaustion is the operator's call (wait or switch
        # explicitly), never a cold automatic model switch. Structural: the
        # error text of login_unavailable:quota itself contains "quota".
        if result.get("login_recovery") is not None:
            return False
        error = result.get("error")
        if isinstance(error, str):
            code = error.strip()
            if code.startswith("login_unavailable:") or code == "login_accounts_invalid":
                return False
            if code == "login_boundary_unpersisted":
                return False
    return bool(activate_delegated_runtime_fallback(agent, result))


def _remember_steer(text: str) -> None:
    """Keep a bounded record of steer text Hermes will requeue itself."""
    if not isinstance(text, str):
        return
    requeued_steers.append(text)
    extra = len(requeued_steers) - _STEER_LIMIT
    if extra > 0:
        del requeued_steers[:extra]


def _success(
    messages: Any,
    outcome: dict,
    agent: Any = None,
    *,
    proc: Any = None,
    original_user_message: str = "",
    should_review_memory: bool = False,
    turn_id: str | None = None,
) -> dict:
    """Fold one finished prompt into the caller's transcript, accounting, and binding."""
    payload = outcome if isinstance(outcome, dict) else {}
    raw_text = payload.get("final_response", "")
    if not isinstance(raw_text, str):
        raw_text = "" if raw_text is None else str(raw_text)
    projected = _projected_rows(payload.get("projected_messages"), raw_text)
    tool_iterations = _tool_iterations(payload.get("tool_iterations"))
    stop_reason = payload.get("stop_reason", "")
    outcome_interrupted = bool(payload.get("interrupted")) or stop_reason == "cancelled"
    user_interrupted, interrupt_message = consume_user_interrupt(agent, active=True)
    interrupted = bool(outcome_interrupted or user_interrupted)
    hook_out = apply_output_hooks(
        agent, projected, raw_text, interrupted=interrupted, turn_id=turn_id
    )
    # An echoed forwarded MCP credential must not reach post-turn hooks
    # (external memory sync) or the caller's result, and the in-place
    # transcript scrub does not touch the returned strings.
    secrets = _attachment_secrets(proc)
    final_text = scrub_exact_text(hook_out.final_response, secrets)
    pre_transform_response = (
        scrub_exact_text(hook_out.pre_transform_response, secrets)
        if isinstance(hook_out.pre_transform_response, str)
        else hook_out.pre_transform_response
    )
    raw_pending_steer = payload.get("pending_steer")
    pending_steer = (
        scrub_exact_text(raw_pending_steer, secrets)
        if isinstance(raw_pending_steer, str) and raw_pending_steer.strip()
        else None
    )
    redact_projected_messages(projected, extra_secrets=secrets)
    messages_out = messages if isinstance(messages, list) else _copy_messages(messages)
    _merge_leading_steers(
        messages_out,
        payload.get("leading_steers"),
        extra_secrets=secrets,
    )
    messages_out.extend(projected)
    persisted = _persist_turn(agent, messages_out)
    _persist_binding(agent, proc, persisted)
    usage_summary = record_turn_usage(
        agent,
        payload.get("usage"),
        context_used=payload.get("context_used"),
        context_window=payload.get("context_window"),
    )
    legacy_usage = map_legacy_usage(payload.get("usage"))
    run_post_turn_hooks(
        agent,
        messages=messages_out,
        original_user_message=original_user_message,
        final_response=final_text,
        tool_iterations=tool_iterations,
        interrupted=interrupted,
        error=None,
        should_review_memory=bool(should_review_memory),
    )
    session_title = _session_title(agent, payload.get("session_title"))
    result: dict[str, Any] = {
        "final_response": final_text,
        "messages": messages_out,
        "api_calls": 1,
        "interrupted": interrupted,
        "completed": not interrupted,
        "partial": interrupted,
        "error": None,
    }
    if interrupt_message is not None:
        result["interrupt_message"] = interrupt_message
    if hook_out.response_transformed:
        result["response_transformed"] = True
        result["pre_transform_response"] = pre_transform_response
    if legacy_usage is not None:
        result["usage"] = legacy_usage
    if isinstance(usage_summary, dict):
        for key, value in usage_summary.items():
            result[key] = value
    if persisted:
        result["agent_persisted"] = True
    if session_title:
        result["session_title"] = session_title
    if pending_steer:
        result["pending_steer"] = pending_steer
    accepted_stop = _accepted_stop_reason(stop_reason, secrets)
    if accepted_stop:
        result["stop_reason"] = accepted_stop
    notice = _STOP_NOTICES.get(accepted_stop) if accepted_stop else None
    if notice:
        result["partial"] = True
        _emit_public_warning(agent, notice)
    return result


def _normalize_leading_steers(raw: Any, extra_secrets: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return ()
    cleaned: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            text = item.strip()
            cleaned.append(scrub_exact_text(text, extra_secrets) if extra_secrets else text)
    return tuple(cleaned)


def _merge_leading_steers(
    messages_out: list[dict[str, Any]],
    raw_leading: Any,
    *,
    extra_secrets: tuple[str, ...] = (),
    allow_append: bool = True,
) -> None:
    """Merge scrubbed pre-output steers into the trailing user row without back-to-back user rows."""
    steers = _normalize_leading_steers(raw_leading, extra_secrets)
    if not steers:
        return
    merged_text = "\n\n".join(steers)
    if (
        messages_out
        and isinstance(messages_out[-1], dict)
        and messages_out[-1].get("role") == "user"
    ):
        existing = copy.deepcopy(messages_out[-1])
        content = existing.get("content")
        if isinstance(content, list):
            updated = list(content)
            updated.append({"type": "text", "text": merged_text})
            existing["content"] = updated
        elif isinstance(content, str):
            existing["content"] = f"{content}\n\n{merged_text}" if content else merged_text
        elif content is None:
            existing["content"] = merged_text
        else:
            existing["content"] = f"{content}\n\n{merged_text}"
        messages_out[-1] = existing
        return
    if allow_append:
        messages_out.append({"role": "user", "content": merged_text, "display_kind": "steer"})


def _projected_rows(projected: Any, raw_text: str) -> list[dict[str, Any]]:
    """Projected transcript rows, synthesised when a test double omits them."""
    rows: list[dict[str, Any]] = []
    if isinstance(projected, list):
        rows = [dict(row) for row in projected if isinstance(row, dict)]
    if not rows:
        rows = [{"role": "assistant", "content": raw_text}]
    return rows


def _tool_iterations(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def _attachment_secrets(proc: Any) -> tuple[str, ...]:
    """Bridge and forwarded MCP secrets for the storage-boundary scrub."""
    if proc is None:
        return ()
    att = getattr(proc, "attachment", None)
    if not isinstance(att, dict):
        return ()
    try:
        return attachment_secrets(att)  # pyright: ignore[reportArgumentType] - TypedDict is a dict
    except (Exception, SystemExit):
        logger.debug("attachment secrets were not readable", exc_info=True)
        return ()


def _persist_binding(agent: Any, proc: Any, persisted: bool) -> bool:
    """Write the binding only once the transcript is committed.

    When the agent has no flushable session database there is nothing to commit,
    so the binding is written directly unless persistence is disabled.
    """
    if proc is None or getattr(proc, "stale", False):
        return False
    has_flushable_db = (
        agent is not None
        and getattr(agent, "_session_db", None) is not None
        and callable(getattr(agent, "_flush_messages_to_session_db", None))
    )
    if persisted or (not has_flushable_db and not getattr(agent, "_persist_disabled", False)):
        try:
            return bool(persist_binding(agent, proc))
        except (Exception, SystemExit):
            logger.debug("session binding was not persisted", exc_info=True)
    return False


def _session_title(agent: Any, title: Any) -> str:
    """Surface a title ``agy`` reported, and hand it to the agent when it listens."""
    if not isinstance(title, str) or not title.strip():
        return ""
    name = title.strip()
    notify = getattr(agent, "on_session_title", None)
    if callable(notify):
        try:
            notify(name)
        except Exception:
            logger.debug("session title callback raised", exc_info=True)
    return name


def _persist_turn(agent: Any, messages_out: list) -> bool:
    if agent is None or getattr(agent, "_session_db", None) is None:
        return False
    if getattr(agent, "_persist_disabled", False):
        return False
    flush_fn = getattr(agent, "_flush_messages_to_session_db", None)
    if not callable(flush_fn):
        return False
    try:
        return bool(flush_fn(messages_out))
    except Exception:
        logger.debug("session message flush failed", exc_info=True)
        return False


def _resolve_turn_timeout_info() -> tuple[float, bool]:
    """Return ``(idle_timeout, from_config)``, honoring monkeypatches on ``PROMPT_TIMEOUT``."""
    if PROMPT_TIMEOUT != _DEFAULT_PROMPT_TIMEOUT:
        return float(PROMPT_TIMEOUT), False
    return resolve_prompt_timeout(default=PROMPT_TIMEOUT), True


def _resolve_turn_timeout() -> float:
    """Resolve the prompt idle timeout, honoring monkeypatches on ``PROMPT_TIMEOUT``."""
    timeout, _from_config = _resolve_turn_timeout_info()
    return timeout


def _has_tool_activity(rows: Any) -> bool:
    """True when current-turn projected rows include any tool call or tool result."""
    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("role") == "tool":
            return True
        if row.get("role") == "assistant" and row.get("tool_calls"):
            return True
    return False


def _refusal(exc: CallerKindRefusedError, messages: list) -> dict:
    kind = exc.kind
    return {
        "final_response": (
            "hermes-agy refused this turn: caller kind "
            f"'{kind}' is not an interactive local operator under oauth-personal."
        ),
        "messages": list(messages),
        "error": f"caller_kind_refused:{kind}",
        "failure_reason": "host_error",
        "failure_retryable": False,
        "api_calls": 0,
        "interrupted": False,
        "completed": False,
        "partial": True,
    }


def _failure(
    exc: BaseException,
    messages: list,
    agent: Any = None,
    *,
    proc: Any = None,
) -> dict:
    """Map a failed turn onto ``error``, preserve scrubbed partial rows, and consume interrupts."""
    if isinstance(exc, CallerKindRefusedError):
        return _refusal(exc, messages)
    user_interrupted, interrupt_message = consume_user_interrupt(agent, active=True)
    if isinstance(exc, (AgyExitedError, AgyPromptTimeoutError, AcpWriteUncertainError)):
        # The child could not be trusted to hold the session, so the stored
        # binding must not be resumed next turn.
        try:
            clear_binding(agent)
        except (Exception, SystemExit):
            logger.debug("session binding was not cleared", exc_info=True)
    messages_out = list(messages)
    secrets = _attachment_secrets(proc)
    raw_partial = getattr(exc, "partial_messages", None)
    partial_rows: list[dict[str, Any]] = []
    if isinstance(raw_partial, list) and raw_partial:
        partial_rows = [copy.deepcopy(row) for row in raw_partial if isinstance(row, dict)]
        if partial_rows:
            redact_projected_messages(partial_rows, extra_secrets=secrets)
            _merge_leading_steers(
                messages_out,
                getattr(exc, "leading_steers", None),
                extra_secrets=secrets,
            )
            messages_out.extend(partial_rows)
    elif getattr(exc, "leading_steers", None):
        _merge_leading_steers(
            messages_out,
            getattr(exc, "leading_steers", None),
            extra_secrets=secrets,
            allow_append=False,
        )
    had_tool_activity = bool(getattr(exc, "had_tool_activity", False)) or _has_tool_activity(
        partial_rows
    )
    result = _error_result(exc, messages_out, agent=agent, proc=proc)
    if had_tool_activity:
        result["partial_tool_activity"] = True
    if user_interrupted:
        result["interrupted"] = True
    if interrupt_message is not None:
        result["interrupt_message"] = interrupt_message
    raw_pending_steer = getattr(exc, "pending_steer", None)
    if isinstance(raw_pending_steer, str) and raw_pending_steer.strip():
        result["pending_steer"] = scrub_exact_text(raw_pending_steer, secrets)
    return result


def _usable_seconds(value: Any) -> float | None:
    """A finite non-negative number of seconds, or ``None`` when not usable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        parsed = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _timeout_final_response(exc: AgyPromptTimeoutError) -> str:
    idle = _usable_seconds(getattr(exc, "idle_timeout", None))
    hard = _usable_seconds(getattr(exc, "hard_timeout", None))
    hit_hard = bool(getattr(exc, "hit_hard", False))
    # A disabled ceiling (0.0, ``None``, or an unusable value) must never be
    # reported as a "0s maximum turn limit".
    if hard is not None and hard <= 0.0:
        hard = None
    if idle is not None and hard is not None:
        if hit_hard:
            return (
                f"Antigravity ACP timed out after reaching the {hard:g}s maximum turn limit "
                f"(idle limit {idle:g}s)."
            )
        return (
            f"Antigravity ACP timed out waiting for progress after {idle:g}s of inactivity "
            f"(maximum turn limit {hard:g}s)."
        )
    if idle is not None:
        return f"Antigravity ACP timed out waiting for progress after {idle:g}s of inactivity."
    if hard is not None:
        return f"Antigravity ACP timed out after reaching the {hard:g}s maximum turn limit."
    return "Antigravity ACP timed out waiting for progress."


def _exited_final_response(exc: AgyExitedError) -> str:
    rc = getattr(exc, "returncode", None)
    if isinstance(rc, int) and not isinstance(rc, bool) and rc != -1:
        return f"The Antigravity ACP process exited unexpectedly (exit code {rc})."
    return "The Antigravity ACP process exited unexpectedly before completing the turn."


def _startup_timeout_step(exc: TimeoutError) -> str:
    """Return a known ACP startup/control method name carried by ``TimeoutError``, else empty."""
    if not exc.args:
        return ""
    raw = exc.args[0]
    if not isinstance(raw, str):
        return ""
    step = raw.strip()
    return step if step in _ACP_STARTUP_METHODS else ""


def _transport_final_response(reason: str) -> str:
    if reason == "billing":
        return "Antigravity reported that the account's usage or credit limit has been reached."
    if reason in ("rate_limit", "upstream_rate_limit"):
        return "Antigravity rate-limited this request. Wait a moment and try again, or switch models."
    if reason == "overloaded":
        return "Antigravity reported that the service is temporarily overloaded. Try again in a moment."
    return f"Antigravity returned a transport error ({reason})."


_LOGIN_REASONS = frozenset({"signed_out", "weekly", "5h", "quota", "missing", "unknown"})
_LOGIN_FAILURE_REASONS = {
    "signed_out": "auth",
    "weekly": "rate_limit",
    "5h": "rate_limit",
    "quota": "rate_limit",
    "missing": "host_error",
    "unknown": "host_error",
}
# Native transport signals that can be a pinned login's exhaustion. Overload
# and unrelated congestion stay untouched.
_LOGIN_SIGNAL_REASONS = frozenset({"rate_limit", "billing", "upstream_rate_limit"})


def _is_foreground_failure(agent: Any) -> bool:
    """True only for an interactive operator turn (never a hidden fork/child)."""
    if agent is None:
        return False
    try:
        if is_background_review_attempt(agent) or is_native_background_review(agent):
            return False
        if is_ephemeral_turn(agent):
            return False
        return derive_caller_kind(agent) == "operator"
    except Exception:
        return False


def _accounts_configured() -> bool:
    try:
        return bool(_login_accounts.accounts_configured())
    except Exception:
        return False


def _proc_login_id(proc: Any) -> str:
    login = getattr(proc, "login", None)
    if login is not None:
        login_id = getattr(login, "id", None)
        if isinstance(login_id, str):
            return login_id.strip()
    login_id = getattr(proc, "login_id", None)
    return login_id.strip() if isinstance(login_id, str) else ""


def _login_identity_scoped(
    proc: Any = None, *, exc: Any = None, agent: Any = None
) -> bool:
    """True only when a configured or named login identity applies.

    Unconfigured single-login sessions keep their full existing behaviour:
    baseline error mapping, fallback and warning-only replies. A signal that
    carries a named login id (or a stored named binding) stays scoped even if
    configuration disappears before the turn starts.
    """
    if _accounts_configured():
        return True
    lid = _proc_login_id(proc)
    if not lid and exc is not None:
        raw = getattr(exc, "login_id", None)
        if isinstance(raw, str) and raw.strip():
            lid = raw.strip()
    if not lid and agent is not None:
        binding = _session_binding(agent)
        if isinstance(binding, dict):
            raw = binding.get("login_id")
            if isinstance(raw, str) and raw.strip():
                lid = raw.strip()
    return bool(lid and lid != "default")


def _login_recovery_scoped(login_id: str, proc: Any = None) -> bool:
    """True when a configured or named login identity is in play."""
    if login_id and login_id != "default":
        return True
    return _login_identity_scoped(proc)


def _login_recovery_label(login_id: str, proc: Any = None, *, code: str = "") -> str:
    """Safe display alias for a login: never a directory, hash, or e-mail."""
    if code == "login_accounts_invalid":
        return ""
    login = getattr(proc, "login", None)
    label = getattr(login, "label", None)
    if isinstance(label, str) and label.strip():
        return label.strip()
    if proc is not None:
        label = getattr(proc, "login_label", None)
        if isinstance(label, str) and label.strip():
            return label.strip()
        if not login_id:
            login_id = _proc_login_id(proc)
    lookup = getattr(_login_accounts, "login_label", None)
    if callable(lookup) and login_id:
        try:
            label = lookup(login_id)
        except Exception:
            label = ""
        if isinstance(label, str) and label.strip():
            return label.strip()
    if login_id:
        return login_id
    return "" if _accounts_configured() else "default"


def _reset_at_epoch(value: Any) -> float | None:
    """Epoch seconds from an ISO-8601 reset string (or numeric epoch)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed > 0.0 else None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp()


def _format_reset(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


_COLD_CACHE_NOTE = (
    "switching models starts a cold cache, so the next reply re-reads the "
    "conversation uncached"
)
_SWITCH_CHOICE = (
    "or switch to another model with the model picker or /model "
    f"({_COLD_CACHE_NOTE})"
)


def _login_recovery_response(
    reason: str, label: str, reset_epoch: float | None, *, detail: str = ""
) -> str:
    """Operator sentence: what ran out, when it resets, and the explicit choice."""
    who = (
        f"Antigravity login '{label}'"
        if label and label != "default"
        else "This Antigravity login"
    )
    reset_line = f" It resets at {_format_reset(reset_epoch)}." if reset_epoch else ""
    if reason == "weekly":
        return (
            f"{who} has reached its weekly Antigravity usage limit for this model."
            f"{reset_line} Wait for the reset (this login stays bound to the session and "
            f"nothing changes), {_SWITCH_CHOICE}."
        )
    if reason == "5h":
        return (
            f"{who} has reached its 5-hour Antigravity usage limit for this model."
            f"{reset_line} Wait for the reset (this login stays bound to the session and "
            f"nothing changes), {_SWITCH_CHOICE}."
        )
    if reason == "quota":
        return (
            f"{who} has no Antigravity usage allowance left for this model."
            f"{reset_line} Wait for the reset (this login stays bound to the session and "
            f"nothing changes), {_SWITCH_CHOICE}."
        )
    if reason == "signed_out":
        return (
            f"{who} is signed out. Sign in again with the official agy CLI for this login, "
            f"{_SWITCH_CHOICE}."
        )
    if reason == "missing":
        return (
            f"The login bound to this session ('{label or 'unnamed'}') is no longer configured "
            "or its directory changed. Restore it in the plugin's accounts settings, "
            f"{_SWITCH_CHOICE}. The default login was not used."
        )
    lead = detail.strip() if detail.strip() else (
        f"{who} has no fresh Antigravity usage reading."
    )
    return f"{lead} Refresh the usage meter and retry, {_SWITCH_CHOICE}."


def _login_recovery_result(
    *,
    reason: str,
    login_id: str,
    reset_at: Any,
    messages: list,
    agent: Any = None,
    proc: Any = None,
    api_calls: int = 0,
    code: str = "",
    detail: str = "",
) -> dict:
    normalized = reason if reason in _LOGIN_REASONS else "unknown"
    label = _login_recovery_label(login_id, proc, code=code)
    reset_epoch = _reset_at_epoch(reset_at)
    result = _fail(
        code or f"login_unavailable:{normalized}",
        messages,
        api_calls=api_calls,
        failure_reason=_LOGIN_FAILURE_REASONS.get(normalized, "host_error"),
        failure_retryable=False,
        final_response=_login_recovery_response(
            normalized, label, reset_epoch, detail=detail
        ),
    )
    if _is_foreground_failure(agent):
        if reset_epoch is not None:
            result["failure_resets_at"] = reset_epoch
        if code == "login_accounts_invalid" or _login_recovery_scoped(login_id, proc):
            result["login_recovery"] = {"reason": normalized, "label": label}
    return result


def _login_unavailable_result(
    exc: LoginUnavailable, messages: list, *, agent: Any = None, proc: Any = None
) -> dict:
    reason = getattr(exc, "reason", "unknown")
    code = str(getattr(exc, "code", "") or "")
    detail = str(exc) if code == "login_accounts_invalid" else ""
    return _login_recovery_result(
        reason=reason,
        login_id=str(getattr(exc, "login_id", "") or ""),
        reset_at=getattr(exc, "reset_at", None),
        messages=messages,
        agent=agent,
        proc=proc,
        api_calls=int(getattr(exc, "_api_calls", 0) or 0),
        code=code if code in ("login_accounts_invalid",) else "",
        detail=detail,
    )


def _native_warning_exception(
    outcome: Any, proc: Any, agent: Any = None
) -> LoginUnavailable | None:
    """Login failure carried by a warning-only "completed" turn, else ``None``."""
    if not isinstance(outcome, dict):
        return None
    if not _login_identity_scoped(proc, agent=agent):
        return None
    text = outcome.get("final_response")
    kind = classify_native_warning(text)
    if kind is None:
        return None
    login_id = _proc_login_id(proc)
    if kind == "auth":
        return LoginUnavailable("signed_out", login_id=login_id)
    seconds = native_warning_reset_seconds(text)
    reset_at = None
    if seconds is not None:
        reset_at = (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()
    return LoginUnavailable("quota", login_id=login_id, reset_at=reset_at)


def _cause_text(exc: BaseException) -> str:
    cause = getattr(exc, "__cause__", None)
    if cause is None:
        return ""
    parts: list[str] = []
    for attr in ("rpc_message", "message"):
        value = getattr(cause, attr, None)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    parts.append(str(cause))
    return "\n".join(part for part in parts if part)


def _seconds_to_iso(seconds: Any) -> str | None:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    value = float(seconds)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return (datetime.now(UTC) + timedelta(seconds=value)).isoformat()


def _countdown_iso(text: str) -> str | None:
    return _seconds_to_iso(native_warning_reset_seconds(text))


def _failure_login_id(exc: Any = None, agent: Any = None, proc: Any = None) -> str:
    """Login ID for a failure result: proc, then sanitized signal, then binding."""
    login_id = _proc_login_id(proc)
    if not login_id and exc is not None:
        raw = getattr(exc, "login_id", None)
        if isinstance(raw, str) and raw.strip():
            login_id = raw.strip()
    if not login_id:
        binding = _session_binding(agent)
        if isinstance(binding, dict):
            raw = binding.get("login_id")
            if isinstance(raw, str) and raw.strip():
                login_id = raw.strip()
    return login_id


def _session_binding(agent: Any) -> dict | None:
    if agent is None:
        return None
    try:
        try:
            from . import session_proc as session_proc_module
        except ImportError:
            import session_proc as session_proc_module
        reader = getattr(session_proc_module, "_read_binding", None)
        if not callable(reader):
            return None
        stored = reader(agent)
        return dict(stored) if isinstance(stored, dict) else None
    except Exception:
        return None


def _confirmed_pinned_login_unavailable(agent: Any, proc: Any) -> LoginUnavailable | None:
    """Fresh monitor state says the pinned login is exhausted or signed out."""
    login = getattr(proc, "login", None)
    binding: dict | None = None
    if login is not None:
        binding = {
            "login_id": getattr(login, "id", "") or "",
            "login_root_id": getattr(login, "root_id", "") or "",
        }
    else:
        binding = _session_binding(agent)
    if binding is None and not _accounts_configured():
        return None
    model = getattr(agent, "model", None) if agent is not None else None
    try:
        _login_accounts.select_login(model or "", binding=binding, pinned=True)
    except LoginUnavailable as exc:
        return exc
    except Exception:
        return None
    return None


def _turn_api_calls(proc: Any) -> int:
    """One only once an ensured child existed; startup failures never prompted."""
    return 1 if proc is not None else 0


def _transport_signal_login_recovery(
    exc: TransportSignal, messages: list, *, agent: Any = None, proc: Any = None
) -> dict | None:
    reason = getattr(exc, "reason", "")
    if reason not in _LOGIN_SIGNAL_REASONS:
        return None
    if not _login_identity_scoped(proc, exc=exc, agent=agent):
        return None
    login_id = _failure_login_id(exc, agent, proc)
    native_kind = getattr(exc, "native_kind", None)
    native_reset = getattr(exc, "native_reset_seconds", None)
    api_calls = _turn_api_calls(proc)
    if native_kind == "auth":
        return _login_recovery_result(
            reason="signed_out",
            login_id=login_id,
            reset_at=None,
            messages=messages,
            agent=agent,
            proc=proc,
            api_calls=api_calls,
        )
    if native_kind == "quota":
        return _login_recovery_result(
            reason="quota",
            login_id=login_id,
            reset_at=_seconds_to_iso(native_reset),
            messages=messages,
            agent=agent,
            proc=proc,
            api_calls=api_calls,
        )
    text = _cause_text(exc)
    kind = classify_native_failure_text(text)
    if kind == "quota":
        return _login_recovery_result(
            reason="quota",
            login_id=login_id,
            reset_at=_countdown_iso(text),
            messages=messages,
            agent=agent,
            proc=proc,
            api_calls=api_calls,
        )
    if kind == "auth":
        return _login_recovery_result(
            reason="signed_out",
            login_id=login_id,
            reset_at=None,
            messages=messages,
            agent=agent,
            proc=proc,
            api_calls=api_calls,
        )
    confirmed = _confirmed_pinned_login_unavailable(agent, proc)
    if confirmed is not None:
        confirmed._api_calls = api_calls
        return _login_unavailable_result(confirmed, messages, agent=agent, proc=proc)
    return None


def _error_result(
    exc: BaseException, messages: list, *, agent: Any = None, proc: Any = None
) -> dict:
    if isinstance(exc, LoginUnavailable):
        return _login_unavailable_result(exc, messages, agent=agent, proc=proc)
    if isinstance(exc, LoginBoundaryPersistenceError):
        return _fail(
            "login_boundary_unpersisted",
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=str(exc),
        )
    if isinstance(exc, AgyNotFoundError):
        return _fail(
            "agy_not_found",
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=(
                "The `agy` CLI executable was not found on PATH. "
                "Install the official Antigravity CLI (`agy`) and sign in with `agy acp --login`."
            ),
        )
    if isinstance(exc, AuthRequiredError):
        login_id = _failure_login_id(exc, agent, proc)
        if _login_identity_scoped(proc, exc=exc, agent=agent):
            return _login_recovery_result(
                reason="signed_out",
                login_id=login_id,
                reset_at=None,
                messages=messages,
                agent=agent,
                proc=proc,
                api_calls=0,
            )
        result = _fail(
            "auth_required",
            messages,
            api_calls=0,
            failure_reason="auth",
            failure_retryable=False,
            final_response=str(exc),
        )
        return result
    if isinstance(exc, AcpRejectedError):
        classified, _eligible = classify_error_text(str(exc))
        if classified == "timeout":
            return _fail(
                exc.code,
                messages,
                api_calls=0,
                failure_reason="timeout",
                failure_retryable=True,
                final_response=f"Antigravity ACP timed out during `{exc.method}`.",
            )
        return _fail(
            exc.code,
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=f"Antigravity ACP rejected `{exc.method}`.",
        )
    if isinstance(exc, AgyExitedError):
        return _fail(
            exc.code,
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=True,
            final_response=_exited_final_response(exc),
        )
    if isinstance(exc, AcpWriteUncertainError):
        return _fail(
            "agy_write_uncertain",
            messages,
            api_calls=1,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=(
                "Antigravity ACP transport failed mid-write; "
                "delivery is uncertain and was not automatically retried."
            ),
        )
    if isinstance(exc, AgyPromptTimeoutError):
        return _fail(
            "agy_prompt_timeout",
            messages,
            api_calls=1,
            failure_reason="timeout",
            failure_retryable=True,
            final_response=_timeout_final_response(exc),
        )
    if isinstance(exc, TransportSignal):
        login_failure = _transport_signal_login_recovery(
            exc, messages, agent=agent, proc=proc
        )
        if login_failure is not None:
            return login_failure
        return _fail(
            exc.reason,
            messages,
            api_calls=_turn_api_calls(proc),
            failure_reason=exc.reason,
            failure_retryable=(exc.reason != "billing"),
            final_response=_transport_final_response(exc.reason),
        )
    if isinstance(exc, TimeoutError):
        step = _startup_timeout_step(exc)
        final_response = (
            f"Antigravity ACP timed out during startup (`{step}`)."
            if step
            else "Antigravity ACP timed out waiting for a response."
        )
        return _fail(
            "agy_acp_timeout",
            messages,
            api_calls=0,
            failure_reason="timeout",
            failure_retryable=True,
            final_response=final_response,
        )
    rpc_method = getattr(exc, "method", None)
    rpc_code = getattr(exc, "code", None)
    if rpc_method and rpc_code in _RPC_REJECT:
        return _fail(
            f"acp_rejected:{rpc_method}",
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=f"Antigravity ACP rejected `{rpc_method}`.",
        )
    text = str(exc)
    reason, _eligible = classify_error_text(text)
    if reason in _RATE_REASONS:
        return _fail(
            reason,
            messages,
            api_calls=_turn_api_calls(proc),
            failure_reason=reason,
            failure_retryable=(reason != "billing"),
            final_response=_transport_final_response(reason),
        )
    if reason == "auth_required" or is_auth_failure_text(text):
        return _fail(
            "auth_required",
            messages,
            api_calls=0,
            failure_reason="auth",
            failure_retryable=False,
            final_response=str(AuthRequiredError()),
        )
    if reason == "timeout":
        code = str(exc.code) if isinstance(exc, AgyAcpError) and getattr(exc, "code", None) else "agy_acp_error"
        return _fail(
            code,
            messages,
            api_calls=0,
            failure_reason="timeout",
            failure_retryable=True,
            final_response="Antigravity ACP timed out waiting for a response.",
        )
    if isinstance(exc, AgyAcpError) and getattr(exc, "code", None):
        return _fail(
            str(exc.code),
            messages,
            api_calls=0,
            failure_reason="host_error",
            failure_retryable=False,
            final_response=f"Antigravity ACP failed ({exc.code}).",
        )
    return _fail(
        "agy_acp_error",
        messages,
        api_calls=0,
        failure_reason="host_error",
        failure_retryable=False,
        final_response="Antigravity ACP encountered an unexpected error.",
    )


def _fail(
    error: str,
    messages: list,
    *,
    api_calls: int,
    final_response: str = "",
    failure_reason: str = "host_error",
    failure_retryable: bool = False,
) -> dict:
    return {
        "final_response": final_response,
        "messages": list(messages),
        "error": error,
        "failure_reason": failure_reason,
        "failure_retryable": bool(failure_retryable),
        "api_calls": api_calls,
        "interrupted": False,
        "completed": False,
        "failed": True,
        "partial": True,
    }


def _copy_messages(messages: Any) -> list:
    if messages is None:
        return []
    try:
        return list(messages)
    except TypeError:
        return []
