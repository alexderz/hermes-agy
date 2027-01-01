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
        classify_error_text,
        is_auth_failure_text,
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
        classify_error_text,
        is_auth_failure_text,
    )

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
                ensured = ensure(agent, model=model)
                turn_proc = ensured.proc
                plain, blocks = build_acp_prompt(user_message)
                if ensured.is_new_session and not is_review:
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
    if isinstance(result, dict) and result.get("partial_tool_activity"):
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
    result = _error_result(exc, messages_out)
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


def _error_result(exc: BaseException, messages: list) -> dict:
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
        return _fail(
            "auth_required",
            messages,
            api_calls=0,
            failure_reason="auth",
            failure_retryable=False,
            final_response=str(exc),
        )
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
        return _fail(
            exc.reason,
            messages,
            api_calls=1,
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
            api_calls=1,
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
        "partial": True,
    }


def _copy_messages(messages: Any) -> list:
    if messages is None:
        return []
    try:
        return list(messages)
    except TypeError:
        return []
