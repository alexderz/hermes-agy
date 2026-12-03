"""Delegated turn entry for the hermes-agy ACP provider.

Admission runs before any child is spawned. Permission workers stay inside
``session_proc``. Steer text is recorded and returned to Hermes so the core
requeues it; this module does not send ``session/steer``.

The turn's projected transcript rows come from ``event_projector`` through
``session_proc``. They are scrubbed for storage, spliced into the caller's
message list, and flushed before the session binding is written, so a binding
never names a turn that was not persisted.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any

from agent.interrupt_control import register_delegated_interrupt_hooks

try:
    from .approval_policy import admit, is_ephemeral_turn
except ImportError:
    from approval_policy import admit, is_ephemeral_turn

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
    from .session_proc import (
        PROMPT_TIMEOUT,
        TransportSignal,
        active_turn,
        cancel,
        clear_binding,
        close_session as close_proc,
        compact_session,
        ensure,
        persist_binding,
        prompt,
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
        persist_binding,
        prompt,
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

__all__ = ["close_session", "compact_session", "requeued_steers", "run_turn"]

logger = logging.getLogger(__name__)

_DEFAULT_CLOSE_PROC = close_proc
_STEER_LIMIT = 32
requeued_steers: list[str] = []

_CHECKPOINT_BLOCKED = (
    "BLOCKED_MISSING_PREREQUISITE: required pre-compress checkpoint unavailable: "
    "agy_acp_delegated owns the authoritative thread and compacts it "
    "without a truthful pre-compaction transcript boundary"
)

_RATE_REASONS = frozenset({"rate_limit", "billing", "upstream_rate_limit", "overloaded"})
_RPC_REJECT = frozenset({-32601, -32602, "-32601", "-32602"})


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
    try:
        admit(agent, on_refuse_close=close_proc)
    except CallerKindRefusedError as exc:
        return _refusal(exc, copied)

    def _requeue_steer(text: str) -> bool:
        _remember_steer(text)
        return False

    dispose = register_delegated_interrupt_hooks(
        agent,
        request_interrupt=lambda: cancel(agent),
        request_steer=_requeue_steer,
    )
    turn_proc: Any = None
    try:
        with active_turn(agent, close_on_exit=ephemeral):
            try:
                model = getattr(agent, "model", None)
                ensured = ensure(agent, model=model)
                turn_proc = ensured.proc
                plain, blocks = build_acp_prompt(user_message)
                if ensured.is_new_session:
                    secrets = attachment_secrets(ensured.proc.attachment or {})
                    seed = seed_turn(plain, list(copied), extra_secrets=secrets)
                    if seed:
                        blocks = apply_history_seed(blocks, seed)
                outcome = prompt(agent, ensured.proc, blocks, timeout=PROMPT_TIMEOUT)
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
                return _failure(exc, copied, agent=agent)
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
    redact_projected_messages(projected, extra_secrets=secrets)
    messages_out = messages if isinstance(messages, list) else _copy_messages(messages)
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
    return result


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


def _refusal(exc: CallerKindRefusedError, messages: list) -> dict:
    kind = exc.kind
    return {
        "final_response": (
            "hermes-agy refused this turn: caller kind "
            f"'{kind}' is not an interactive local operator under oauth-personal."
        ),
        "messages": list(messages),
        "error": f"caller_kind_refused:{kind}",
        "api_calls": 0,
        "interrupted": False,
        "completed": False,
        "partial": True,
    }


def _failure(exc: BaseException, messages: list, agent: Any = None) -> dict:
    """Map a failed turn onto ``error`` and consume any pending interrupt."""
    if isinstance(exc, CallerKindRefusedError):
        return _refusal(exc, messages)
    user_interrupted, interrupt_message = consume_user_interrupt(agent, active=True)
    if isinstance(exc, (AgyExitedError, AgyPromptTimeoutError)):
        # The child could not be trusted to hold the session, so the stored
        # binding must not be resumed next turn.
        try:
            clear_binding(agent)
        except (Exception, SystemExit):
            logger.debug("session binding was not cleared", exc_info=True)
    result = _error_result(exc, messages)
    if user_interrupted:
        result["interrupted"] = True
    if interrupt_message is not None:
        result["interrupt_message"] = interrupt_message
    return result


def _error_result(exc: BaseException, messages: list) -> dict:
    if isinstance(exc, AgyNotFoundError):
        return _fail("agy_not_found", messages, api_calls=0)
    if isinstance(exc, AuthRequiredError):
        return _fail("auth_required", messages, api_calls=0, final_response=str(exc))
    if isinstance(exc, AcpRejectedError):
        return _fail(exc.code, messages, api_calls=0)
    if isinstance(exc, AgyExitedError):
        return _fail(exc.code, messages, api_calls=0)
    if isinstance(exc, AgyPromptTimeoutError):
        return _fail("agy_prompt_timeout", messages, api_calls=1)
    if isinstance(exc, TransportSignal):
        return _fail(exc.reason, messages, api_calls=1)
    rpc_method = getattr(exc, "method", None)
    rpc_code = getattr(exc, "code", None)
    if rpc_method and rpc_code in _RPC_REJECT:
        return _fail(f"acp_rejected:{rpc_method}", messages, api_calls=0)
    text = str(exc)
    reason, _eligible = classify_error_text(text)
    if reason in _RATE_REASONS:
        return _fail(reason, messages, api_calls=1)
    if reason == "auth_required" or is_auth_failure_text(text):
        return _fail("auth_required", messages, api_calls=0, final_response=str(AuthRequiredError()))
    if isinstance(exc, AgyAcpError) and getattr(exc, "code", None):
        return _fail(str(exc.code), messages, api_calls=0)
    return _fail("agy_acp_error", messages, api_calls=0)


def _fail(error: str, messages: list, *, api_calls: int, final_response: str = "") -> dict:
    return {
        "final_response": final_response,
        "messages": list(messages),
        "error": error,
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
