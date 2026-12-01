"""Delegated turn entry for the hermes-agy ACP provider.

Admission runs before any child is spawned. Permission workers stay inside
``session_proc``. Steer text is recorded and returned to Hermes so the core
requeues it; this module does not send ``session/steer``.
"""

from __future__ import annotations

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
    from .mcp_attach import attachment_secrets
except ImportError:
    from mcp_attach import attachment_secrets

try:
    from .session_proc import (
        PROMPT_TIMEOUT,
        TransportSignal,
        cancel,
        close_session as close_proc,
        ensure,
        prompt,
    )
except ImportError:
    from session_proc import (
        PROMPT_TIMEOUT,
        TransportSignal,
        cancel,
        close_session as close_proc,
        ensure,
        prompt,
    )

__all__ = ["close_session", "requeued_steers", "run_turn"]

_STEER_LIMIT = 32
requeued_steers: list[str] = []

_USAGE_FIELDS = (
    ("inputTokens", "input_tokens"),
    ("outputTokens", "output_tokens"),
    ("cachedReadTokens", "cached_read_tokens"),
    ("cachedWriteTokens", "cached_write_tokens"),
    ("thoughtTokens", "thought_tokens"),
    ("totalTokens", "total_tokens"),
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
    del original_user_message, effective_task_id, should_review_memory, turn_id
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
    try:
        model = getattr(agent, "model", None)
        ensured = ensure(agent, model=model)
        prompt_text = user_message if isinstance(user_message, str) else str(user_message or "")
        if ensured.is_new_session:
            secrets = attachment_secrets(ensured.proc.attachment or {})
            seed = seed_turn(prompt_text, list(copied), extra_secrets=secrets)
            if seed:
                prompt_text = seed + "\n\n" + prompt_text
        outcome = prompt(agent, ensured.proc, prompt_text, timeout=PROMPT_TIMEOUT)
        return _success(copied, outcome)
    except Exception as exc:
        return _failure(exc, copied)
    finally:
        dispose()
        if ephemeral:
            # Teardown must not replace the turn's result or error.
            with suppress(Exception):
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


def _success(messages: list, outcome: dict) -> dict:
    text = outcome.get("final_response") if isinstance(outcome, dict) else ""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    stop_reason = outcome.get("stop_reason") if isinstance(outcome, dict) else ""
    interrupted = bool(
        (isinstance(outcome, dict) and outcome.get("interrupted"))
        or stop_reason == "cancelled"
    )
    messages_out = list(messages)
    messages_out.append({"role": "assistant", "content": text})
    result = {
        "final_response": text,
        "messages": messages_out,
        "api_calls": 1,
        "interrupted": interrupted,
    }
    usage = _map_usage(outcome.get("usage") if isinstance(outcome, dict) else None)
    if usage is not None:
        result["usage"] = usage
    return result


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
    }


def _failure(exc: BaseException, messages: list) -> dict:
    if isinstance(exc, CallerKindRefusedError):
        return _refusal(exc, messages)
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
    }


def _copy_messages(messages: Any) -> list:
    if messages is None:
        return []
    try:
        return list(messages)
    except TypeError:
        return []


def _map_usage(usage: Any) -> dict | None:
    if not isinstance(usage, dict):
        return None
    mapped: dict[str, Any] = {}
    for camel, snake in _USAGE_FIELDS:
        if camel in usage:
            mapped[snake] = usage[camel]
        elif snake in usage:
            mapped[snake] = usage[snake]
    return mapped or None
