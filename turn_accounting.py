"""Post-turn accounting for one delegated ACP turn.

ACP reports ``inputTokens`` as the *uncached* part of the prompt, so the billed
prompt is ``input_tokens + cache_read_tokens + cache_write_tokens`` and cached
tokens are never subtracted from ``input_tokens``. Terminal ``session/prompt``
usage sums every hop of a multi-hop (tool) turn, while ``usage_update`` carries
the live context size; the context meter therefore reads the live value and the
session counters keep the full turn total.

The module also owns the storage-boundary redaction of projected assistant rows
(pattern scrubbing plus exact ``extra_secrets`` removal, including tool-call
arguments), the ``_hold_stream`` display pass, an optional output-transform seam,
the post-turn skill nudge / external-memory sync / background review triggers, and
interrupt consumption. Every agent attribute is reached through ``getattr`` and
``setattr``: no plugin may hold a private Hermes core surface (catalog rule 9).

Nothing here imports the persistence layer. ``TokenCountsDelta``,
``BillingRouteDelta`` and ``UsageDeltaPayload`` are duck-typed stand-ins whose
attribute names match ``persistence.conversation.usage.{TokenCounts, BillingRoute,
UsageDelta}`` exactly, and the durable queue falls back to
``session_db.queue_token_counts(...)`` when no storage interface handle exists.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from agent.redact import redact_sensitive_text
from hermes_cli.config import load_config_readonly

__all__ = [
    "NormalizedUsage",
    "TokenCountsDelta",
    "BillingRouteDelta",
    "UsageDeltaPayload",
    "OutputHookResult",
    "PostTurnHookResult",
    "normalize_acp_usage",
    "map_legacy_usage",
    "record_turn_usage",
    "queue_turn_usage",
    "chat_keeps_phone_numbers",
    "redact_projected_messages",
    "scrub_exact_text",
    "apply_output_hooks",
    "run_post_turn_hooks",
    "consume_user_interrupt",
]

logger = logging.getLogger(__name__)

# v0.1.2 ``result["usage"]`` shape: ACP camelCase in, legacy snake_case out.
_LEGACY_USAGE_FIELDS = (
    ("inputTokens", "input_tokens"),
    ("outputTokens", "output_tokens"),
    ("cachedReadTokens", "cached_read_tokens"),
    ("cachedWriteTokens", "cached_write_tokens"),
    ("thoughtTokens", "thought_tokens"),
    ("totalTokens", "total_tokens"),
)

_INPUT_KEYS = ("inputTokens", "input_tokens")
_OUTPUT_KEYS = ("outputTokens", "output_tokens")
_CACHE_READ_KEYS = ("cachedReadTokens", "cached_read_tokens", "cache_read_tokens")
_CACHE_WRITE_KEYS = ("cachedWriteTokens", "cached_write_tokens", "cache_write_tokens")
_REASONING_KEYS = ("thoughtTokens", "thought_tokens", "reasoning_tokens")
_TOTAL_KEYS = ("totalTokens", "total_tokens")

_ACP_USAGE_KEYS = frozenset(
    _INPUT_KEYS + _OUTPUT_KEYS + _CACHE_READ_KEYS + _CACHE_WRITE_KEYS + _REASONING_KEYS + _TOTAL_KEYS
)

_COUNTER_FIELDS = (
    "session_prompt_tokens",
    "session_completion_tokens",
    "session_total_tokens",
    "session_input_tokens",
    "session_output_tokens",
    "session_cache_read_tokens",
    "session_cache_write_tokens",
    "session_reasoning_tokens",
)

_PHONE_POLICY_WARNED: set[str] = set()

# Placeholder written over an exact secret before the message reaches ``state.db``.
_REDACTED = "<REDACTED>"


@dataclass(frozen=True, slots=True)
class NormalizedUsage:
    """Canonical usage normalized from an ACP ``session/prompt`` result.

    ACP ``inputTokens`` is ALREADY uncached input (live-verified: inputTokens +
    cachedReadTokens + outputTokens == totalTokens). Therefore
    ``prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens``;
    subtracting ``cache_read_tokens`` would double-count the cache.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TokenCountsDelta:
    """Duck-typed match for ``persistence.conversation.usage.TokenCounts``."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass(frozen=True, slots=True)
class BillingRouteDelta:
    """Duck-typed match for ``persistence.conversation.usage.BillingRoute``."""

    model: str | None
    billing_provider: str | None = None
    billing_base_url: str | None = None
    billing_mode: str | None = None


@dataclass(frozen=True, slots=True)
class UsageDeltaPayload:
    """Duck-typed match for ``persistence.conversation.usage.UsageDelta``."""

    tokens: TokenCountsDelta = field(default_factory=TokenCountsDelta)
    api_call_count: int = 0
    estimated_cost_usd: float | None = None
    actual_cost_usd: float | None = None
    cost_status: str | None = None
    cost_source: str | None = None
    pricing_version: str | None = None
    route: BillingRouteDelta | None = None
    source: str | None = None
    task: str = ""
    prompt_cache_clock: str | None = None


@dataclass(frozen=True)
class OutputHookResult:
    """What the turn should deliver after the display and transform passes."""

    final_response: str
    response_transformed: bool = False
    pre_transform_response: str | None = None


@dataclass(frozen=True)
class PostTurnHookResult:
    """Which post-turn side effects actually ran."""

    should_review_skills: bool = False
    memory_synced: bool = False
    background_review_spawned: bool = False


def map_legacy_usage(raw: Any) -> dict[str, int] | None:
    """The v0.1.2 ``result["usage"]`` shape, or ``None`` when nothing maps."""
    if not isinstance(raw, dict):
        return None
    mapped: dict[str, Any] = {}
    for camel, snake in _LEGACY_USAGE_FIELDS:
        if camel in raw:
            mapped[snake] = raw[camel]
        elif snake in raw:
            mapped[snake] = raw[snake]
    return mapped or None


def normalize_acp_usage(raw: Any) -> NormalizedUsage | None:
    """Normalize ACP usage with the uncached-``inputTokens`` math, or ``None``."""
    if not isinstance(raw, dict) or not (_ACP_USAGE_KEYS & raw.keys()):
        return None
    input_tokens = _coerce_usage_int(raw, *_INPUT_KEYS)
    output_tokens = _coerce_usage_int(raw, *_OUTPUT_KEYS)
    cache_read_tokens = _coerce_usage_int(raw, *_CACHE_READ_KEYS)
    cache_write_tokens = _coerce_usage_int(raw, *_CACHE_WRITE_KEYS)
    reasoning_tokens = _coerce_usage_int(raw, *_REASONING_KEYS)
    # ACP's inputTokens already excludes cached prefixes: add the cache buckets.
    prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens
    completion_tokens = output_tokens
    raw_total = _coerce_usage_int(raw, *_TOTAL_KEYS)
    total_tokens = raw_total if raw_total > 0 else prompt_tokens + completion_tokens
    return NormalizedUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def record_turn_usage(
    agent: Any,
    raw_usage: Any,
    *,
    context_used: int | None = None,
    context_window: int | None = None,
) -> dict[str, Any]:
    """Fold one turn's usage into the agent's counters, context meter, and DB queue."""
    if agent is not None:
        current = _numeric(getattr(agent, "session_api_calls", 0))
        _safe_set(agent, "session_api_calls", current + 1)
    usage = normalize_acp_usage(raw_usage)
    _update_context_meter(agent, usage, context_used=context_used, context_window=context_window)
    if usage is None:
        queue_turn_usage(agent, None)
        return {}
    meter_prompt = _positive_int(context_used) or usage.prompt_tokens
    _add_session_counters(agent, usage)
    if agent is not None:
        _safe_set(agent, "session_cost_status", "included")
        _safe_set(agent, "session_cost_source", "subscription")
    queue_turn_usage(agent, usage)
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "last_prompt_tokens": meter_prompt,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "estimated_cost_usd": 0.0,
        "cost_status": "included",
        "cost_source": "subscription",
    }


def queue_turn_usage(agent: Any, usage: NormalizedUsage | None) -> bool:
    """Queue one API call's accounting on the agent's writable store; ``True`` on success."""
    if agent is None:
        return False
    session_id = getattr(agent, "session_id", None)
    if not session_id:
        return False
    if getattr(agent, "_persist_disabled", False):
        return False
    _ensure_session_row(agent)
    source = str(getattr(agent, "platform", None) or "").strip() or "cli"
    model = getattr(agent, "model", None)
    provider = str(getattr(agent, "provider", None) or "").strip()
    base_url = str(getattr(agent, "base_url", None) or "").strip()
    route = BillingRouteDelta(
        model=model,
        billing_provider=provider or "hermes-agy",
        billing_base_url=base_url or "agy://local",
        billing_mode="subscription_included",
    )
    tokens = _token_counts(usage)
    delta = UsageDeltaPayload(
        tokens=tokens,
        api_call_count=1,
        estimated_cost_usd=0.0 if usage is not None else None,
        cost_status="included" if usage is not None else None,
        cost_source="subscription" if usage is not None else None,
        pricing_version="included-route" if usage is not None else None,
        route=route,
        source=source,
    )
    if _queue_via_persistence(agent, session_id, delta):
        return True
    return _queue_via_session_db(agent, session_id, source, route, tokens, delta)


def chat_keeps_phone_numbers() -> bool:
    """Whether chat storage keeps phone-number digits (``security.redact_phone_numbers``).

    Fails closed: an unreadable config backend or a non-boolean value keeps phone
    numbers masked.
    """
    try:
        config = load_config_readonly()
        security = config.get("security") or {}
        raw = security.get("redact_phone_numbers", True) if isinstance(security, dict) else None
    except (Exception, SystemExit):
        return False
    if isinstance(raw, bool):
        return not raw
    if repr(raw) not in _PHONE_POLICY_WARNED:
        _PHONE_POLICY_WARNED.add(repr(raw))
        logger.warning(
            "security.redact_phone_numbers must be a boolean (got %r); keeping phone numbers masked",
            raw,
        )
    return False


def redact_projected_messages(
    messages: list[dict[str, Any]],
    *,
    keep_phone_numbers: bool | None = None,
    extra_secrets: tuple[str, ...] | list[str] = (),
) -> list[dict[str, Any]]:
    """Scrub projected rows in place before they reach ``state.db``; returns ``messages``.

    Pattern scrubbing (``redact_sensitive_text``) covers assistant ``content`` and
    ``reasoning``. When ``extra_secrets`` holds non-empty strings they are removed
    exactly — longest first, deduplicated — from those two fields, from ``tool``
    row ``content``, and from assistant ``tool_calls[*].function.arguments``, so a
    forwarded MCP credential can never be persisted. With no ``extra_secrets``,
    ``tool`` rows and tool-call arguments stay verbatim (the transcript keeps what
    the tools actually ran with).
    """
    if not isinstance(messages, list):
        return []
    keep_phone = chat_keeps_phone_numbers() if keep_phone_numbers is None else bool(keep_phone_numbers)
    secrets = _exact_secrets(extra_secrets)
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            content = message.get("content")
            if isinstance(content, str) and content:
                message["content"] = _scrub_exact(
                    redact_sensitive_text(content, keep_phone_numbers=keep_phone), secrets
                )
            reasoning = message.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                message["reasoning"] = _scrub_exact(
                    redact_sensitive_text(reasoning, keep_phone_numbers=keep_phone), secrets
                )
            if secrets:
                _scrub_tool_calls(message.get("tool_calls"), secrets)
        elif role == "tool" and secrets:
            content = message.get("content")
            if isinstance(content, str) and content:
                message["content"] = _scrub_exact(content, secrets)
    return messages


def scrub_exact_text(text: str, extra_secrets: tuple[str, ...] | list[str] | str = ()) -> str:
    """Replace every exact ``extra_secrets`` occurrence in ``text``, longest first.

    Used at the delivery boundary (the final answer and its pre-transform text)
    and for live tool cards, so an echoed forwarded MCP credential never reaches
    external memory sync, the caller's result dict, or the UI.
    """
    if not isinstance(text, str) or not text:
        return text
    return _scrub_exact(text, _exact_secrets(extra_secrets))


def apply_output_hooks(
    agent: Any,
    projected_messages: list[dict[str, Any]],
    final_text: str,
    *,
    interrupted: bool = False,
    turn_id: Any = None,
) -> OutputHookResult:
    """Hide held-stream commentary and run the optional output transform seam."""
    held = getattr(agent, "_hold_stream", False) is True
    rows = [
        message
        for message in (projected_messages or [])
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
        and message["content"]
    ]
    final_row = next((message for message in reversed(rows) if message.get("content") == final_text), None)
    if held:
        for message in rows:
            if message is not final_row and not message.get("display_kind"):
                message["display_kind"] = "hidden"
    if not (isinstance(final_text, str) and final_text) or (interrupted and not held):
        return OutputHookResult(final_response=final_text if isinstance(final_text, str) else "")
    transform = getattr(agent, "_apply_llm_output_transform", None)
    if not callable(transform):
        return OutputHookResult(final_response=final_text)
    try:
        outcome = transform(final_text, turn_id=turn_id)
    except Exception:
        logger.debug("llm output transform raised", exc_info=True)
        return OutputHookResult(final_response=final_text)
    new_text, transformed, pre_transform = _transform_outcome(outcome, final_text)
    if transformed and final_row is not None:
        final_row["content"] = new_text
    return OutputHookResult(
        final_response=new_text,
        response_transformed=transformed,
        pre_transform_response=None if held else pre_transform,
    )


def run_post_turn_hooks(
    agent: Any,
    *,
    messages: list[dict[str, Any]],
    original_user_message: Any,
    final_response: str,
    tool_iterations: int = 0,
    interrupted: bool = False,
    error: Any = None,
    should_review_memory: bool = False,
) -> PostTurnHookResult:
    """Advance the skill nudge counter and mirror the turn into memory / review."""
    if agent is None:
        return PostTurnHookResult()
    iters = _numeric(getattr(agent, "_iters_since_skill", 0)) + _non_negative_int(tool_iterations)
    _safe_set(agent, "_iters_since_skill", iters)
    interval = getattr(agent, "_skill_nudge_interval", 0)
    valid_tools = getattr(agent, "valid_tool_names", ()) or ()
    should_review_skills = (
        isinstance(interval, int)
        and not isinstance(interval, bool)
        and 0 < interval <= iters
        and "skill_manage" in valid_tools
    )
    if should_review_skills:
        _safe_set(agent, "_iters_since_skill", 0)
    memory_synced = False
    background_review_spawned = False
    if interrupted or error is not None:
        return PostTurnHookResult(should_review_skills=should_review_skills)
    sync = getattr(agent, "_sync_external_memory_for_turn", None)
    if callable(sync):
        try:
            sync(
                original_user_message=original_user_message,
                final_response=final_response,
                interrupted=False,
                messages=messages,
            )
            memory_synced = True
        except Exception:
            logger.debug("external memory sync raised", exc_info=True)
    if (
        final_response
        and not getattr(agent, "skip_background_review", False)
        and (should_review_memory or should_review_skills)
    ):
        spawn = getattr(agent, "_spawn_background_review", None)
        if callable(spawn):
            snapshot = list(messages) if isinstance(messages, (list, tuple)) else []
            try:
                spawn(
                    messages_snapshot=snapshot,
                    review_memory=bool(should_review_memory),
                    review_skills=bool(should_review_skills),
                )
                background_review_spawned = True
            except Exception:
                logger.debug("background review spawn raised", exc_info=True)
    return PostTurnHookResult(
        should_review_skills=should_review_skills,
        memory_synced=memory_synced,
        background_review_spawned=background_review_spawned,
    )


def consume_user_interrupt(agent: Any, *, active: bool = True) -> tuple[bool, Any]:
    """Read and clear a pending user interrupt; ``(interrupted, message)``."""
    if agent is None or not active:
        return (False, None)
    interrupted = bool(getattr(agent, "_interrupt_requested", False))
    message = getattr(agent, "_interrupt_message", None) if interrupted else None
    if not interrupted:
        return (False, None)
    clear_fn = getattr(agent, "clear_interrupt", None)
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            logger.debug("clear_interrupt raised", exc_info=True)
            # A raising clear_interrupt must not leave the latch armed for the next turn.
            _safe_set(agent, "_interrupt_requested", False)
            _safe_set(agent, "_interrupt_message", None)
    else:
        _safe_set(agent, "_interrupt_requested", False)
        _safe_set(agent, "_interrupt_message", None)
    return (True, message)


def _coerce_usage_int(raw: Any, *keys: str) -> int:
    """First present key of ``keys`` as a non-negative int; ``0`` when absent/unusable."""
    if not isinstance(raw, dict):
        return 0
    for key in keys:
        if key in raw:
            return _usage_int(raw[key])
    return 0


def _usage_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        try:
            return max(0, int(value))
        except (OverflowError, ValueError):
            return 0
    if isinstance(value, str):
        try:
            return max(0, int(float(value.strip())))
        except (OverflowError, TypeError, ValueError):
            return 0
    return 0


def _numeric(value: Any) -> int:
    """An int view of a counter, treating bools and non-numbers as ``0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        return int(value)
    except (OverflowError, ValueError):
        return 0


def _non_negative_int(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (OverflowError, TypeError, ValueError):
        return 0


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _safe_set(target: Any, name: str, value: Any) -> None:
    try:
        setattr(target, name, value)
    except Exception:
        logger.debug("could not set %s on agent", name, exc_info=True)


def _exact_secrets(extra_secrets: Any) -> tuple[str, ...]:
    """Usable secrets, deduplicated, longest first so a shorter prefix cannot win."""
    if isinstance(extra_secrets, str):
        extra_secrets = (extra_secrets,)
    if not isinstance(extra_secrets, (list, tuple)):
        return ()
    seen: set[str] = set()
    unique: list[str] = []
    for secret in extra_secrets:
        if not isinstance(secret, str) or not secret or secret in seen:
            continue
        seen.add(secret)
        unique.append(secret)
    unique.sort(key=len, reverse=True)
    return tuple(unique)


def _scrub_exact(text: str, secrets: tuple[str, ...]) -> str:
    """Replace every exact occurrence of each secret; unchanged when ``secrets`` is empty."""
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    return text


def _scrub_tool_calls(tool_calls: Any, secrets: tuple[str, ...]) -> None:
    """Scrub assistant ``tool_calls[*].function.arguments`` strings in place."""
    if not isinstance(tool_calls, list):
        return
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str) and arguments:
            scrubbed = _scrub_arguments(arguments, secrets)
            if scrubbed != arguments:
                function["arguments"] = scrubbed


def _scrub_arguments(arguments: str, secrets: tuple[str, ...]) -> str:
    """Scrub a JSON argument payload by value, then by exact text as a backstop."""
    if not any(secret in arguments for secret in secrets):
        return arguments
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return _scrub_exact(arguments, secrets)
    dumped = json.dumps(_scrub_json_value(parsed, secrets), ensure_ascii=False, sort_keys=True)
    # Keys and JSON escapes can still carry a secret after the value pass.
    return _scrub_exact(dumped, secrets)


def _scrub_json_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _scrub_exact(value, secrets)
    if isinstance(value, list):
        return [_scrub_json_value(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_json_value(item, secrets) for key, item in value.items()}
    return value


def _update_context_meter(
    agent: Any,
    usage: NormalizedUsage | None,
    *,
    context_used: int | None,
    context_window: int | None,
) -> None:
    """Refresh ``context_compressor`` from live context size, not the summed turn total.

    ACP ``usage_update.used`` already counts the whole per-hop prompt including the
    output, so it is passed straight through as the prompt count with no completion
    added. ``context_length`` is set before ``update_from_response`` and in its own
    guard: a failing usage update must never cost the window.
    """
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None:
        return
    live_used = _positive_int(context_used)
    window = _positive_int(context_window)
    if window is not None:
        try:
            compressor.context_length = window
        except Exception:
            logger.debug("context window update failed", exc_info=True)
    try:
        if live_used is not None:
            compressor.update_from_response(
                {"prompt_tokens": live_used, "completion_tokens": 0, "total_tokens": live_used}
            )
        elif usage is not None:
            compressor.update_from_response(
                {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "cache_read_tokens": usage.cache_read_tokens,
                    "cache_write_tokens": usage.cache_write_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                }
            )
        else:
            if getattr(compressor, "awaiting_real_usage_after_compression", False):
                compressor.update_from_response({})
            note = getattr(compressor, "note_usage_less_response", None)
            if callable(note):
                note()
    except Exception:
        logger.debug("context compressor update failed", exc_info=True)


def _add_session_counters(agent: Any, usage: NormalizedUsage) -> None:
    if agent is None:
        return
    values = (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.reasoning_tokens,
    )
    for name, amount in zip(_COUNTER_FIELDS, values):
        current = _numeric(getattr(agent, name, 0))
        _safe_set(agent, name, current + amount)


def _token_counts(usage: NormalizedUsage | None) -> TokenCountsDelta:
    if usage is None:
        return TokenCountsDelta()
    return TokenCountsDelta(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=usage.reasoning_tokens,
    )


def _ensure_session_row(agent: Any) -> None:
    if getattr(agent, "_session_db", None) is None or getattr(agent, "_session_db_created", True):
        return
    ensure = getattr(agent, "_ensure_db_session", None)
    if not callable(ensure):
        return
    try:
        ensure()
    except Exception:
        logger.debug("session row creation failed", exc_info=True)


def _queue_via_persistence(agent: Any, session_id: Any, delta: UsageDeltaPayload) -> bool:
    persistence = getattr(agent, "persistence", None)
    if persistence is None or getattr(persistence, "read_only", False):
        return False
    queue = getattr(getattr(persistence, "usage", None), "queue_usage", None)
    if not callable(queue):
        return False
    try:
        queue(session_id, delta)
        return True
    except Exception:
        logger.debug("usage queue write failed", exc_info=True)
        return False


def _queue_via_session_db(
    agent: Any,
    session_id: Any,
    source: str,
    route: BillingRouteDelta,
    tokens: TokenCountsDelta,
    delta: UsageDeltaPayload,
) -> bool:
    db = getattr(agent, "_session_db", None) or getattr(agent, "session_db", None)
    queue = getattr(db, "queue_token_counts", None)
    if not callable(queue):
        return False
    try:
        queue(
            session_id,
            source=source,
            input_tokens=tokens.input_tokens,
            output_tokens=tokens.output_tokens,
            cache_read_tokens=tokens.cache_read_tokens,
            cache_write_tokens=tokens.cache_write_tokens,
            reasoning_tokens=tokens.reasoning_tokens,
            api_call_count=1,
            model=route.model,
            billing_provider=route.billing_provider,
            billing_base_url=route.billing_base_url,
            billing_mode="subscription_included",
            cost_status=delta.cost_status,
            cost_source=delta.cost_source,
            estimated_cost_usd=delta.estimated_cost_usd,
        )
        return True
    except Exception:
        logger.debug("session-db usage queue write failed", exc_info=True)
        return False


def _transform_outcome(outcome: Any, final_text: str) -> tuple[str, bool, str | None]:
    """Interpret the transform seam's return: a ``(text, transformed, pre)`` tuple or a string."""
    if isinstance(outcome, str):
        return (outcome, True, final_text)
    if isinstance(outcome, (list, tuple)) and len(outcome) == 3:
        new_text, transformed, pre_transform = outcome
        text = new_text if isinstance(new_text, str) else final_text
        return (text, bool(transformed), pre_transform if isinstance(pre_transform, str) else None)
    if isinstance(outcome, (list, tuple)) and outcome and isinstance(outcome[0], str):
        return (outcome[0], True, final_text)
    return (final_text, False, None)
