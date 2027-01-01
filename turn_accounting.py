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
import re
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
    "scrub_structured_value",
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
_REDACTED_JSON_OBJECT = '{"redacted": "<REDACTED>"}'

# Protective bounds for recursive JSON-bearing-string scrubbing (fail closed on hit).
_MAX_SCRUB_DEPTH = 32
_MAX_JSON_DECODE_DEPTH = 8
_MAX_SCRUB_NODES = 10_000
_MAX_JSON_DECODE_CHARS = 256_000
_MAX_VARIANT_DEPTH = 4
_MAX_VARIANT_CHARS = 16_384
_MAX_ESCAPED_VARIANT_CHARS = 1_048_576
_MAX_UNESCAPE_PASSES = 16
_MAX_UNESCAPE_CHARS = 1_048_576
_MAX_PER_SECRET_UNESCAPE_SCANS = 64
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f]")
_JSON_ESCAPE_RE = re.compile(
    r'\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})'
    r'|\\(["\\/bfnrt]|u([0-9a-fA-F]{4}))'
)
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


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
    variants, incomplete, own_variants_by_secret = _build_secret_variants(secrets)
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            content = message.get("content")
            if isinstance(content, str) and content:
                scrubbed = (
                    _scrub_json_payload(
                        content,
                        secrets,
                        variants,
                        incomplete=incomplete,
                        own_variants_by_secret=own_variants_by_secret,
                        sort_keys=False,
                    )
                    if secrets
                    else content
                )
                redacted = redact_sensitive_text(scrubbed, keep_phone_numbers=keep_phone)
                message["content"] = (
                    _scrub_json_payload(
                        redacted,
                        secrets,
                        variants,
                        incomplete=incomplete,
                        own_variants_by_secret=own_variants_by_secret,
                        sort_keys=False,
                    )
                    if secrets
                    else redacted
                )
            reasoning = message.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                scrubbed = (
                    _scrub_json_payload(
                        reasoning,
                        secrets,
                        variants,
                        incomplete=incomplete,
                        own_variants_by_secret=own_variants_by_secret,
                        sort_keys=False,
                    )
                    if secrets
                    else reasoning
                )
                redacted = redact_sensitive_text(scrubbed, keep_phone_numbers=keep_phone)
                message["reasoning"] = (
                    _scrub_json_payload(
                        redacted,
                        secrets,
                        variants,
                        incomplete=incomplete,
                        own_variants_by_secret=own_variants_by_secret,
                        sort_keys=False,
                    )
                    if secrets
                    else redacted
                )
            if secrets:
                _scrub_tool_calls(
                    message.get("tool_calls"),
                    secrets,
                    variants,
                    incomplete=incomplete,
                    own_variants_by_secret=own_variants_by_secret,
                )
        elif role == "tool" and secrets:
            content = message.get("content")
            if isinstance(content, str) and content:
                message["content"] = _scrub_json_payload(
                    content,
                    secrets,
                    variants,
                    incomplete=incomplete,
                    own_variants_by_secret=own_variants_by_secret,
                    sort_keys=False,
                )
    return messages


def scrub_exact_text(text: str, extra_secrets: tuple[str, ...] | list[str] | str = ()) -> str:
    """Replace every exact ``extra_secrets`` occurrence in ``text``, longest first.

    Recursively decodes and scrubs valid JSON-bearing strings (bounded and
    fail-closed) while retaining the exact/escaped plain-text backstop. Used at
    the delivery boundary (the final answer and its pre-transform text) and for
    live tool cards, so an echoed forwarded MCP credential never reaches
    external memory sync, the caller's result dict, or the UI.
    """
    if not isinstance(text, str) or not text:
        return text
    secrets = _exact_secrets(extra_secrets)
    if not secrets:
        return text
    variants, incomplete, own_variants_by_secret = _build_secret_variants(secrets)
    return _scrub_json_payload(
        text,
        secrets,
        variants,
        incomplete=incomplete,
        own_variants_by_secret=own_variants_by_secret,
        sort_keys=False,
    )


def scrub_structured_value(
    value: Any, extra_secrets: tuple[str, ...] | list[str] | str = ()
) -> Any:
    """Recursively scrub ``extra_secrets`` from structured strings, lists, tuples, and dict keys/values."""
    secrets = _exact_secrets(extra_secrets)
    if not secrets:
        return value
    variants, incomplete, own_variants_by_secret = _build_secret_variants(secrets)
    scrubbed, _changed = _scrub_json_value(
        value,
        secrets,
        variants,
        incomplete=incomplete,
        own_variants_by_secret=own_variants_by_secret,
    )
    return scrubbed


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
    if callable(sync) and not getattr(agent, "_persist_disabled", False):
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
        and not getattr(agent, "_persist_disabled", False)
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


class _ScrubBudget:
    """Mutable work counter bounding recursive JSON/container scrubbing."""

    __slots__ = ("remaining",)

    def __init__(self, limit: int | None = None) -> None:
        self.remaining = _MAX_SCRUB_NODES if limit is None else limit

    def consume(self) -> bool:
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0


def _looks_like_json_text(text: str) -> bool:
    """Cheap syntactic check for strings that may decode as JSON objects, arrays, or strings."""
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    first, last = stripped[0], stripped[-1]
    return (
        (first == "{" and last == "}")
        or (first == "[" and last == "]")
        or (first == '"' and last == '"')
    )


def _needs_json_escaping(text: str) -> bool:
    """Whether JSON string encoding (UTF-8 or ASCII) alters ``text``."""
    return (
        '"' in text
        or "\\" in text
        or not text.isascii()
        or bool(_CONTROL_CHAR_RE.search(text))
    )


def _single_secret_variants(secret: str) -> tuple[tuple[str, ...], bool]:
    """Expand one secret with its own exact and multi-layer JSON-escaped forms, longest first."""
    if not secret:
        return (), False
    seen: set[str] = {secret}
    variants: list[str] = [secret]
    incomplete = False

    def _add(candidate: str) -> None:
        if not candidate or candidate in seen:
            return
        seen.add(candidate)
        variants.append(candidate)

    variant_cap = min(max(_MAX_VARIANT_CHARS, len(secret) * 4), _MAX_ESCAPED_VARIANT_CHARS)
    if len(secret) > variant_cap:
        if _needs_json_escaping(secret):
            incomplete = True
    else:
        utf8_cur: str | None = secret
        ascii_cur: str | None = None if secret.isascii() else secret
        for _ in range(_MAX_VARIANT_DEPTH):
            progressed = False
            if utf8_cur is not None:
                utf8_next = json.dumps(utf8_cur, ensure_ascii=False)[1:-1]
                if utf8_next != utf8_cur:
                    if len(utf8_next) <= variant_cap:
                        _add(utf8_next)
                        utf8_cur = utf8_next
                        progressed = True
                    else:
                        incomplete = True
                        utf8_cur = None
                else:
                    utf8_cur = None
            if ascii_cur is not None:
                ascii_next = json.dumps(ascii_cur, ensure_ascii=True)[1:-1]
                if ascii_next != ascii_cur:
                    if len(ascii_next) <= variant_cap:
                        _add(ascii_next)
                        ascii_cur = ascii_next
                        progressed = True
                    else:
                        incomplete = True
                        ascii_cur = None
                else:
                    ascii_cur = None
            if not progressed:
                break
    variants.sort(key=len, reverse=True)
    return tuple(variants), incomplete


def _build_secret_variants(
    secrets: tuple[str, ...],
) -> tuple[tuple[str, ...], bool, dict[str, tuple[str, ...]]]:
    """Expand each secret into combined and per-secret multi-layer JSON-escaped forms."""
    if not secrets:
        return (), False, {}
    seen: set[str] = set()
    variants: list[str] = []
    incomplete = False
    own_by_secret: dict[str, tuple[str, ...]] = {}
    for secret in secrets:
        own_variants, own_incomplete = _single_secret_variants(secret)
        own_by_secret[secret] = own_variants
        if own_incomplete:
            incomplete = True
        for candidate in own_variants:
            if candidate not in seen:
                seen.add(candidate)
                variants.append(candidate)
    variants.sort(key=len, reverse=True)
    return tuple(variants), incomplete, own_by_secret


def _secret_variants_info(secrets: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
    """Expand each secret with multi-layer JSON-escaped body forms, longest first.

    Returns ``(variants, incomplete)``. Original exact secrets are always kept
    regardless of length. Derived JSON-escaped forms are bounded per secret at
    ``min(max(_MAX_VARIANT_CHARS, len(secret) * 4), _MAX_ESCAPED_VARIANT_CHARS)``
    across up to ``_MAX_VARIANT_DEPTH`` layers. Recursive ``json.loads`` handles
    valid multi-layer JSON cleanly; the escaped variants provide the
    plain/truncated-text backstop when JSON is malformed or cut mid-payload, and
    ``incomplete`` is ``True`` whenever any derived escaped variant exceeds that
    ceiling so plain/malformed/truncated paths fail closed instead of leaking.
    """
    variants, incomplete, _own_by_secret = _build_secret_variants(secrets)
    return variants, incomplete


def _secret_variants(secrets: tuple[str, ...]) -> tuple[str, ...]:
    """Return expanded exact and JSON-escaped secret variants, longest first."""
    variants, _incomplete = _secret_variants_info(secrets)
    return variants


def _scrub_exact(text: str, secrets: tuple[str, ...]) -> str:
    """Replace every exact occurrence of each secret; unchanged when ``secrets`` is empty."""
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    return text


def _unescape_json_match(match: re.Match[str]) -> str:
    hi = match.group(1)
    if hi is not None:
        lo = match.group(2)
        return chr(0x10000 + ((int(hi, 16) - 0xD800) << 10) + (int(lo, 16) - 0xDC00))
    hex4 = match.group(4)
    if hex4 is not None:
        return chr(int(hex4, 16))
    return _JSON_SIMPLE_ESCAPES[match.group(3)]


def _contains_deeply_escaped_secret(
    text: str,
    secrets: tuple[str, ...],
) -> bool:
    """Detect arbitrarily deep JSON-escaped secrets in plain or malformed text.

    Iteratively applies a linear-time JSON-string unescape pass up to
    ``_MAX_UNESCAPE_PASSES`` passes, stopping immediately at fixed point. When
    any secret requires JSON escaping, fails closed (returns ``True``) if
    ``text`` exceeds ``_MAX_UNESCAPE_CHARS`` while containing backslashes or if
    JSON escape sequences still remain after ``_MAX_UNESCAPE_PASSES`` passes.
    """
    if not secrets or "\\" not in text:
        return False
    has_escapable = any(_needs_json_escaping(secret) for secret in secrets)
    if not has_escapable:
        if len(text) > _MAX_UNESCAPE_CHARS or ("\\u" not in text and "\\/" not in text):
            return False
    elif len(text) > _MAX_UNESCAPE_CHARS:
        return True

    candidate = text
    for _pass_num in range(1, _MAX_UNESCAPE_PASSES + 1):
        nxt = _JSON_ESCAPE_RE.sub(_unescape_json_match, candidate)
        if nxt == candidate:
            return False
        candidate = nxt
        for secret in secrets:
            if secret in candidate:
                return True
    return bool(_JSON_ESCAPE_RE.search(candidate))


def _scrub_plain_text(
    text: str,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
    fail_closed: str = _REDACTED,
) -> str:
    """Scrub non-JSON or malformed/truncated text, failing closed on incomplete coverage or deep escaping."""
    if incomplete and ("\\" in text or text.lstrip()[:1] in '{["'):
        return fail_closed
    scrubbed = _scrub_exact(text, variants)
    if _contains_deeply_escaped_secret(scrubbed, secrets):
        return fail_closed
    if scrubbed != text and "\\" in text and len(secrets) > 1:
        has_escapable = any(_needs_json_escaping(secret) for secret in secrets)
        if not has_escapable:
            if len(text) > _MAX_UNESCAPE_CHARS or ("\\u" not in text and "\\/" not in text):
                return scrubbed
        elif len(text) > _MAX_UNESCAPE_CHARS:
            return fail_closed
        if not _JSON_ESCAPE_RE.search(text):
            return scrubbed

        matched_own: list[tuple[str, tuple[str, ...]]] = []
        unmatched: list[str] = []
        has_unicode_or_slash = "\\u" in text or "\\/" in text
        for secret in secrets:
            if not has_unicode_or_slash and not _needs_json_escaping(secret):
                continue
            own_variants = (
                own_variants_by_secret.get(secret)
                if own_variants_by_secret is not None
                else None
            )
            if own_variants is None:
                own_variants, _ = _single_secret_variants(secret)
            if any(variant in text for variant in own_variants):
                matched_own.append((secret, own_variants))
            else:
                unmatched.append(secret)

        if unmatched and _contains_deeply_escaped_secret(text, tuple(unmatched)):
            return fail_closed
        if len(matched_own) > _MAX_PER_SECRET_UNESCAPE_SCANS:
            return fail_closed
        for secret, own_variants in matched_own:
            without_own_shallow = _scrub_exact(text, own_variants)
            if _contains_deeply_escaped_secret(without_own_shallow, (secret,)):
                return fail_closed
    return scrubbed


def _scrub_tool_calls(
    tool_calls: Any,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool = False,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
) -> None:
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
            scrubbed = _scrub_arguments(
                arguments,
                secrets,
                variants,
                incomplete=incomplete,
                own_variants_by_secret=own_variants_by_secret,
            )
            if scrubbed != arguments:
                function["arguments"] = scrubbed


def _scrub_arguments(
    arguments: str,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool = False,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Decode a JSON argument payload and scrub keys/values recursively."""
    return _scrub_json_payload(
        arguments,
        secrets,
        variants,
        incomplete=incomplete,
        own_variants_by_secret=own_variants_by_secret,
        sort_keys=True,
        fail_closed=_REDACTED_JSON_OBJECT,
    )


def _scrub_json_payload(
    payload: str,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool = False,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
    sort_keys: bool,
    fail_closed: str = _REDACTED,
) -> str:
    """Decode JSON ``payload`` and scrub keys and values recursively while keeping valid JSON.

    Does not short-circuit on raw substring presence, because JSON escaping of
    quotes, backslashes, and newlines changes the serialized spelling of a
    secret across nesting layers. Valid JSON-bearing strings inside keys and
    values are recursively decoded and re-encoded up to ``_MAX_JSON_DECODE_DEPTH``
    (failing closed to ``fail_closed`` when a protective depth/size/work/parser
    bound is exceeded). Raw-secret replacement is never applied across
    serialized JSON syntax after a successful decode; exact + JSON-escaped text
    scrubbing plus an iterative JSON-unescape detection backstop are reserved
    for genuinely non-JSON or truncated payloads (failing closed to
    ``fail_closed`` when derived escaped-variant coverage is ``incomplete``, a
    deeply escaped secret is detected, or unescape depth/size bounds are
    exceeded).
    """
    if not secrets or not payload:
        return payload
    if payload in secrets:
        return fail_closed
    if _looks_like_json_text(payload):
        if len(payload) > _MAX_JSON_DECODE_CHARS:
            return fail_closed
        try:
            parsed = json.loads(payload)
        except RecursionError:
            return fail_closed
        except (TypeError, ValueError):
            return _scrub_plain_text(
                payload,
                secrets,
                variants,
                incomplete=incomplete,
                own_variants_by_secret=own_variants_by_secret,
                fail_closed=fail_closed,
            )
        if isinstance(parsed, (dict, list, str)):
            scrubbed, changed = _scrub_json_value(
                parsed,
                secrets,
                variants,
                incomplete=incomplete,
                own_variants_by_secret=own_variants_by_secret,
                depth=0,
                json_depth=0,
                budget=_ScrubBudget(),
            )
            if changed:
                try:
                    return json.dumps(scrubbed, ensure_ascii=False, sort_keys=sort_keys)
                except (TypeError, ValueError, RecursionError):
                    return fail_closed
            return payload
    return _scrub_plain_text(
        payload,
        secrets,
        variants,
        incomplete=incomplete,
        own_variants_by_secret=own_variants_by_secret,
        fail_closed=fail_closed,
    )


def _scrub_json_string(
    text: str,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool = False,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
    depth: int,
    json_depth: int,
    budget: _ScrubBudget,
) -> tuple[str, bool]:
    """Scrub a string value or dict key, recursively decoding valid embedded JSON strings."""
    if not budget.consume():
        return _REDACTED, True
    if not text:
        return text, False
    if text in secrets:
        return _REDACTED, True
    if _looks_like_json_text(text):
        if (
            json_depth >= _MAX_JSON_DECODE_DEPTH
            or depth >= _MAX_SCRUB_DEPTH
            or len(text) > _MAX_JSON_DECODE_CHARS
        ):
            return _REDACTED, True
        try:
            parsed = json.loads(text)
        except RecursionError:
            return _REDACTED, True
        except (TypeError, ValueError):
            pass
        else:
            if isinstance(parsed, (dict, list, str)):
                scrubbed_parsed, inner_changed = _scrub_json_value(
                    parsed,
                    secrets,
                    variants,
                    incomplete=incomplete,
                    own_variants_by_secret=own_variants_by_secret,
                    depth=depth + 1,
                    json_depth=json_depth + 1,
                    budget=budget,
                )
                if inner_changed:
                    try:
                        reencoded = json.dumps(scrubbed_parsed, ensure_ascii=False)
                    except (TypeError, ValueError, RecursionError):
                        return _REDACTED, True
                    return reencoded, reencoded != text
                return text, False
    scrubbed = _scrub_plain_text(
        text,
        secrets,
        variants,
        incomplete=incomplete,
        own_variants_by_secret=own_variants_by_secret,
    )
    return scrubbed, scrubbed != text


def _scrub_json_value(
    value: Any,
    secrets: tuple[str, ...],
    variants: tuple[str, ...],
    *,
    incomplete: bool = False,
    own_variants_by_secret: dict[str, tuple[str, ...]] | None = None,
    depth: int = 0,
    json_depth: int = 0,
    budget: _ScrubBudget | None = None,
) -> tuple[Any, bool]:
    if budget is None:
        budget = _ScrubBudget()
    if isinstance(value, str):
        return _scrub_json_string(
            value,
            secrets,
            variants,
            incomplete=incomplete,
            own_variants_by_secret=own_variants_by_secret,
            depth=depth,
            json_depth=json_depth,
            budget=budget,
        )
    if not budget.consume():
        return _REDACTED, True
    if isinstance(value, (list, tuple, dict)) and depth >= _MAX_SCRUB_DEPTH:
        return _REDACTED, True
    if isinstance(value, (list, tuple)):
        changed = False
        out_list: list[Any] = []
        for item in value:
            if budget.exhausted:
                out_list.append(_REDACTED)
                changed = True
                break
            scrubbed_item, item_changed = _scrub_json_value(
                item,
                secrets,
                variants,
                incomplete=incomplete,
                own_variants_by_secret=own_variants_by_secret,
                depth=depth + 1,
                json_depth=json_depth,
                budget=budget,
            )
            if item_changed:
                changed = True
            out_list.append(scrubbed_item)
        return out_list, changed
    if isinstance(value, dict):
        changed = False
        out_dict: dict[Any, Any] = {}
        for key, item in value.items():
            if budget.exhausted:
                out_dict[_REDACTED] = _REDACTED
                changed = True
                break
            if isinstance(key, str):
                scrubbed_key, key_changed = _scrub_json_string(
                    key,
                    secrets,
                    variants,
                    incomplete=incomplete,
                    own_variants_by_secret=own_variants_by_secret,
                    depth=depth + 1,
                    json_depth=json_depth,
                    budget=budget,
                )
                if key_changed:
                    changed = True
            else:
                if not budget.consume():
                    out_dict[_REDACTED] = _REDACTED
                    changed = True
                    break
                scrubbed_key = key
            if budget.exhausted:
                out_dict[scrubbed_key] = _REDACTED
                changed = True
                continue
            scrubbed_item, item_changed = _scrub_json_value(
                item,
                secrets,
                variants,
                incomplete=incomplete,
                own_variants_by_secret=own_variants_by_secret,
                depth=depth + 1,
                json_depth=json_depth,
                budget=budget,
            )
            if item_changed:
                changed = True
            out_dict[scrubbed_key] = scrubbed_item
        return out_dict, changed
    return value, False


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
