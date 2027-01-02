"""ACP and agy failure types, plus text classification for fallback.

Copyright (c) 2026 soyelmismo
Copyright (c) 2026 Alex Derzhi
Derived from antigravity-subscription-directsdk (MIT)

The hard billing phrases are adapted from DirectSDK ``_check_early_quota_error``:
credits-balance, spend-cap, prepaid-balance, and billing-cap lines are account
exhaustion, while a bare resource-exhausted / 429 line stays a retryable rate
limit. This module does not read agy logs, token files, or keychains.

Fallback eligibility is only ``rate_limit``, ``billing``, and
``upstream_rate_limit``. ``overloaded`` stays transport-only unless the same
text explicitly names rate-limit, billing, or quota exhaustion.
"""

from __future__ import annotations

import re

__all__ = [
    "AgyAcpError",
    "AgyExitedError",
    "AgyNotFoundError",
    "AgyPromptTimeoutError",
    "AcpRejectedError",
    "AuthRequiredError",
    "CallerKindRefusedError",
    "LoginUnavailable",
    "classify_error_text",
    "classify_native_failure_text",
    "classify_native_warning",
    "is_auth_failure_text",
    "is_cold_mcp_preload_warning",
    "native_warning_reset_seconds",
]

_FALLBACK_REASONS = frozenset({"rate_limit", "billing", "upstream_rate_limit"})

# DirectSDK treats these as a finished turn, not an in-process 429 retry.
_HARD_BILLING_PHRASES = (
    "ai credits balance is too low",
    "credits balance is too low",
    "credit balance",
    "daily or billing cap",
    "spend cap exceeded",
    "spend cap reached",
    "spend cap",
    "prepaid balance",
    "insufficient credits",
    "payment required",
    "billing hard limit",
    "hard billing limit",
    "out of credits",
    "billing",
)

_QUOTA_PHRASES = (
    "individual quota reached",
    "quota exceeded",
    "quota exhausted",
    "quota",
    "usage limit",
    "weekly limit",
)

_TRANSIENT_PHRASES = (
    "try again",
    "please retry",
    "retry after",
    "resets at",
    "resets in",
    "reset in",
)

_RATE_PHRASES = (
    "rate_limit",
    "rate limit",
    "rate-limit",
    "too many requests",
    "resource exhausted",
    "resource_exhausted",
    "too many concurrent requests",
    "throttled",
    "throttling",
)

_OVERLOADED_PHRASES = (
    "overloaded",
    "at capacity",
    "over capacity",
    "server overload",
)

_AUTH_PHRASES = (
    "not logged in",
    "not logged into",
    "you are not logged",
    "unauthenticated",
    "not authenticated",
    "authentication required",
    "authentication failed",
    "please log in",
    "login required",
    "sign-in required",
    "auth_required",
)


class AgyAcpError(Exception):
    """Base error for the hermes-agy ACP provider."""

    code = "agy_acp_error"


class CallerKindRefusedError(AgyAcpError):
    """The turn is not an interactive local operator session."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.code = f"caller_kind_refused:{kind}"
        super().__init__(
            "hermes-agy refused this turn: caller kind "
            f"'{kind}' is not an interactive local operator under oauth-personal."
        )


class AgyNotFoundError(AgyAcpError):
    """The ``agy`` executable is not on PATH."""

    code = "agy_not_found"

    def __init__(self, message: str = "The agy executable was not found on PATH.") -> None:
        self.code = "agy_not_found"
        super().__init__(message)


_SAFE_LOGIN_ID = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")


def _safe_login_id(value: object) -> str:
    """A configured login ID (or ``default``) only; never a path or free text."""
    if isinstance(value, str) and (value == "default" or _SAFE_LOGIN_ID.fullmatch(value)):
        return value
    return ""


class AuthRequiredError(AgyAcpError):
    """agy has no usable sign-in for this process."""

    code = "auth_required"

    def __init__(
        self,
        message: str = "Antigravity sign-in is required before this profile can start an agy session.",
        *,
        login_id: str = "",
    ) -> None:
        self.code = "auth_required"
        self.login_id = _safe_login_id(login_id)
        super().__init__(message)


class AcpRejectedError(AgyAcpError):
    """agy rejected a method this plugin sent."""

    def __init__(self, method: str, rpc_code: int | None = None, detail: str = "") -> None:
        self.method = method
        self.rpc_code = rpc_code
        self.code = f"acp_rejected:{method}"
        text = f"ACP method {method} was rejected"
        if detail:
            text = f"{text}: {detail}"
        super().__init__(text)


class AgyExitedError(AgyAcpError):
    """The agy process exited before the prompt result arrived."""

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode
        self.code = f"agy_exited:{returncode}"
        super().__init__(f"agy process exited ({returncode}).")


class AgyPromptTimeoutError(AgyAcpError):
    """The prompt wait ended while agy was still alive."""

    code = "agy_prompt_timeout"

    def __init__(
        self,
        message: str | None = None,
        *,
        idle_timeout: float | None = None,
        hard_timeout: float | None = None,
        hit_hard: bool = False,
    ) -> None:
        self.code = "agy_prompt_timeout"
        self.idle_timeout = idle_timeout
        self.hard_timeout = hard_timeout
        self.hit_hard = bool(hit_hard)
        if message is None:
            message = "The agy prompt timed out and the process was still alive."
        super().__init__(message)


_LOGIN_REASONS = frozenset({"signed_out", "weekly", "5h", "quota", "missing", "unknown"})
_LOGIN_REFRESH_INSTRUCTIONS = (
    "No fresh Antigravity login usage data is available. Refresh the usage meter "
    "(run 'hermes model-routing collect' or use the usage meter's Refresh action) "
    "and retry."
)


class LoginBoundaryPersistenceError(AgyAcpError):
    """The cold login boundary restriction could not be persisted."""

    code = "login_boundary_unpersisted"

    def __init__(self, login_id: str = "") -> None:
        self.login_id = _safe_login_id(login_id)
        super().__init__(
            "The cold login boundary for this session could not be saved, so the prior "
            "transcript was not carried into a new Antigravity session. Check session "
            "storage and retry, or start a new session."
        )


class LoginUnavailable(AgyAcpError):
    """The selected or pinned Antigravity login cannot take this model now.

    Raised by ``login_accounts.select_login``; ``reason`` is one of
    ``signed_out``, ``weekly``, ``5h``, ``quota``, ``missing`` or ``unknown``.
    Messages never carry a directory, hash, e-mail address or credential.
    """

    code = "login_unavailable"

    def __init__(
        self,
        reason: str,
        login_id: str = "",
        reset_at: str | None = None,
        *,
        message: str | None = None,
    ) -> None:
        normalized = reason if reason in _LOGIN_REASONS else "unknown"
        self.reason = normalized
        self.login_id = login_id or ""
        self.reset_at = reset_at
        self.code = f"login_unavailable:{normalized}"
        super().__init__(
            message
            if message is not None
            else _login_unavailable_message(normalized, self.login_id, reset_at)
        )


def _login_unavailable_message(reason: str, login_id: str, reset_at: str | None) -> str:
    who = f"Antigravity login '{login_id}'" if login_id else "Antigravity login"
    if reason == "signed_out":
        return f"{who} is signed out. Sign in again with the official agy CLI, then retry."
    if reason in ("weekly", "5h"):
        window = "weekly" if reason == "weekly" else "5-hour"
        suffix = f" Resets at {reset_at}." if reset_at else ""
        return f"{who} {window} quota is exhausted.{suffix} Wait for the reset or switch models."
    if reason == "quota":
        return f"{who} is not currently eligible (quota or policy)."
    if reason == "missing":
        return (
            f"Bound {who} is no longer configured or its directory changed; "
            "refusing to fall back to the default login."
        )
    return _LOGIN_REFRESH_INSTRUCTIONS


_WARNING_SIGN = "\u26a0"

# Native Antigravity subscription-quota wall phrasing. A one-line warning that
# carries one of these is an exhausted login window, never a model reply.
_QUOTA_WALL_PHRASES = (
    "individual quota reached",
    "quota reached",
    "quota exceeded",
    "quota exhausted",
    "quota limit reached",
    "quota limit exceeded",
    "usage limit reached",
    "usage limit exceeded",
    "usage quota exceeded",
)
_THROTTLE_PHRASES = (
    "rate limit",
    "rate-limit",
    "ratelimit",
    "limit reached",
    "limit exceeded",
    "too many requests",
)
# A generic throttle warning only counts as a wall when its reset is longer
# than any in-turn retry chain could outlast.
_NATIVE_WALL_MIN_RESET_SECONDS = 3600.0
_RESET_IN_RE = re.compile(r"\bresets?\s+in\s+(.{1,120})", re.IGNORECASE)
_DURATION_PART_RE = re.compile(
    r"(\d+)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])",
    re.IGNORECASE,
)
_DURATION_UNITS = {
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
}


def native_warning_reset_seconds(text: object) -> float | None:
    """Seconds reported after ``Resets in ...``, or ``None`` when absent or unparseable."""
    if not isinstance(text, str) or not text:
        return None
    match = _RESET_IN_RE.search(text)
    if match is None:
        return None
    total = 0.0
    found = False
    for number, unit in _DURATION_PART_RE.findall(match.group(1)):
        multiplier = _DURATION_UNITS.get(unit.lower())
        if multiplier is None:
            continue
        total += int(number) * multiplier
        found = True
    return total if found else None


def _is_warning_line(text: object) -> bool:
    """True when the whole message is one line starting with the warning sign."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return False
    return stripped.startswith(_WARNING_SIGN)


_WARNING_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_RESET_SENTENCE_RE = re.compile(r"^resets?\s+in\s+\S.{0,80}$")
# Genuine native notice leads: an explicit quota/usage-limit subject + verb at
# the very start of the message, never a quoted phrase or advice sentence.
_QUOTA_NOTICE_RE = re.compile(
    r"^(?:(?:individual\s+)?quota(?:\s+limit)?|usage\s+(?:limit|quota)|subscription\s+quota)"
    r"\s+(?:reached|exceeded|exhausted)$"
)
_THROTTLE_NOTICE_RE = re.compile(
    r"^(?:rate[-\s]?limit(?:ed)?\s+(?:reached|exceeded)|too\s+many\s+requests"
    r"|limit\s+(?:reached|exceeded))$"
)
_QUOTA_FOLLOWUP_PHRASES = frozenset(
    {
        "please upgrade your subscription to increase your limits",
        "upgrade your subscription to increase your limits",
    }
)
_AUTH_NOTICE_RE = re.compile(
    r"^(?:you\s+are\s+not\s+logged\s+in|not\s+logged\s+in|unauthenticated"
    r"|not\s+authenticated|authentication\s+(?:required|failed)"
    r"|(?:please\s+)?(?:log\s+in|sign[-\s]in)(?:\s+(?:again|required|to\s+continue))?"
    r"|(?:login|sign[-\s]in)\s+required|re-?authentication\s+required)$"
)
_AUTH_FOLLOWUP_RE = re.compile(r"^(?:run|please|sign|use|try|then)\b.{0,120}$")


def _warning_body(text: object) -> str | None:
    if not _is_warning_line(text):
        return None
    body = str(text).strip()[1:]
    if body.startswith("\ufe0f"):
        body = body[1:]
    return body.strip() or None


def _warning_sentences(body: str) -> list[str]:
    return [part.strip() for part in _WARNING_SENTENCE_SPLIT_RE.split(body.strip()) if part.strip()]


def _sentence_core(sentence: str) -> str:
    return " ".join(sentence.rstrip(".!?").split()).casefold()


def _quota_wall_phrase(lowered: str) -> bool:
    if any(phrase in lowered for phrase in _QUOTA_WALL_PHRASES):
        return True
    if any(phrase in lowered for phrase in _THROTTLE_PHRASES):
        seconds = native_warning_reset_seconds(lowered)
        return seconds is not None and seconds >= _NATIVE_WALL_MIN_RESET_SECONDS
    return False


def classify_native_warning(text: object) -> str | None:
    """``\"quota\"``, ``\"auth\"`` or ``None`` for a warning-only assistant turn.

    Only a message that is itself one line beginning with the warning sign and
    that reads as a genuine native notice (explicit quota/limit subject at the
    start, optional native boilerplate or reset sentence only) counts. A reply
    that quotes the warning inside prose, a blockquote, a code span, a
    multi-line answer or starts with other warning advice is never misread as
    exhaustion.
    """
    body = _warning_body(text)
    if body is None:
        return None
    sentences = _warning_sentences(body)
    if not sentences:
        return None
    first = _sentence_core(sentences[0])
    rest = sentences[1:]
    if _QUOTA_NOTICE_RE.match(first):
        for sentence in rest:
            core = _sentence_core(sentence)
            if _RESET_SENTENCE_RE.match(core) or core in _QUOTA_FOLLOWUP_PHRASES:
                continue
            return None
        return "quota"
    if _THROTTLE_NOTICE_RE.match(first):
        for sentence in rest:
            if not _RESET_SENTENCE_RE.match(_sentence_core(sentence)):
                return None
        seconds = native_warning_reset_seconds(body)
        if seconds is not None and seconds >= _NATIVE_WALL_MIN_RESET_SECONDS:
            return "quota"
        return None
    if _AUTH_NOTICE_RE.match(first):
        for sentence in rest:
            if _AUTH_FOLLOWUP_RE.match(_sentence_core(sentence)):
                continue
            return None
        return "auth"
    return None


def classify_native_failure_text(text: object) -> str | None:
    """``\"quota\"``, ``\"auth\"`` or ``None`` for native RPC/stderr error text.

    Looser than :func:`classify_native_warning`: an error body need not start
    with the warning sign. Generic throttles without a long reset and plain
    billing/congestion text stay ``None``.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    lowered = text.lower()
    if _quota_wall_phrase(lowered):
        return "quota"
    if is_auth_failure_text(lowered):
        return "auth"
    return None


def is_auth_failure_text(text: str) -> bool:
    """True when agy text says the operator still has to sign in."""
    lowered = _lower(text)
    return any(phrase in lowered for phrase in _AUTH_PHRASES)


def is_cold_mcp_preload_warning(text: str) -> bool:
    """True for agy's cold MCP preload deadline warning.

    That warning is not quota exhaustion and must not select fallback.
    """
    lowered = _lower(text)
    if "context deadline exceeded" not in lowered:
        return False
    return "preload" in lowered or "mcp" in lowered


def classify_error_text(text: str) -> tuple[str, bool]:
    """Return ``(reason, fallback_eligible)`` for one agy or ACP error string.

    Only ``rate_limit``, ``billing``, and ``upstream_rate_limit`` are
    fallback-eligible. An overloaded transport stays ``("overloaded", False)``
    unless the text also names rate-limit, billing, or quota exhaustion.
    """
    lowered = _lower(text)
    reason = _classify_reason(lowered, text if isinstance(text, str) else str(text or ""))
    return (reason, reason in _FALLBACK_REASONS)


def _classify_reason(lowered: str, original: str) -> str:
    if _hard_billing(lowered):
        return "billing"
    if _quota_mention(lowered):
        return "rate_limit" if _transient(lowered) else "billing"
    if _upstream(lowered):
        return "upstream_rate_limit"
    if _rate(lowered) or _explicit_429(lowered):
        return "rate_limit"
    if is_cold_mcp_preload_warning(original):
        return "cold_mcp_preload"
    if any(phrase in lowered for phrase in _OVERLOADED_PHRASES):
        return "overloaded"
    if is_auth_failure_text(original):
        return "auth_required"
    if "deadline exceeded" in lowered or "timed out" in lowered or "timeout" in lowered:
        return "timeout"
    return "unknown"


def _lower(text: object) -> str:
    if isinstance(text, str):
        return text.lower()
    return str(text or "").lower()


def _hard_billing(lowered: str) -> bool:
    return any(phrase in lowered for phrase in _HARD_BILLING_PHRASES)


def _quota_mention(lowered: str) -> bool:
    return any(phrase in lowered for phrase in _QUOTA_PHRASES)


def _transient(lowered: str) -> bool:
    return any(phrase in lowered for phrase in _TRANSIENT_PHRASES)


def _upstream(lowered: str) -> bool:
    if (
        "upstream_rate_limit" in lowered
        or "upstream rate limit" in lowered
        or "upstream rate-limit" in lowered
    ):
        return True
    return "upstream" in lowered and any(
        phrase in lowered for phrase in ("rate limit", "rate_limit", "too many requests")
    )


def _rate(lowered: str) -> bool:
    return any(phrase in lowered for phrase in _RATE_PHRASES)


def _explicit_429(lowered: str) -> bool:
    if lowered.strip() == "429":
        return True
    return any(token in lowered for token in ("http 429", "status 429", "code 429", "(429)"))
