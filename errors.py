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

__all__ = [
    "AgyAcpError",
    "AgyExitedError",
    "AgyNotFoundError",
    "AgyPromptTimeoutError",
    "AcpRejectedError",
    "AuthRequiredError",
    "CallerKindRefusedError",
    "classify_error_text",
    "is_auth_failure_text",
    "is_cold_mcp_preload_warning",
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


class AuthRequiredError(AgyAcpError):
    """agy has no usable sign-in for this process."""

    code = "auth_required"

    def __init__(
        self,
        message: str = "Antigravity sign-in is required before this profile can start an agy session.",
    ) -> None:
        self.code = "auth_required"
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
