"""Prompt-lane login recovery: native warning shapes and failure results.

Every child/process is a stub; no ``agy`` is spawned, no credential or meter
file is read. The Hermes host helpers are the real core ones.
"""

from __future__ import annotations

import json

import pytest

from errors import (
    AuthRequiredError,
    classify_native_failure_text,
    classify_native_warning,
    native_warning_reset_seconds,
)

_WARN_PREFIX = "\u26a0"


# --- native warning-only success classifier (strict one-line message) ------


@pytest.mark.parametrize(
    "text",
    [
        f"{_WARN_PREFIX} Individual quota reached. Please upgrade your subscription to "
        "increase your limits. Resets in 31h 45m 12s.",
        f"{_WARN_PREFIX}\ufe0f Individual quota reached. Please upgrade your subscription to "
        "increase your limits. Resets in 33h11m28s.",
        f"{_WARN_PREFIX} QUOTA REACHED. Resets in 2 hours 5 minutes.",
        f"{_WARN_PREFIX} Usage limit reached. Resets in 10m.",
        f"{_WARN_PREFIX} Individual quota exceeded. Resets in 1d 2h.",
        f"\n  {_WARN_PREFIX} Individual quota reached. Resets in 5h.\n",
        f"{_WARN_PREFIX} Rate limit reached. Resets in 2h 10m.",
    ],
)
def test_native_quota_warning_shape_is_detected(text: str) -> None:
    assert classify_native_warning(text) == "quota"


def test_native_warning_countdown_parses_to_seconds() -> None:
    assert (
        native_warning_reset_seconds(
            f"{_WARN_PREFIX} Individual quota reached. Resets in 31h 45m 12s."
        )
        == 114312.0
    )
    assert (
        native_warning_reset_seconds(
            f"{_WARN_PREFIX} Individual quota reached. Resets in 33h11m28s."
        )
        == 119488.0
    )
    assert (
        native_warning_reset_seconds(f"{_WARN_PREFIX} QUOTA REACHED. Resets in 2 hours 5 minutes.")
        == 7500.0
    )
    assert (
        native_warning_reset_seconds(f"{_WARN_PREFIX} QUOTA REACHED. Resets in 1d 2h.") == 93600.0
    )
    assert native_warning_reset_seconds(f"{_WARN_PREFIX} QUOTA REACHED. No countdown here.") is None


def test_native_login_warning_shape_is_detected() -> None:
    assert classify_native_warning(f"{_WARN_PREFIX} You are not logged in. Run agy login.") == "auth"
    assert classify_native_warning(f"{_WARN_PREFIX} Authentication required.") == "auth"


@pytest.mark.parametrize(
    "text",
    [
        # Quoted inside prose / a code block / a multi-line answer: not a warning-only turn.
        'The command printed "\u26a0 Individual quota reached. Resets in 31h." and exited 0.',
        f"Here is what agy said:\n{_WARN_PREFIX} Individual quota reached. Resets in 31h 45m 12s.",
        f"{_WARN_PREFIX} Individual quota reached. Resets in 31h 45m 12s.\nsecond line",
        f"> {_WARN_PREFIX} Individual quota reached. Resets in 31h 45m 12s.",
        f"`{_WARN_PREFIX} Individual quota reached. Resets in 31h 45m 12s.`",
        # A short throttle warning is not an exhaustion wall.
        f"{_WARN_PREFIX} Rate limit reached. Resets in 30s.",
        f"{_WARN_PREFIX} Too many requests. Resets in 10 minutes.",
        # Another warning kind is not a login failure.
        f"{_WARN_PREFIX} Model deprecated, please choose another.",
    ],
)
def test_native_warning_negatives(text: str) -> None:
    assert classify_native_warning(text) is None


def test_explicit_quota_phrase_needs_no_countdown() -> None:
    assert classify_native_warning(f"{_WARN_PREFIX} Individual quota reached.") == "quota"


def test_native_failure_text_matches_rpc_error_bodies() -> None:
    """Loose shape for native RPC/stderr error text (not a one-line assistant reply)."""
    assert (
        classify_native_failure_text(
            "Error: \u26a0 Individual quota reached. Please upgrade your subscription to "
            "increase your limits. Resets in 41h 5m 9s."
        )
        == "quota"
    )
    assert classify_native_failure_text("QUOTA EXCEEDED (quota reached)") == "quota"
    assert classify_native_failure_text("You are not logged in") == "auth"
    assert classify_native_failure_text("resource exhausted") is None
    assert classify_native_failure_text("rate limit reached, retry in 5s") is None
    assert classify_native_failure_text("billing hard limit") is None


# --- runtime failure results for LoginUnavailable --------------------------

from agent.error_surface import build_error_surface_from_result  # noqa: E402
from fakes import FallbackAgent  # noqa: E402
from fakes_proc import Agent  # noqa: E402
import runtime  # noqa: E402
from session_proc import TransportSignal as ProcTransport  # noqa: E402

try:
    from login_accounts import InvalidAccountsConfigError, LoginUnavailable
except ImportError:  # pragma: no cover - package-style import
    from .login_accounts import InvalidAccountsConfigError, LoginUnavailable

_RESET_ISO = "2027-01-02T21:51:00+00:00"
_RESET_EPOCH = 1798926660.0


def _stub_runtime(monkeypatch, *, ensure=None, prompt=None, admit: bool = True) -> None:
    if admit:
        monkeypatch.setattr(runtime, "admit", lambda *_args, **_kwargs: None)
    if ensure is not None:
        monkeypatch.setattr(runtime, "ensure", ensure)
    if prompt is not None:
        monkeypatch.setattr(runtime, "prompt", prompt)


@pytest.mark.parametrize(
    ("reason", "failure_reason"),
    [
        ("signed_out", "auth"),
        ("weekly", "rate_limit"),
        ("5h", "rate_limit"),
        ("quota", "rate_limit"),
        ("missing", "host_error"),
        ("unknown", "host_error"),
    ],
)
def test_login_unavailable_result_shape(
    monkeypatch, reason: str, failure_reason: str
) -> None:
    reset_at = _RESET_ISO if reason in ("weekly", "5h") else None

    def ensure(*_args, **_kwargs):
        raise LoginUnavailable(reason, login_id="primary", reset_at=reset_at)

    cleared: list[object] = []
    monkeypatch.setattr(runtime, "clear_binding", lambda agent: cleared.append(agent))
    _stub_runtime(
        monkeypatch,
        ensure=ensure,
        prompt=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("prompt ran")),
    )
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(Agent(), user_message="hi", messages=messages)

    assert result["error"] == f"login_unavailable:{reason}"
    assert result["failure_reason"] == failure_reason
    assert result["failure_retryable"] is False
    assert result["completed"] is False
    assert result["partial"] is True
    assert result["failed"] is True
    assert result["api_calls"] == 0
    assert result["login_recovery"] == {"reason": reason, "label": "primary"}
    if reset_at:
        assert result["failure_resets_at"] == pytest.approx(_RESET_EPOCH)
    else:
        assert "failure_resets_at" not in result
    assert result["messages"] == messages
    assert cleared == []
    text = result["final_response"]
    assert "primary" in text
    assert "cold cache" in text.lower()
    assert "/model" in text
    if reason == "signed_out":
        assert "default" not in text.lower()


def test_invalid_accounts_config_result(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise InvalidAccountsConfigError("accounts must be a mapping")

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_accounts_invalid"
    assert result["failure_reason"] == "host_error"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "unknown", "label": ""}
    text = result["final_response"]
    assert "accounts configuration" in text
    assert "cold cache" in text.lower()


def test_hidden_fork_login_failure_has_no_operator_recovery_fields(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)

    _stub_runtime(monkeypatch, ensure=ensure)
    fork = Agent()
    fork._persist_disabled = True  # ephemeral / hidden turn
    result = runtime.run_turn(fork, user_message="hi")
    assert result["error"] == "login_unavailable:weekly"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["completed"] is False
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result


def test_background_review_login_failure_has_no_operator_fields(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise LoginUnavailable("signed_out", login_id="primary")

    _stub_runtime(monkeypatch, ensure=ensure)
    review = Agent()
    review._memory_write_origin = "background_review"
    result = runtime.run_turn(review, user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_retryable"] is False
    assert "login_recovery" not in result


def test_subagent_login_failure_has_no_operator_fields(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise LoginUnavailable("missing", login_id="primary")

    _stub_runtime(monkeypatch, ensure=ensure)
    monkeypatch.setattr(runtime, "derive_caller_kind", lambda _agent: "subagent")
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:missing"
    assert "login_recovery" not in result


@pytest.mark.parametrize("reason", ["signed_out", "weekly", "5h", "quota", "missing", "unknown"])
def test_login_unavailable_result_never_activates_fallback(monkeypatch, reason: str) -> None:
    def ensure(*_args, **_kwargs):
        raise LoginUnavailable(reason, login_id="primary", reset_at=_RESET_ISO)

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(), user_message="hi")
    agent = FallbackAgent()
    agent.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(agent, result) is False
    assert agent.reasons == []


def test_login_result_maps_through_real_error_surface(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(), user_message="hi")
    surface = build_error_surface_from_result(
        result, provider="hermes-agy", model="gemini-4-neon"
    )
    assert surface is not None
    assert surface["code"] == "login_unavailable"
    assert surface["layer"] == "provider"
    assert surface["retryable"] is False
    assert surface["login_recovery"] == {"reason": "weekly", "label": "primary"}
    assert surface["resets_at"] == pytest.approx(_RESET_EPOCH)

    def sign_out(*_args, **_kwargs):
        raise LoginUnavailable("signed_out", login_id="primary")

    _stub_runtime(monkeypatch, ensure=sign_out)
    signed_out = runtime.run_turn(Agent(), user_message="hi")
    auth_surface = build_error_surface_from_result(
        signed_out, provider="hermes-agy", model="gemini-4-neon"
    )
    assert auth_surface is not None
    assert auth_surface["code"] == "login_unavailable"
    assert auth_surface["layer"] == "auth"
    assert auth_surface["retryable"] is False
    assert auth_surface["login_recovery"] == {"reason": "signed_out", "label": "primary"}
    assert "resets_at" not in auth_surface

    # A hidden fork carries no login_recovery tag: the core surface keeps the
    # plain failure mapping and no operator card tag.
    hidden = runtime.run_turn(Agent(), user_message="hi")
    fork = Agent()
    fork._persist_disabled = True
    _stub_runtime(monkeypatch, ensure=lambda *_a, **_k: (_ for _ in ()).throw(
        LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)
    ))
    hidden = runtime.run_turn(fork, user_message="hi")
    hidden_surface = build_error_surface_from_result(
        hidden, provider="hermes-agy", model="gemini-4-neon"
    )
    assert hidden_surface is not None
    assert "login_recovery" not in hidden_surface


# --- native warning-only success and native auth/quota signals -------------

import time  # noqa: E402

try:
    from login_accounts import Login
except ImportError:  # pragma: no cover - package-style import
    from .login_accounts import Login

_QUOTA_WARNING = (
    "\u26a0 Individual quota reached. Please upgrade your subscription to increase "
    "your limits. Resets in 31h 45m 12s."
)
_QUOTA_WARNING_SECONDS = 31 * 3600 + 45 * 60 + 12


class _NamedProc:
    """A proc carrying the pinned login identity the binding layer attaches."""

    def __init__(self, login: Login | None = None) -> None:
        self.attachment: dict = {}
        self.login = login


def _named_ensured(login: Login):
    class _Ensured:
        is_new_session = False
        proc = _NamedProc(login)

    return _Ensured()


_PRIMARY = Login(id="primary", label="Account A", root_id="root-a", gemini_dir="/var/empty/a")


def test_warning_only_quota_success_becomes_a_failed_turn(monkeypatch) -> None:
    persisted: list[object] = []

    def prompt(*_a, **_k):
        return {
            "final_response": _QUOTA_WARNING,
            "projected_messages": [{"role": "assistant", "content": _QUOTA_WARNING}],
            "stop_reason": "end_turn",
            "interrupted": False,
        }

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    monkeypatch.setattr(runtime, "persist_binding", lambda *a, **k: persisted.append(a) or True)
    monkeypatch.setattr(runtime, "clear_binding", lambda *a, **k: persisted.append(a) or True)
    before = time.time()
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(Agent(), user_message="hi", messages=messages)

    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["completed"] is False
    assert result["failed"] is True
    assert result["partial"] is True
    assert result["api_calls"] == 1
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert before + _QUOTA_WARNING_SECONDS - 5 <= result["failure_resets_at"] <= time.time() + _QUOTA_WARNING_SECONDS + 5
    # The warning never becomes an assistant transcript row, and the binding
    # survives so the session resumes after the reset.
    assert result["messages"] == messages
    assert persisted == []
    text = result["final_response"]
    assert "Account A" in text
    assert "cold cache" in text.lower()
    assert "/model" in text
    assert "Weekly" not in text and "weekly" not in text  # the warning names no window
    surface = build_error_surface_from_result(result, provider="hermes-agy", model="m")
    assert surface is not None
    assert surface["code"] == "login_unavailable"
    assert surface["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert surface["retryable"] is False
    assert surface["resets_at"] == pytest.approx(result["failure_resets_at"])


def test_quoted_or_multiline_warning_stays_a_normal_reply(monkeypatch) -> None:
    for text in (
        'The command printed "\u26a0 Individual quota reached. Resets in 31h." and exited 0.',
        f"Here is what agy said:\n{_QUOTA_WARNING}",
        f"{_QUOTA_WARNING}\nsecond line",
        f"> {_QUOTA_WARNING}",
    ):
        _stub_runtime(
            monkeypatch,
            ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
            prompt=lambda *_a, _t=text, **_k: {
                "final_response": _t,
                "stop_reason": "end_turn",
                "interrupted": False,
            },
        )
        result = runtime.run_turn(Agent(), user_message="hi")
        assert result["error"] is None, text
        assert result["completed"] is True
        assert "login_recovery" not in result


def test_warning_only_sign_out_becomes_signed_out_failure(monkeypatch) -> None:
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=lambda *_a, **_k: {
            "final_response": "\u26a0 You are not logged in. Run agy login.",
            "stop_reason": "end_turn",
            "interrupted": False,
        },
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "signed_out", "label": "Account A"}
    assert "failure_resets_at" not in result
    assert "default" not in result["final_response"].lower()


def test_hidden_fork_warning_failure_keeps_no_operator_fields(monkeypatch) -> None:
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=lambda *_a, **_k: {
            "final_response": _QUOTA_WARNING,
            "stop_reason": "end_turn",
            "interrupted": False,
        },
    )
    fork = Agent()
    fork._persist_disabled = True
    result = runtime.run_turn(fork, user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_retryable"] is False
    assert result["completed"] is False
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result


def test_native_auth_required_on_named_login_is_signed_out_recovery(monkeypatch) -> None:
    def prompt(*_a, **_k):
        raise AuthRequiredError()

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "signed_out", "label": "Account A"}
    assert "Account A" in result["final_response"]
    assert "default" not in result["final_response"].lower()


def test_legacy_auth_required_keeps_existing_shape_and_no_recovery_tag(monkeypatch) -> None:
    def prompt(*_a, **_k):
        raise AuthRequiredError()

    _stub_runtime(monkeypatch, ensure=lambda *_a, **_k: _Ensured(), prompt=prompt)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "auth_required"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["final_response"] == str(AuthRequiredError())
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result
    surface = build_error_surface_from_result(result, provider="hermes-agy", model="m")
    assert surface is not None
    assert surface["code"] == "auth"

    fork = Agent()
    fork._persist_disabled = True
    hidden = runtime.run_turn(fork, user_message="hi")
    assert hidden["error"] == "auth_required"
    assert "login_recovery" not in hidden


def test_legacy_unconfigured_warning_only_success_keeps_baseline_success(
    monkeypatch,
) -> None:
    """Baseline parity: with no configured/named login the warning text stays a reply."""
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _Ensured(),
        prompt=lambda *_a, **_k: {
            "final_response": _QUOTA_WARNING,
            "stop_reason": "end_turn",
            "interrupted": False,
        },
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] is None
    assert result["completed"] is True
    assert not result.get("failed")
    assert result["final_response"] == _QUOTA_WARNING
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result
    assert build_error_surface_from_result(result, provider="hermes-agy", model="m") is None


def test_legacy_unconfigured_quota_transport_signal_keeps_baseline_fallback(
    monkeypatch,
) -> None:
    """Baseline parity: unconfigured quota-cause TransportSignal stays retryable + fallback."""

    def prompt(*_a, **_k):
        raise _signal_with_cause("rate_limit", _QUOTA_WARNING)

    _stub_runtime(monkeypatch, ensure=lambda *_a, **_k: _Ensured(), prompt=prompt)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is True
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is True
    assert fb.reasons


def test_legacy_unconfigured_partial_tool_rows_still_block_fallback(monkeypatch) -> None:
    """Baseline partial-tool-activity protection survives the new classification gate."""
    partial = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "run", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": "did something"},
    ]

    def prompt(*_a, **_k):
        signal = _signal_with_cause("rate_limit", _QUOTA_WARNING)
        signal.partial_messages = [dict(row) for row in partial]
        raise signal

    _stub_runtime(monkeypatch, ensure=lambda *_a, **_k: _Ensured(), prompt=prompt)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["partial_tool_activity"] is True
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False
    assert fb.reasons == []


class _RpcStub(RuntimeError):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.rpc_message = text


def _signal_with_cause(reason: str, text: str) -> Exception:
    try:
        raise _RpcStub(text)
    except Exception as cause:
        signal = ProcTransport(reason)
        signal.__cause__ = cause
        return signal


class _Ensured:
    is_new_session = False

    def __init__(self) -> None:
        self.proc = _NamedProc(None)


def test_transport_signal_with_native_quota_text_is_login_recovery(monkeypatch) -> None:
    def prompt(*_a, **_k):
        raise _signal_with_cause("rate_limit", _QUOTA_WARNING)

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    before = time.time()
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["api_calls"] == 1
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert before + _QUOTA_WARNING_SECONDS - 5 <= result["failure_resets_at"] <= time.time() + _QUOTA_WARNING_SECONDS + 5
    assert "cold cache" in result["final_response"].lower()
    agent = FallbackAgent()
    agent.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(agent, result) is False
    assert agent.reasons == []


def test_transport_signal_with_native_auth_text_is_signed_out_recovery(monkeypatch) -> None:
    def prompt(*_a, **_k):
        raise _signal_with_cause("billing", "Error: You are not logged in; run agy login")

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "signed_out", "label": "Account A"}


def test_plain_transport_signals_keep_their_existing_mapping_and_fallback(
    monkeypatch,
) -> None:
    def prompt(*_a, **_k):
        raise ProcTransport("rate_limit")

    _stub_runtime(monkeypatch, ensure=lambda *_a, **_k: _Ensured(), prompt=prompt)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is True
    assert "login_recovery" not in result
    agent = FallbackAgent()
    agent.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(agent, result) is True
    assert agent.reasons


# --- confirmed pinned exhaustion from fresh meter state --------------------

import hashlib  # noqa: E402
from datetime import UTC, datetime, timedelta  # noqa: E402
from pathlib import Path  # noqa: E402


def _write_accounts_home(monkeypatch, tmp_path: Path, *, label: str = "Account A") -> Login:
    gemini = tmp_path / "gemini-primary"
    gemini.mkdir()
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    config = home / "config.yaml"
    config.write_text(
        "plugins:\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      accounts:\n"
        "        primary:\n"
        f"          label: {label}\n"
        "          priority: 0\n"
        f"          gemini_dir: {gemini}\n",
        encoding="utf-8",
    )
    root_id = hashlib.sha256(str(gemini.resolve()).encode("utf-8")).hexdigest()
    return Login(id="primary", label=label, root_id=root_id, gemini_dir=str(gemini))


def _write_state(
    monkeypatch,
    tmp_path: Path,
    login: Login,
    *,
    observed_at: str | None = None,
    health: str = "exhausted",
    weekly_left: float = 0.0,
    short_left: float = 80.0,
    weekly_reset_at: str = _RESET_ISO,
) -> None:
    home = tmp_path / "hermes-home"
    state_path = home / "plugin-data" / "model-routing" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    seen = observed_at or datetime.now(UTC).isoformat()
    payload = {
        "agy_accounts": {
            "schema": 1,
            "stale_after_s": 3600,
            "accounts": {
                login.id: {
                    "label": login.label,
                    "priority": 0,
                    "root_id": login.root_id,
                    "status": "ok",
                    "observed_at": seen,
                    "models": ["gemini-4-neon"],
                    "pools": {
                        "agy-gemini": {
                            "health": health,
                            "eligible": health != "exhausted",
                            "weekly_left": weekly_left,
                            "short_left": short_left,
                            "weekly_reset_at": weekly_reset_at,
                            "short_reset_at": None,
                            "pace": 1.0,
                        }
                    },
                }
            },
        }
    }
    state_path.write_text(json.dumps(payload), encoding="utf-8")


def test_confirmed_pinned_exhaustion_turns_plain_rate_limit_into_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login)

    def prompt(*_a, **_k):
        raise ProcTransport("rate_limit")

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(login),
        prompt=prompt,
    )
    agent = Agent(model="gemini-4-neon")
    result = runtime.run_turn(agent, user_message="hi")
    assert result["error"] == "login_unavailable:weekly"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["api_calls"] == 1
    assert result["login_recovery"] == {"reason": "weekly", "label": "Account A"}
    assert result["failure_resets_at"] == pytest.approx(_RESET_EPOCH)
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False
    assert fb.reasons == []


def test_healthy_pinned_login_keeps_plain_rate_limit_and_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)

    def prompt(*_a, **_k):
        raise ProcTransport("rate_limit")

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(login),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_retryable"] is True
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is True


def test_stale_meter_state_does_not_confirm_exhaustion(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    old = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    _write_state(monkeypatch, tmp_path, login, observed_at=old)

    def prompt(*_a, **_k):
        raise ProcTransport("rate_limit")

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(login),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "rate_limit"
    assert "login_recovery" not in result


def test_configured_label_is_used_when_proc_carries_only_login_id(
    monkeypatch, tmp_path: Path
) -> None:
    _write_accounts_home(monkeypatch, tmp_path, label="Work Ultra")

    class _ProcWithId:
        attachment: dict = {}
        login = None
        login_id = "primary"

    class _EnsuredId:
        is_new_session = False
        proc = _ProcWithId()

    def ensure(*_a, **_k):
        raise LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["login_recovery"] == {"reason": "weekly", "label": "Work Ultra"}

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _EnsuredId(),
        prompt=lambda *_a, **_k: {
            "final_response": _QUOTA_WARNING,
            "stop_reason": "end_turn",
            "interrupted": False,
        },
    )
    warning_result = runtime.run_turn(Agent(), user_message="hi")
    assert warning_result["login_recovery"] == {"reason": "quota", "label": "Work Ultra"}


def test_partial_tool_rows_are_preserved_and_still_never_fallback(
    monkeypatch,
) -> None:
    partial = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "run", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": "did something"},
    ]

    def prompt(*_a, **_k):
        err = LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)
        err.partial_messages = [dict(row) for row in partial]
        raise err

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "login_unavailable:weekly"
    assert result["partial_tool_activity"] is True
    assert result["failure_retryable"] is False
    assert any(row.get("role") == "tool" for row in result["messages"])
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False
    assert fb.reasons == []


def test_hidden_fork_quota_result_never_activates_fallback_by_code(monkeypatch) -> None:
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=lambda *_a, **_k: {
            "final_response": _QUOTA_WARNING,
            "stop_reason": "end_turn",
            "interrupted": False,
        },
    )
    fork = Agent()
    fork._persist_disabled = True
    result = runtime.run_turn(fork, user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False
    assert fb.reasons == []


def test_tools_may_have_run_evidence_keeps_retryable_false_and_reset_display(
    monkeypatch,
) -> None:
    partial = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "run", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": "did something"},
    ]

    def prompt(*_a, **_k):
        err = LoginUnavailable("weekly", login_id="primary", reset_at=_RESET_ISO)
        err.partial_messages = [dict(row) for row in partial]
        raise err

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _named_ensured(_PRIMARY),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["partial_tool_activity"] is True
    # Core stamps tools_may_have_run at settlement; the surface must stay
    # non-retryable and keep the reset as display data for the tagged card.
    result["tools_may_have_run"] = True
    surface = build_error_surface_from_result(result, provider="hermes-agy", model="m")
    assert surface is not None
    assert surface["code"] == "login_unavailable"
    assert surface["retryable"] is False
    assert surface["tools_may_have_run"] is True
    assert surface["resets_at"] == pytest.approx(_RESET_EPOCH)


# --- r2: strict warning notices --------------------------------------------

_STRICT_WARNING_NEGATIVES = (
    "\u26a0 Never upgrade your subscription to fix a network timeout.",
    "\u26a0 The phrase \u2018Individual quota reached\u2019 is quoted here as an example.",
    "\u26a0 The warning \u201cYou are not logged in\u201d was quoted in the answer.",
    "\u26a0 \u201cAuthentication required\u201d is only an example here.",
    "\u26a0 Quota reached is what a careless reply would say, but this is prose.",
    "\u26a0 Individual quota reached. But here is a full paragraph explaining things further.",
    "\u26a0 You are not logged in to that forum; see its FAQ.",
    "\u26a0 Rate limit reached. Resets in 30s.",
    "\u26a0 Too many requests. Resets in 10 minutes.",
)


@pytest.mark.parametrize("text", _STRICT_WARNING_NEGATIVES)
def test_strict_warning_negatives_are_not_login_failures(text: str) -> None:
    assert classify_native_warning(text) is None


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("\u26a0 Quota reached.", "quota"),
        ("\u26a0 QUOTA REACHED. Resets in 30s.", "quota"),
        ("\u26a0 Individual quota exceeded. Resets in 30s.", "quota"),
        (
            "\u26a0 Individual quota reached. Please upgrade your subscription to "
            "increase your limits. Resets in 31h 45m 12s.",
            "quota",
        ),
        ("\u26a0 Usage limit reached. Resets in 10m.", "quota"),
        ("\u26a0 Usage quota exceeded.", "quota"),
        ("\u26a0 Rate limit reached. Resets in 2h 10m.", "quota"),
        ("\u26a0 You are not logged in. Run agy login.", "auth"),
        ("\u26a0 Authentication required.", "auth"),
        ("\u26a0 Please log in to continue.", "auth"),
    ],
)
def test_strict_warning_positives_keep_native_wording(text: str, kind: str) -> None:
    assert classify_native_warning(text) == kind


def test_named_healthy_warning_quotes_stay_normal_replies(monkeypatch, tmp_path: Path) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)
    for text in _STRICT_WARNING_NEGATIVES:
        _stub_runtime(
            monkeypatch,
            ensure=lambda *_a, _l=login, **_k: _named_ensured(_l),
            prompt=lambda *_a, _t=text, **_k: {
                "final_response": _t,
                "stop_reason": "end_turn",
                "interrupted": False,
            },
        )
        result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
        assert result["error"] is None, text
        assert result["completed"] is True, text
        assert result["final_response"] == text
        assert "login_recovery" not in result


# --- r2: explicit native failures inside session_proc ----------------------

import threading  # noqa: E402

import session_proc as sp  # noqa: E402
from acp_client import AcpRpcError  # noqa: E402


class _DeadNamedProc(_NamedProc):
    def __init__(self, login: Login | None, stderr_text: str) -> None:
        super().__init__(login)
        self.popen = None
        self.stderr_parts = [stderr_text]
        self.stderr_done = threading.Event()
        self.stderr_done.set()
        self.login_id = login.id if login is not None else "default"
        self.login_label = login.label if login is not None else "default"


def _dead_ensured(login: Login | None, stderr_text: str):
    class _E:
        is_new_session = False
        proc = _DeadNamedProc(login, stderr_text)

    return _E()


def _prompt_raise_dead(partial: list[dict] | None = None):
    def prompt(agent, proc, *_a, **_k):
        del agent
        try:
            sp._raise_dead(proc)
        except sp.TransportSignal as exc:
            if partial is not None:
                exc.partial_messages = [dict(row) for row in partial]
            raise

    return prompt


@pytest.mark.parametrize("meter", ["healthy", "stale_zero", "missing"])
def test_raise_dead_native_quota_stderr_is_login_recovery(
    monkeypatch, tmp_path: Path, meter: str
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    if meter == "healthy":
        _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)
    elif meter == "stale_zero":
        old = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
        _write_state(
            monkeypatch, tmp_path, login, observed_at=old, health="exhausted", weekly_left=0.0
        )
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _QUOTA_WARNING),
        prompt=_prompt_raise_dead(),
    )
    before = time.time()
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["failed"] is True
    assert result["completed"] is False
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert before + _QUOTA_WARNING_SECONDS - 5 <= result["failure_resets_at"] <= time.time() + _QUOTA_WARNING_SECONDS + 5
    assert "cold cache" in result["final_response"].lower()
    assert "Individual quota reached" not in result["final_response"]
    surface = build_error_surface_from_result(result, provider="hermes-agy", model="m")
    assert surface is not None
    assert surface["code"] == "login_unavailable"
    assert surface["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert surface["retryable"] is False
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False
    assert fb.reasons == []


def test_raise_dead_signal_carries_only_structured_native_fields(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    proc = _DeadNamedProc(login, f"startup failed: {_QUOTA_WARNING}")
    with pytest.raises(sp.TransportSignal) as excinfo:
        sp._raise_dead(proc)
    exc = excinfo.value
    assert exc.reason == "rate_limit"
    assert exc.native_kind == "quota"
    assert exc.native_reset_seconds == _QUOTA_WARNING_SECONDS
    assert exc.__cause__ is None
    assert str(exc) == "rate_limit"
    assert set(vars(exc)) == {"reason", "native_kind", "native_reset_seconds", "login_id"}
    assert "Individual quota reached" not in repr(vars(exc))
    assert "startup failed" not in repr(vars(exc))


def test_raise_dead_native_quota_during_ensure_startup_is_login_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)

    def ensure(*_a, **_k):
        sp._raise_dead(_DeadNamedProc(login, _QUOTA_WARNING))

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["api_calls"] == 0  # startup failure never reached a prompt
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert result["failure_resets_at"] == pytest.approx(
        time.time() + _QUOTA_WARNING_SECONDS, abs=8.0
    )
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_rpc_native_quota_during_startup_is_login_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)
    proc = _DeadNamedProc(login, "")

    def prompt(agent, _proc, *_a, **_k):
        del agent
        sp._raise_rpc(proc, "session/prompt", AcpRpcError("session/prompt", -32000, _QUOTA_WARNING))

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, ""),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert result["failure_resets_at"] == pytest.approx(
        time.time() + _QUOTA_WARNING_SECONDS, abs=8.0
    )
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_dead_native_auth_stderr_is_signed_out_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, "You are not logged in. Run agy login."),
        prompt=_prompt_raise_dead(),
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "signed_out", "label": "Account A"}


def test_raise_dead_short_429_and_billing_keep_baseline_mappings(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, "429 Too Many Requests, retry in 5s"),
        prompt=_prompt_raise_dead(),
    )
    throttled = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert throttled["error"] == "rate_limit"
    assert throttled["failure_reason"] == "rate_limit"
    assert throttled["failure_retryable"] is True
    assert "login_recovery" not in throttled
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, throttled) is True

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, "billing hard limit"),
        prompt=_prompt_raise_dead(),
    )
    billed = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert billed["error"] == "billing"
    assert billed["failure_reason"] == "billing"
    assert billed["failure_retryable"] is False
    assert "login_recovery" not in billed
    from test_runtime import hermes_agy_registered

    with hermes_agy_registered():
        fb2 = FallbackAgent()
        fb2.provider = "hermes-agy"
        fb2.api_mode = "agy_acp_delegated"
        assert runtime.activate_fallback(fb2, billed) is True


def test_raise_dead_native_quota_legacy_unconfigured_keeps_baseline(monkeypatch) -> None:
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(None, _QUOTA_WARNING),
        prompt=_prompt_raise_dead(),
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is True
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is True


def test_raise_dead_native_quota_partial_tool_rows_block_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    partial = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "run", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": "did something"},
    ]
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _QUOTA_WARNING),
        prompt=_prompt_raise_dead(partial=partial),
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["partial_tool_activity"] is True
    assert result["failure_retryable"] is False
    assert any(row.get("role") == "tool" for row in result["messages"])
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_dead_native_quota_hidden_fork_has_no_operator_fields(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _QUOTA_WARNING),
        prompt=_prompt_raise_dead(),
    )
    fork = Agent()
    fork._persist_disabled = True
    result = runtime.run_turn(fork, user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_retryable"] is False
    assert "login_recovery" not in result
    assert "failure_resets_at" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_rpc_native_quota_during_ensure_startup_is_login_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)

    def ensure(*_a, **_k):
        sp._raise_rpc(
            _DeadNamedProc(login, ""),
            "session/new",
            AcpRpcError("session/new", -32000, _QUOTA_WARNING),
        )

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}
    assert result["failure_resets_at"] == pytest.approx(
        time.time() + _QUOTA_WARNING_SECONDS, abs=8.0
    )
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


# --- r3: incidental stderr, weak notices, vanished config during startup ----

_INFO_STDERR = "INFO subscription quota refreshed. All models available."


def test_raise_rpc_invalid_params_with_incidental_quota_info_stays_rejected(
    monkeypatch,
) -> None:
    stderr_text = _INFO_STDERR

    def prompt(agent, proc, *_a, **_k):
        del agent
        sp._raise_rpc(
            proc, "session/prompt", AcpRpcError("session/prompt", -32602, "Invalid params")
        )

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(None, stderr_text),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "acp_rejected:session/prompt"
    assert result["failure_reason"] == "host_error"
    assert result["failure_retryable"] is False
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_rpc_invalid_params_with_incidental_quota_info_on_named_login(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)

    def prompt(agent, proc, *_a, **_k):
        del agent
        sp._raise_rpc(
            proc, "session/prompt", AcpRpcError("session/prompt", -32602, "Invalid params")
        )

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _INFO_STDERR),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "acp_rejected:session/prompt"
    assert result["failure_reason"] == "host_error"
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_rpc_transient_429_with_incidental_quota_info_is_not_exhaustion(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)

    def prompt(agent, proc, *_a, **_k):
        del agent
        sp._raise_rpc(
            proc,
            "session/prompt",
            AcpRpcError("session/prompt", -32000, "429 Too Many Requests"),
        )

    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _INFO_STDERR),
        prompt=prompt,
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is True
    assert "login_recovery" not in result


def test_raise_dead_weak_upgrade_subscription_stderr_keeps_baseline(monkeypatch) -> None:
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(None, "\u26a0 Upgrade your subscription."),
        prompt=_prompt_raise_dead(),
    )
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["error"] == "agy_exited:-1"
    assert result["failure_reason"] == "host_error"
    assert "login_recovery" not in result
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_raise_dead_weak_upgrade_subscription_on_named_login_keeps_baseline(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, "\u26a0 Upgrade your subscription."),
        prompt=_prompt_raise_dead(),
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "agy_exited:-1"
    assert result["failure_reason"] == "host_error"
    assert "login_recovery" not in result


def test_named_signal_remains_scoped_when_config_disappears_during_startup(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    (tmp_path / "hermes-home" / "config.yaml").unlink()

    def ensure(*_a, **_k):
        sp._raise_dead(_DeadNamedProc(login, _QUOTA_WARNING))

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["failure_reason"] == "rate_limit"
    assert result["failure_retryable"] is False
    assert result["login_recovery"] == {"reason": "quota", "label": "primary"}
    assert result["failure_resets_at"] == pytest.approx(
        time.time() + _QUOTA_WARNING_SECONDS, abs=8.0
    )
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


# --- r4: startup attribution and safe auth identity -------------------------


def test_auth_required_error_keeps_only_a_safe_login_id() -> None:
    plain = AuthRequiredError()
    assert plain.login_id == ""
    assert str(plain) == (
        "Antigravity sign-in is required before this profile can start an agy session."
    )
    assert AuthRequiredError(login_id="primary").login_id == "primary"
    assert AuthRequiredError(login_id="default").login_id == "default"
    for bad in ("../primary", "Primary", "a b", "x" * 49, "/tmp/x", "", "primary\n"):
        assert AuthRequiredError(login_id=bad).login_id == ""
    assert str(AuthRequiredError(login_id="primary")) == str(plain)


def test_session_proc_auth_failures_carry_the_proc_login_id(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    proc = _DeadNamedProc(login, "You are not logged in.")
    with pytest.raises(AuthRequiredError) as dead:
        sp._raise_dead(proc)
    assert dead.value.login_id == "primary"
    with pytest.raises(AuthRequiredError) as rpc:
        sp._raise_rpc(
            proc,
            "session/prompt",
            AcpRpcError("session/prompt", -32000, "You are not logged in"),
        )
    assert rpc.value.login_id == "primary"


def test_startup_auth_failure_after_config_removal_keeps_named_recovery(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    (tmp_path / "hermes-home" / "config.yaml").unlink()

    def ensure(*_a, **_k):
        sp._raise_dead(_DeadNamedProc(login, "You are not logged in. Run agy login."))

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:signed_out"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["api_calls"] == 0
    assert result["login_recovery"] == {"reason": "signed_out", "label": "primary"}
    text = result["final_response"]
    assert "primary" in text
    assert "default" not in text.lower()
    assert "Run agy login" not in text
    fb = FallbackAgent()
    fb.api_mode = "agy_acp_delegated"
    assert runtime.activate_fallback(fb, result) is False


def test_genuine_default_startup_auth_failure_stays_legacy(monkeypatch) -> None:
    def ensure(*_a, **_k):
        sp._raise_dead(_DeadNamedProc(None, "You are not logged in."))

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "auth_required"
    assert result["failure_reason"] == "auth"
    assert result["failure_retryable"] is False
    assert result["api_calls"] == 0
    assert result["final_response"] == str(AuthRequiredError())
    assert "login_recovery" not in result


def test_startup_transport_signal_is_not_counted_as_a_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)

    def ensure(*_a, **_k):
        raise ProcTransport("rate_limit")

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "rate_limit"
    assert result["failure_reason"] == "rate_limit"
    assert result["api_calls"] == 0


def test_startup_native_quota_signal_is_not_counted_as_a_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)

    def ensure(*_a, **_k):
        sp._raise_dead(_DeadNamedProc(login, _QUOTA_WARNING))

    _stub_runtime(monkeypatch, ensure=ensure)
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["api_calls"] == 0
    assert result["login_recovery"] == {"reason": "quota", "label": "Account A"}


def test_prompted_native_quota_signal_still_counts_as_a_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    login = _write_accounts_home(monkeypatch, tmp_path)
    _write_state(monkeypatch, tmp_path, login, health="ok", weekly_left=80.0)
    _stub_runtime(
        monkeypatch,
        ensure=lambda *_a, **_k: _dead_ensured(login, _QUOTA_WARNING),
        prompt=_prompt_raise_dead(),
    )
    result = runtime.run_turn(Agent(model="gemini-4-neon"), user_message="hi")
    assert result["error"] == "login_unavailable:quota"
    assert result["api_calls"] == 1
