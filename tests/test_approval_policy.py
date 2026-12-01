"""Admission and ACP permission decisions. Offline, no agy process."""

from __future__ import annotations

import json

import pytest

from agent.redact import redact_sensitive_text
from approval_policy import (
    LOCAL_SURFACES,
    admit,
    decide,
    get_surface_fn,
    set_surface_fn,
)
from errors import CallerKindRefusedError
from fakes_proc import PERMISSION_OPTIONS, Agent
from gateway.session_finite import finite_turn_scope
import approval_policy
import session_proc


_LEAKY_APPROVAL_ENV = (
    "HERMES_EXEC_ASK",
    "HERMES_GATEWAY_SESSION",
    "HERMES_INTERACTIVE",
    "HERMES_SESSION_PLATFORM",
    "HERMES_SESSION_KEY",
    "HERMES_YOLO_MODE",
)


@pytest.fixture(autouse=True)
def _reset_surface(monkeypatch) -> None:
    for name in _LEAKY_APPROVAL_ENV:
        monkeypatch.delenv(name, raising=False)
    set_surface_fn(None)
    yield
    set_surface_fn(None)


def test_surface_constants_and_setter_does_not_call() -> None:
    assert LOCAL_SURFACES == frozenset({"cli", "tui", "desktop", "gui", "acp", "local"})
    calls: list[int] = []

    def surface() -> str:
        calls.append(1)
        return "cli"

    set_surface_fn(surface)
    assert calls == []
    assert get_surface_fn() is surface
    set_surface_fn(None)
    assert get_surface_fn() is None


def test_admit_kind_matrix() -> None:
    cases = (
        (dict(platform="cron"), "cron"),
        (dict(_delegate_depth=2), "subagent"),
        (dict(_persist_disabled=True), "fork"),
        (dict(_oneshot_session=True), "oneshot"),
        (dict(session_id=""), "oneshot"),
    )
    for updates, kind in cases:
        agent = Agent(session_id="missing-approval-row", platform="cli")
        for name, value in updates.items():
            setattr(agent, name, value)
        calls: list[str] = []
        set_surface_fn(lambda: calls.append("surface") or "cli")
        with pytest.raises(CallerKindRefusedError) as caught:
            admit(agent)
        assert caught.value.kind == kind
        assert calls == []
        assert caught.value.code == f"caller_kind_refused:{kind}"


@pytest.mark.parametrize("flag", ["1", "true", "yes", " TRUE ", "Yes"])
def test_single_query_env_refuses_operator(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", flag)
    calls: list[str] = []
    set_surface_fn(lambda: calls.append("surface") or "cli")
    agent = Agent(session_id="missing-approval-env", platform="cli")
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent)
    assert caught.value.kind == "oneshot"
    assert calls == []


@pytest.mark.parametrize("flag", ["", "0", "false", "no"])
def test_single_query_false_values_admit(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", flag)
    agent = Agent(session_id="missing-approval-env-ok", platform="cli")
    assert admit(agent) is None


def test_finite_turn_required_refuses_operator() -> None:
    agent = Agent(session_id="missing-approval-finite", platform="cli")
    with finite_turn_scope(True):
        with pytest.raises(CallerKindRefusedError) as caught:
            admit(agent)
    assert caught.value.kind == "oneshot"
    with finite_turn_scope(False):
        assert admit(agent) is None


def test_surface_matrix(monkeypatch) -> None:
    agent = Agent(session_id="missing-approval-surface", platform="")

    def _source(value: str):
        monkeypatch.setattr(approval_policy, "session_source", lambda: value)

    set_surface_fn(lambda: "telegram")
    _source("")
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent)
    assert caught.value.kind == "non_local_surface"

    set_surface_fn(lambda: "")
    agent.platform = ""
    _source("webhook")
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent)
    assert caught.value.kind == "non_local_surface"

    _source("local")
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent)
    assert caught.value.kind == "non_local_surface"

    _source("")
    assert admit(agent) is None

    _source("cli")
    assert admit(agent) is None

    set_surface_fn(lambda: "local")
    _source("webhook")
    assert admit(agent) is None

    set_surface_fn(lambda: " CLI ")
    assert admit(agent) is None

    set_surface_fn(lambda: "")
    agent.platform = "cli"
    _source("webhook")
    assert admit(agent) is None


def test_surface_exception_fails_closed_without_platform_fallback(monkeypatch) -> None:
    agent = Agent(platform="cli", session_id="surface-boom")

    def boom() -> str:
        raise RuntimeError("surface down")

    set_surface_fn(boom)
    closed: list[object] = []
    monkeypatch.setattr(session_proc, "has_live", lambda value: True)
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent, on_refuse_close=lambda value: closed.append(value))
    assert caught.value.kind == "non_local_surface"
    assert closed == [agent]


def test_refuse_closes_live_child_before_raise(monkeypatch) -> None:
    agent = Agent(platform="cron", session_id="live-cron")
    closed: list[object] = []
    monkeypatch.setattr(session_proc, "has_live", lambda value: True)
    monkeypatch.setattr(session_proc, "close_session", lambda value: closed.append(("default", value)))
    with pytest.raises(CallerKindRefusedError):
        admit(agent)
    assert closed == [("default", agent)]


def test_custom_closer_and_skip_when_not_live(monkeypatch) -> None:
    agent = Agent(platform="cron", session_id="live-cron-2")
    default: list[object] = []
    custom: list[object] = []
    monkeypatch.setattr(session_proc, "has_live", lambda value: True)
    monkeypatch.setattr(session_proc, "close_session", lambda value: default.append(value))
    with pytest.raises(CallerKindRefusedError):
        admit(agent, on_refuse_close=lambda value: custom.append(value))
    assert custom == [agent]
    assert default == []

    monkeypatch.setattr(session_proc, "has_live", lambda value: False)
    custom.clear()
    with pytest.raises(CallerKindRefusedError):
        admit(agent, on_refuse_close=lambda value: custom.append(value))
    assert custom == []


def test_shell_uses_only_command_guards(monkeypatch) -> None:
    seen: list[tuple] = []

    def guards(command, env_type, approval_callback=None, has_host_access=True):
        seen.append((command, env_type, approval_callback, has_host_access))
        return {"approved": True}

    def boom(*_args, **_kwargs):
        raise AssertionError("approval bypass or tool approval was called for a shell")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    raw = {"CommandLine": "echo from-raw", "command": "echo from-key"}
    result = decide(
        "terminal",
        "title must not matter",
        PERMISSION_OPTIONS,
        kind=" execute ",
        command="echo from-kw",
        raw_input=raw,
    )
    assert seen == [("echo from-raw", "local", None, True)]
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}

    seen.clear()
    decide("terminal", "", PERMISSION_OPTIONS, command="echo only-kw")
    assert seen[0][0] == "echo only-kw"

    seen.clear()
    decide("terminal", "", PERMISSION_OPTIONS, args={"command": "echo from-args"})
    assert seen[0][0] == "echo from-args"

    monkeypatch.setattr(approval_policy, "check_all_command_guards", lambda *a, **k: {"approved": False})
    denied = decide("terminal", "", PERMISSION_OPTIONS, kind="execute", command="echo no")
    assert denied["outcome"]["optionId"] == "deny"


def test_non_shell_bypass_skips_tool_approval(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("request_tool_approval")

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("guards")),
    )
    result = decide("read", "ignored", PERMISSION_OPTIONS, kind="read", raw_input={"path": "a"})
    assert result["outcome"]["optionId"] == "allow"


def test_non_shell_redacts_canonical_json_and_empty_rule_key(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    token = "sk-" + ("c" * 20)
    raw = {"path": "notes.txt", "token": token}
    seen: list[tuple] = []
    real = approval_policy.request_tool_approval

    def spy(tool_name, reason, *, rule_key="", approval_callback=None):
        seen.append((tool_name, reason, rule_key, approval_callback))
        return real(tool_name, reason, rule_key=rule_key, approval_callback=approval_callback)

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(approval_policy, "request_tool_approval", spy)
    result = decide(
        "mcp_hermes-tools_todo_list",
        "TITLE SHOULD NOT BE THE REASON",
        PERMISSION_OPTIONS,
        kind="read",
        raw_input=raw,
    )
    assert len(seen) == 1
    tool_name, reason, rule_key, callback = seen[0]
    expected = redact_sensitive_text(
        json.dumps(raw, sort_keys=True, default=str),
        force=True,
    )
    assert tool_name == "mcp_hermes-tools_todo_list"
    assert rule_key == ""
    assert callback is None
    assert token not in reason
    assert reason == expected
    assert reason != json.dumps(raw, sort_keys=True, default=str)
    assert "TITLE SHOULD NOT BE THE REASON" not in reason
    assert result["outcome"]["optionId"] == "deny"


def test_reason_argument_is_not_the_approval_text(monkeypatch) -> None:
    raw = {"path": "notes.txt"}
    seen: list[str] = []

    def spy(tool_name, reason, *, rule_key="", approval_callback=None):
        seen.append(reason)
        return {"approved": False}

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(approval_policy, "request_tool_approval", spy)
    decide("read", "title text", PERMISSION_OPTIONS, raw_input=raw, args={"toolSummary": "summary text"})
    expected = redact_sensitive_text(json.dumps(raw, sort_keys=True, default=str), force=True)
    assert seen == [expected]
    assert "title text" not in seen[0]
    assert "summary text" not in seen[0]


def test_missing_allow_once_never_selects_standing_or_first_option(monkeypatch) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    standing = [
        {"optionId": "always", "kind": "allow_always"},
        {"optionId": "session", "kind": "allow_session"},
        {"optionId": "deny", "kind": "reject_once"},
    ]
    selected = decide("read", "", standing, raw_input={"path": "a"})
    assert selected["outcome"] == {"outcome": "selected", "optionId": "deny"}

    no_reject = [
        {"optionId": "always", "kind": "allow_always"},
        {"optionId": "session", "kind": "allow_session"},
    ]
    assert decide("read", "", no_reject, raw_input={"path": "a"}) == {
        "outcome": {"outcome": "cancelled"}
    }
    assert decide("read", "", None, raw_input={"path": "a"}) == {"outcome": {"outcome": "cancelled"}}
    assert decide("read", "", "not-a-list", raw_input={"path": "a"}) == {
        "outcome": {"outcome": "cancelled"}
    }


def test_deny_does_not_select_allow_once(monkeypatch) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(
        approval_policy,
        "request_tool_approval",
        lambda *args, **kwargs: {"approved": False},
    )
    result = decide("read", "", PERMISSION_OPTIONS, raw_input={"path": "a"})
    assert result["outcome"]["optionId"] == "deny"
    assert result["outcome"]["optionId"] != "allow"
    assert result["outcome"]["optionId"] != "always"
