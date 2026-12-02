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
    is_ephemeral_turn,
    resolve_agent_approval_callback,
    set_surface_fn,
)
from fakes_proc import PERMISSION_OPTIONS, Agent
from gateway.session_finite import finite_turn_scope
import approval_policy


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
    assert LOCAL_SURFACES == frozenset({"cli", "tui", "desktop", "gui", "acp", "local", "web"})
    calls: list[int] = []

    def surface() -> str:
        calls.append(1)
        return "cli"

    set_surface_fn(surface)
    assert calls == []
    assert get_surface_fn() is surface
    set_surface_fn(None)
    assert get_surface_fn() is None


def test_admit_accepts_every_single_user_caller() -> None:
    cases = (
        {},
        {"platform": "cron"},
        {"_delegate_depth": 2},
        {"_persist_disabled": True},
        {"_oneshot_session": True},
        {"session_id": ""},
        {"platform": "telegram"},
        {"platform": "slack"},
    )
    for updates in cases:
        agent = Agent(session_id="missing-approval-row", platform="cli")
        for name, value in updates.items():
            setattr(agent, name, value)
        calls: list[str] = []
        closed: list[object] = []
        set_surface_fn(lambda: calls.append("surface") or "cli")
        assert admit(agent, on_refuse_close=lambda value: closed.append(value)) is None
        assert calls == []
        assert closed == []


@pytest.mark.parametrize("flag", ["1", "true", "yes", " TRUE ", "Yes", "", "0", "false", "no"])
def test_single_query_env_still_admits(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", flag)
    calls: list[str] = []
    set_surface_fn(lambda: calls.append("surface") or "cli")
    agent = Agent(session_id="missing-approval-env", platform="cli")
    assert admit(agent) is None
    assert calls == []


def test_finite_turn_required_still_admits() -> None:
    agent = Agent(session_id="missing-approval-finite", platform="cli")
    with finite_turn_scope(True):
        assert admit(agent) is None
    with finite_turn_scope(False):
        assert admit(agent) is None


@pytest.mark.parametrize(
    "surface",
    ["cli", "tui", "desktop", "gui", "acp", "local", "web", "telegram", "slack", "webhook", "", " CLI "],
)
def test_every_surface_is_admitted(surface: str) -> None:
    agent = Agent(session_id="missing-approval-surface", platform="")
    calls: list[str] = []
    set_surface_fn(lambda: calls.append(surface) or surface)
    assert admit(agent) is None
    assert calls == []


def test_surface_exception_does_not_refuse() -> None:
    agent = Agent(platform="cli", session_id="surface-boom")

    def boom() -> str:
        raise RuntimeError("surface down")

    set_surface_fn(boom)
    closed: list[object] = []
    assert admit(agent, on_refuse_close=lambda value: closed.append(value)) is None
    assert closed == []


def test_is_ephemeral_turn_matrix(monkeypatch) -> None:
    assert is_ephemeral_turn(Agent(session_id="   ")) is True

    fork = Agent(session_id="missing-approval-row")
    fork._persist_disabled = True
    assert is_ephemeral_turn(fork) is True

    oneshot = Agent(session_id="missing-approval-row")
    oneshot._oneshot_session = True
    assert is_ephemeral_turn(oneshot) is True

    assert is_ephemeral_turn(Agent(session_id="missing-approval-row", platform="cron")) is True

    for flag in ("1", "true", "yes", " TRUE ", "Yes"):
        monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", flag)
        assert is_ephemeral_turn(Agent(session_id="missing-approval-row")) is True
    for flag in ("", "0", "false", "no"):
        monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", flag)
        assert is_ephemeral_turn(Agent(session_id="missing-approval-row", platform="cli")) is False
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)

    finite = Agent(session_id="missing-approval-finite")
    with finite_turn_scope(True):
        assert is_ephemeral_turn(finite) is True
    with finite_turn_scope(False):
        assert is_ephemeral_turn(finite) is False
    with finite_turn_scope(None):
        assert is_ephemeral_turn(finite) is False

    subagent = Agent(session_id="missing-approval-sub")
    subagent._delegate_depth = 2
    assert is_ephemeral_turn(subagent) is False

    for platform in ("cli", "web", "local", "telegram"):
        assert is_ephemeral_turn(Agent(session_id="missing-approval-row", platform=platform)) is False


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


def test_resolve_agent_approval_callback_reads_a_public_attribute() -> None:
    agent = Agent(session_id="callback-agent")
    assert resolve_agent_approval_callback(agent) is None

    def callback(*_args, **_kwargs):
        return {"approved": True}

    setattr(agent, "approval_callback", callback)
    assert resolve_agent_approval_callback(agent) is callback

    setattr(agent, "approval_callback", "not callable")
    assert resolve_agent_approval_callback(agent) is None


def test_decide_forwards_an_explicit_approval_callback(monkeypatch) -> None:
    guard_seen: list[object] = []
    tool_seen: list[object] = []

    def guards(command, env_type, approval_callback=None, has_host_access=True):
        del command, env_type, has_host_access
        guard_seen.append(approval_callback)
        return {"approved": True}

    def approval(tool_name, reason, *, rule_key="", approval_callback=None):
        del tool_name, reason, rule_key
        tool_seen.append(approval_callback)
        return {"approved": True}

    def callback(*_args, **_kwargs):
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(approval_policy, "request_tool_approval", approval)
    assert decide(
        "terminal", "", PERMISSION_OPTIONS, command="echo hi", approval_callback=callback
    )["outcome"]["optionId"] == "allow"
    assert decide(
        "read", "", PERMISSION_OPTIONS, raw_input={"path": "a"}, approval_callback=callback
    )["outcome"]["optionId"] == "allow"
    assert decide("read", "", PERMISSION_OPTIONS, raw_input={"path": "a"})["outcome"][
        "optionId"
    ] == "allow"
    assert guard_seen == [callback]
    assert tool_seen == [callback, None]

