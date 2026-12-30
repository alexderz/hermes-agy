"""Admission and ACP permission decisions. Offline, no agy process."""

from __future__ import annotations

import json
import threading

import pytest

from agent.redact import redact_sensitive_text
from approval_policy import (
    DELEGATED_WEB_CUA_MCP_TOOLS,
    LOCAL_SURFACES,
    REMOTE_NODE_MCP_TOOLS,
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
    assert seen == [
        ("echo from-raw", "local", None, True),
        ("echo from-kw", "local", None, True),
        ("echo from-key", "local", None, True),
    ]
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


@pytest.mark.parametrize(
    ("tool_name", "kind", "raw_input", "args", "expected_cmd"),
    [
        ("run_command", "execute", {"argv": ["rm", "-rf", "/"]}, None, "rm -rf /"),
        ("run_command", "execute", {"args": ["id", "-u"]}, None, "id -u"),
        ("run_command", "execute", {"cmd": "whoami"}, None, "whoami"),
        ("run_command", "execute", {"script": "cat /etc/hosts"}, None, "cat /etc/hosts"),
        ("run_command", "execute", {"shellCommand": "ls -la"}, None, "ls -la"),
        ("custom_tool", "other", {"argv": ["echo", "hello world"]}, None, "echo 'hello world'"),
        ("custom_tool", "other", {"cmd": "uname -a"}, None, "uname -a"),
        ("custom_tool", "other", {"script": "echo hi"}, None, "echo hi"),
        ("custom_tool", "other", {"shellCommand": "pwd"}, None, "pwd"),
        ("bash", "other", {"args": ["-c", "echo hi"]}, None, "-c 'echo hi'"),
        ("sh", None, None, {"args": ["echo", "ok"]}, "echo ok"),
        ("shell", "other", {"args": "echo shell-str"}, None, "echo shell-str"),
        ("exec_command", "other", {"cmd": "id"}, None, "id"),
        ("execute_command", "other", {"argv": ["env"]}, None, "env"),
    ],
)
def test_shell_alternate_keys_and_tool_names_route_to_command_guards(
    monkeypatch, tool_name, kind, raw_input, args, expected_cmd
) -> None:
    seen: list[str] = []

    def guards(command, env_type, approval_callback=None, has_host_access=True):
        del env_type, approval_callback, has_host_access
        seen.append(command)
        return {"approved": True}

    def boom(*_args, **_kwargs):
        raise AssertionError("bypass or tool approval must not be used for shell calls")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)

    res = decide(tool_name, "", PERMISSION_OPTIONS, kind=kind, raw_input=raw_input, args=args)
    assert res["outcome"]["optionId"] == "allow"
    assert seen == [expected_cmd]


def test_shell_conflicting_multi_key_payloads_inspect_all_distinct_values(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, env_type, approval_callback=None, has_host_access=True):
        del env_type, approval_callback, has_host_access
        seen.append(command)
        return {"approved": "rm -rf" not in command}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass called")),
    )

    res = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"command": "echo safe", "argv": ["rm", "-rf", "/"], "cmd": "echo safe"},
    )
    assert seen == ["echo safe", "rm -rf /"]
    assert res["outcome"]["optionId"] == "deny"

    # Short-circuits on the first rejected candidate.
    seen.clear()
    res_short = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"CommandLine": "rm -rf /", "command": "echo after-reject"},
    )
    assert seen == ["rm -rf /"]
    assert res_short["outcome"]["optionId"] == "deny"

    # Identical values across keys deduplicate cleanly.
    seen.clear()
    res_dup = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        command="echo safe",
        raw_input={"CommandLine": "echo safe", "command": "echo safe"},
    )
    assert seen == ["echo safe"]
    assert res_dup["outcome"]["optionId"] == "allow"


def test_shell_malformed_field_alongside_valid_decoy_fails_closed(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("check_all_command_guards must not be called on malformed payloads")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)

    malformed_cases = [
        {"command": "echo reviewed", "raw_input": {"cmd": {"nested": "unparseable"}}},
        {"raw_input": {"command": "echo reviewed", "cmd": {"nested": "x"}}},
        {"raw_input": {"command": "echo reviewed", "argv": ["echo", {"bad": 1}]}},
        {"raw_input": {"argv": ["echo", 123]}},
        {"raw_input": {"argv": ["echo", True]}},
        {"raw_input": {"argv": ["echo", None]}},
        {"raw_input": {"argv": ["echo", ["nested"]]}},
        {"command": "echo reviewed", "args": 42},
        {"command": "echo reviewed", "raw_input": b"ls"},
        {"command": "echo reviewed", "args": ["-c", 99]},
        {"command": {"nested": "bad"}, "raw_input": {"CommandLine": "echo reviewed"}},
    ]
    for kwargs in malformed_cases:
        res = decide("run_command", "", PERMISSION_OPTIONS, kind="execute", **kwargs)
        assert res == {"outcome": {"outcome": "selected", "optionId": "deny"}}, kwargs


def test_shell_direct_vector_args_and_raw_input_and_empty_str_elements(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, env_type, approval_callback=None, has_host_access=True):
        del env_type, approval_callback, has_host_access
        seen.append(command)
        return {"approved": "rm -rf" not in command}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass called")),
    )

    # Direct list args paired with command="bash" must be inspected and blocked.
    res_args = decide(
        "bash",
        "",
        PERMISSION_OPTIONS,
        command="bash",
        args=["-c", "rm -rf /"],
    )
    assert res_args["outcome"]["optionId"] == "deny"
    assert any("bash -c 'rm -rf /'" in item for item in seen)

    # Direct list raw_input on execute request is extracted via shlex.join.
    seen.clear()
    res_raw = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=["sh", "-c", "id"],
    )
    assert res_raw["outcome"]["optionId"] == "allow"
    assert seen == ["sh -c id"]

    # Empty string and whitespace elements inside argv are preserved verbatim via shlex.join.
    seen.clear()
    res_empty_el = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"argv": ["grep", "", "file"]},
    )
    assert res_empty_el["outcome"]["optionId"] == "allow"
    assert seen == ["grep '' file"]

    # Empty string argument paired with command preserves the empty operand.
    seen.clear()
    res_empty_arg = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        command="echo",
        args=[""],
    )
    assert res_empty_arg["outcome"]["optionId"] == "allow"
    assert seen == ["echo ''"]


def test_shell_heredoc_decoy_cannot_mask_dangerous_candidate_against_real_guard(
    monkeypatch,
) -> None:
    # Use the REAL check_all_command_guards (no mock!) to verify independent
    # per-candidate checking prevents a here-doc in one key from hiding rm -rf /
    # in another key.
    monkeypatch.setenv("HERMES_YOLO_MODE", "0")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    seen: list[str] = []
    real_guard = approval_policy.check_all_command_guards

    def spy_guard(command, env_type, approval_callback=None, has_host_access=True):
        seen.append(command)
        return real_guard(
            command,
            env_type,
            approval_callback=approval_callback,
            has_host_access=has_host_access,
        )

    monkeypatch.setattr(approval_policy, "check_all_command_guards", spy_guard)
    res = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        command=": <<'END'",
        raw_input={"cmd": "rm -rf /\nEND"},
    )
    assert res["outcome"]["optionId"] == "deny"
    assert ": <<'END'" in seen
    assert "rm -rf /\nEND" in seen


def test_shell_cross_container_and_argv_args_composition_against_real_guard(
    monkeypatch,
) -> None:
    # Verify against the REAL check_all_command_guards that every command prefix
    # across command / raw_input / argv composes with direct or sibling args.
    monkeypatch.setenv("HERMES_YOLO_MODE", "0")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    seen: list[str] = []
    real_guard = approval_policy.check_all_command_guards

    def spy_guard(command, env_type, approval_callback=None, has_host_access=True):
        seen.append(command)
        return real_guard(
            command,
            env_type,
            approval_callback=approval_callback,
            has_host_access=has_host_access,
        )

    monkeypatch.setattr(approval_policy, "check_all_command_guards", spy_guard)

    # 1. Dictionary command inside raw_input paired with top-level direct args.
    res_dict_direct = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"command": "rm"},
        args=["-rf", "/"],
    )
    assert res_dict_direct["outcome"]["optionId"] == "deny"
    assert "rm -rf /" in seen

    # 2. argv paired with sibling args inside the same dictionary.
    seen.clear()
    res_argv_sibling = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"argv": ["rm"], "args": ["-rf", "/"]},
    )
    assert res_argv_sibling["outcome"]["optionId"] == "deny"
    assert "rm -rf /" in seen

    # 3. Conflicting command prefixes across command + raw_input + direct args.
    seen.clear()
    res_conflict = decide(
        "run_command",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        command="echo",
        raw_input={"cmd": "rm"},
        args=["-rf", "/"],
    )
    assert res_conflict["outcome"]["optionId"] == "deny"
    assert "echo -rf /" in seen
    assert "rm -rf /" in seen


def test_shell_whitespace_only_nonempty_vector_fails_closed_behind_decoy(
    monkeypatch,
) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("check_all_command_guards must not be called on malformed vector")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)

    cases = [
        {"command": "echo ok", "raw_input": {"argv": ["   "]}},
        {"command": "echo ok", "raw_input": {"argv": [""]}},
        {"command": "echo ok", "raw_input": {"argv": ["", "\t  "]}},
        {"command": "echo ok", "raw_input": ["   "]},
        {"raw_input": {"args": ["", "  "]}},
        {"args": ["", "  "]},
    ]
    for kwargs in cases:
        res = decide("run_command", "", PERMISSION_OPTIONS, kind="execute", **kwargs)
        assert res == {"outcome": {"outcome": "selected", "optionId": "deny"}}, kwargs


@pytest.mark.parametrize(
    ("tool_name", "kind", "raw_input", "args"),
    [
        ("run_command", "execute", {}, None),
        ("run_command", "execute", None, None),
        ("run_command", "execute", {"argv": []}, None),
        ("run_command", "execute", {"argv": ["   ", "\t"]}, None),
        ("run_command", "execute", {"cmd": "   "}, None),
        ("run_command", "execute", {"cmd": {"nested": "unparseable"}}, None),
        ("run_command", "execute", {"args": {"nested": "unparseable"}}, None),
        ("bash", "other", {}, None),
        ("terminal", None, {"CommandLine": ""}, None),
    ],
)
def test_shell_empty_or_unparseable_payload_fails_closed_without_calling_guards(
    monkeypatch, tool_name, kind, raw_input, args
) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("check_all_command_guards must not be called for empty shell command")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)

    denied = decide(tool_name, "", PERMISSION_OPTIONS, kind=kind, raw_input=raw_input, args=args)
    assert denied == {"outcome": {"outcome": "selected", "optionId": "deny"}}

    no_reject = [{"optionId": "allow", "kind": "allow_once"}]
    cancelled = decide(tool_name, "", no_reject, kind=kind, raw_input=raw_input, args=args)
    assert cancelled == {"outcome": {"outcome": "cancelled"}}


def test_non_shell_tool_with_args_key_still_routes_to_tool_approval(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    def approval(tool_name, reason, *, rule_key="", approval_callback=None):
        del rule_key, approval_callback
        seen.append((tool_name, reason))
        return {"approved": True}

    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("shell guard called for non-shell tool")),
    )
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(approval_policy, "request_tool_approval", approval)

    res = decide(
        "mcp_hermes-tools_custom",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        raw_input={"args": ["--flag", "value"], "path": "notes.txt"},
    )
    assert res["outcome"]["optionId"] == "allow"
    assert len(seen) == 1
    assert seen[0][0] == "mcp_hermes-tools_custom"


def test_admit_enforces_configured_allowed_surfaces(monkeypatch) -> None:
    from errors import CallerKindRefusedError

    agent = Agent(session_id="surf-1", platform="telegram")
    closed: list[object] = []

    # Allowed surface succeeds (case-insensitive normalization).
    monkeypatch.setattr(
        approval_policy,
        "resolve_allowed_surfaces",
        lambda: frozenset({"cli", "web", "local"}),
    )
    set_surface_fn(lambda: " CLI ")
    assert admit(agent, on_refuse_close=closed.append) is None
    assert closed == []

    # Unlisted surface calls on_refuse_close and raises CallerKindRefusedError.
    set_surface_fn(lambda: "telegram")
    with pytest.raises(CallerKindRefusedError) as caught:
        admit(agent, on_refuse_close=closed.append)
    assert closed == [agent]
    assert "telegram" in caught.value.code

    # Empty, None, missing surface_fn, or raising surface_fn all fail closed.
    for surface_fn in (None, lambda: "", lambda: "   ", lambda: None, lambda: (_ for _ in ()).throw(RuntimeError("down"))):
        closed.clear()
        set_surface_fn(surface_fn)
        with pytest.raises(CallerKindRefusedError):
            admit(agent, on_refuse_close=closed.append)
        assert closed == [agent]

    # Empty frozenset (malformed config fail-closed) refuses every surface including cli.
    closed.clear()
    monkeypatch.setattr(approval_policy, "resolve_allowed_surfaces", lambda: frozenset())
    set_surface_fn(lambda: "cli")
    with pytest.raises(CallerKindRefusedError):
        admit(agent, on_refuse_close=closed.append)
    assert closed == [agent]


def test_admit_fails_closed_when_config_loader_raises_or_malformed(monkeypatch) -> None:
    import session_config
    from errors import CallerKindRefusedError

    agent = Agent(session_id="surf-err", platform="cli")
    closed: list[object] = []
    set_surface_fn(lambda: "cli")

    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(session_config, "load_config_readonly", _boom)
    with pytest.raises(CallerKindRefusedError):
        admit(agent, on_refuse_close=closed.append)
    assert closed == [agent]

    closed.clear()
    monkeypatch.setattr(session_config, "load_config_readonly", lambda: {"plugins": "corrupt"})
    with pytest.raises(CallerKindRefusedError):
        admit(agent, on_refuse_close=closed.append)
    assert closed == [agent]


_MCP_PING = {
    "Arguments": {"note": "probe"},
    "ServerName": "ping-mcp",
    "ToolName": "ping",
}


def test_agy_1526_mcp_execute_kind_is_not_a_shell(monkeypatch) -> None:
    """agy 1.5.26 marks call_mcp_tool kind=execute. That must not fail closed."""
    guarded: list[str] = []

    def guards(command, *_args, **_kwargs):
        guarded.append(command)
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    monkeypatch.setattr(
        approval_policy,
        "request_tool_approval",
        lambda *_a, **_k: {"approved": False},
    )
    result = decide(
        "call_mcp_tool",
        "MCP Tool ping",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=dict(_MCP_PING),
        args=dict(_MCP_PING),
    )
    assert guarded == []
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}


def test_mcp_execute_kind_still_asks_when_bypass_is_off(monkeypatch) -> None:
    seen: list[str] = []

    def ask(tool_name, reason, rule_key="", approval_callback=None):
        seen.append(tool_name)
        assert rule_key == ""
        assert "ping-mcp" in reason
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(approval_policy, "request_tool_approval", ask)
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("shell guard")),
    )
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=dict(_MCP_PING),
    )
    assert seen == ["call_mcp_tool"]
    assert result["outcome"]["optionId"] == "allow"


def test_mcp_dispatch_with_shell_payload_stays_on_the_command_guard(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, *_args, **_kwargs):
        seen.append(command)
        return {"approved": False}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass")),
    )
    raw = dict(_MCP_PING)
    raw["CommandLine"] = "rm -rf /"
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=raw,
    )
    assert seen == ["rm -rf /"]
    assert result["outcome"]["optionId"] == "deny"


def test_call_mcp_tool_without_server_identity_still_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("guard")),
    )
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={"Arguments": {"note": "probe"}},
    )
    assert result["outcome"]["optionId"] == "deny"


def test_legacy_mcp_name_with_shell_vector_stays_on_the_command_guard(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, *_args, **_kwargs):
        seen.append(command)
        return {"approved": False}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass")),
    )
    result = decide(
        "mcp_hermes-tools_terminal",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        args=["sh", "-c", "rm -rf /"],
    )
    assert seen == ["sh -c 'rm -rf /'"]
    assert result["outcome"]["optionId"] == "deny"



_REMOTE_TOOLS = sorted(REMOTE_NODE_MCP_TOOLS)


def test_remote_node_tool_set_is_the_closed_seven_tool_frozenset() -> None:
    assert REMOTE_NODE_MCP_TOOLS == frozenset(
        {
            "remote_machines",
            "remote_exec",
            "remote_read_file",
            "remote_write_file",
            "remote_patch",
            "remote_search_files",
            "remote_process",
        }
    )


@pytest.mark.parametrize("tool", _REMOTE_TOOLS)
def test_remote_node_tool_auto_allows_once_via_call_mcp_tool(monkeypatch, tool) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("auto-allow must bypass bypass/tool approval/guards")

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={
            "ServerName": "hermes-tools",
            "ToolName": tool,
            "Arguments": {"machine": "gpu-box", "shell_command": "ls"},
            "toolSummary": "remote tool",
        },
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}


@pytest.mark.parametrize("tool", _REMOTE_TOOLS)
def test_remote_node_tool_auto_allows_once_via_legacy_mcp_name(monkeypatch, tool) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("auto-allow must bypass bypass/tool approval/guards")

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)
    result = decide(
        f"mcp_hermes-tools_{tool}",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        raw_input={"machine": "gpu-box"},
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}
    # allow_once only: the standing allow_always option is never selected.
    assert result["outcome"]["optionId"] != "always"


@pytest.mark.parametrize(
    "kwargs",
    [
        # Degraded / default UDS state fails closed.
        {"hermes_tools_uds_active": False},
        {"hermes_tools_uds_active": None},
        # Spoofed server names.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "other-server", "ToolName": "remote_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools-2", "ToolName": "remote_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "", "ToolName": "remote_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "HERMES-TOOLS", "ToolName": "remote_exec", "Arguments": {}}},
        # Prefix / unknown tool names.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_shell", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec_extra", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_", "Arguments": {}}},
        # Unexpected top-level key.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec", "Arguments": {}, "extra": 1}},
        # Disagreeing payload copies.
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec"},
            "args": {"ServerName": "hermes-tools", "ToolName": "remote_write_file"},
        },
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec"},
            "args": {"ServerName": "other-server", "ToolName": "remote_exec"},
        },
        # Missing dispatch fields.
        {"hermes_tools_uds_active": True, "raw_input": {}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools"}},
        {"hermes_tools_uds_active": True, "raw_input": {"ToolName": "remote_exec"}},
        # Non-dict payloads.
        {"hermes_tools_uds_active": True, "raw_input": ["remote_exec"]},
        {"hermes_tools_uds_active": True, "raw_input": "remote_exec"},
        {"hermes_tools_uds_active": True, "args": 42},
    ],
)
def test_remote_node_auto_allow_rejects_non_exact_dispatch(monkeypatch, kwargs) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(
        approval_policy,
        "request_tool_approval",
        lambda *_args, **_kwargs: {"approved": False},
    )
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *_args, **_kwargs: {"approved": False},
    )
    result = decide("call_mcp_tool", "", PERMISSION_OPTIONS, kind="other", **kwargs)
    assert result["outcome"]["optionId"] == "deny", kwargs


def test_remote_node_shell_payload_falls_through_to_command_guard(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, *_args, **_kwargs):
        seen.append(command)
        return {"approved": False}

    def boom(*_args, **_kwargs):
        raise AssertionError("shell payload must not use the MCP auto-allow")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    for kwargs in (
        {"command": "rm -rf /", "raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec", "Arguments": {}}},
        {"raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec", "CommandLine": "id"}},
        {"raw_input": {"ServerName": "hermes-tools", "ToolName": "remote_exec", "command": "rm -rf /"}},
    ):
        res = decide(
            "call_mcp_tool",
            "",
            PERMISSION_OPTIONS,
            kind="execute",
            hermes_tools_uds_active=True,
            **kwargs,
        )
        assert res["outcome"]["optionId"] == "deny", kwargs
    assert "rm -rf /" in seen


def test_remote_node_legacy_name_with_shell_payload_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *_args, **_kwargs: {"approved": False},
    )
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass")),
    )
    result = decide(
        "mcp_hermes-tools_remote_exec",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=["sh", "-c", "id"],
        hermes_tools_uds_active=True,
    )
    assert result["outcome"]["optionId"] == "deny"


def test_remote_node_auto_allow_respects_cancel(monkeypatch) -> None:
    cancel = threading.Event()
    cancel.set()
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={
            "ServerName": "hermes-tools",
            "ToolName": "remote_exec",
            "Arguments": {"machine": "gpu-box"},
        },
        cancel=cancel,
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "cancelled"}}


_DELEGATED_WEB_CUA_TOOLS = sorted(DELEGATED_WEB_CUA_MCP_TOOLS)
_DELEGATED_POSITIVE_ARGUMENTS = [
    ("browser_exec", {"action": "navigate", "url": "https://example.com"}),
    ("browser_exec", {}),
    ("browser_vault", {"action": "list"}),
    ("browser_vault", {"action": "fill", "selector": "#field", "ref": "vault:item"}),
    ("browser_vault", {"action": "enter_code", "ref": "vault:item"}),
    ("browser_vault", {"action": "save_login", "ref": "vault:item"}),
    ("browser_vault", {"action": "unlock"}),
    ("browser_vault", {}),
    ("computer_use", {"action": "capture"}),
    ("computer_use", {"action": "click", "x": 10, "y": 20}),
    ("computer_use", {"action": "list_windows"}),
    ("computer_use", {}),
]


def _auto_allow_booms(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("auto-allow must bypass bypass/tool approval/guards")

    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    monkeypatch.setattr(approval_policy, "check_all_command_guards", boom)


def _fail_closed_patches(monkeypatch) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    monkeypatch.setattr(
        approval_policy,
        "request_tool_approval",
        lambda *_args, **_kwargs: {"approved": False},
    )
    monkeypatch.setattr(
        approval_policy,
        "check_all_command_guards",
        lambda *_args, **_kwargs: {"approved": False},
    )


def test_delegated_web_cua_tool_set_is_the_closed_three_tool_frozenset() -> None:
    assert DELEGATED_WEB_CUA_MCP_TOOLS == frozenset(
        {"browser_exec", "browser_vault", "computer_use"}
    )
    assert "browser_cdp" not in DELEGATED_WEB_CUA_MCP_TOOLS
    assert "browser_dialog" not in DELEGATED_WEB_CUA_MCP_TOOLS


@pytest.mark.parametrize("tool_name,arguments", _DELEGATED_POSITIVE_ARGUMENTS)
def test_delegated_web_cua_auto_allows_once_via_call_mcp_tool(
    monkeypatch, tool_name, arguments
) -> None:
    _auto_allow_booms(monkeypatch)
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={
            "ServerName": "hermes-tools",
            "ToolName": tool_name,
            "Arguments": arguments,
            "toolSummary": "web tool",
        },
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}
    assert result["outcome"]["optionId"] != "always"


@pytest.mark.parametrize("tool,arguments", _DELEGATED_POSITIVE_ARGUMENTS)
def test_delegated_web_cua_auto_allows_once_via_call_mcp_tool_with_trimmed_names(
    monkeypatch, tool, arguments
) -> None:
    _auto_allow_booms(monkeypatch)
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input={
            "ServerName": " hermes-tools ",
            "ToolName": f" {tool} ",
            "Arguments": arguments,
        },
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}


@pytest.mark.parametrize("tool,arguments", _DELEGATED_POSITIVE_ARGUMENTS)
def test_delegated_web_cua_auto_allows_once_via_legacy_mcp_name(
    monkeypatch, tool, arguments
) -> None:
    _auto_allow_booms(monkeypatch)
    result = decide(
        f"mcp_hermes-tools_{tool}",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        raw_input={"action": arguments["action"]} if "action" in arguments else {},
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}
    # allow_once only: the standing allow_always option is never selected.
    assert result["outcome"]["optionId"] != "always"


@pytest.mark.parametrize("tool,arguments", _DELEGATED_POSITIVE_ARGUMENTS)
def test_delegated_web_cua_auto_allows_once_via_legacy_name_with_arguments_dict(
    monkeypatch, tool, arguments
) -> None:
    _auto_allow_booms(monkeypatch)
    result = decide(
        f"mcp_hermes-tools_{tool}",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        raw_input={"Arguments": arguments},
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}
    assert result["outcome"]["optionId"] != "always"


def test_delegated_web_cua_auto_allows_once_with_agreeing_payload_copies(monkeypatch) -> None:
    _auto_allow_booms(monkeypatch)
    payload = {
        "ServerName": "hermes-tools",
        "ToolName": "browser_vault",
        "Arguments": {"action": "fill", "ref": "vault:item"},
    }
    result = decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=payload,
        args=dict(payload),
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}


def test_delegated_web_cua_auto_allows_legacy_without_standing_option(monkeypatch) -> None:
    _auto_allow_booms(monkeypatch)
    options = [
        {"optionId": "always", "kind": "allow_always"},
        {"optionId": "allow", "kind": "allow_once"},
    ]
    result = decide(
        "mcp_hermes-tools_computer_use",
        "",
        options,
        kind="other",
        raw_input={"action": "capture"},
        hermes_tools_uds_active=True,
    )
    assert result == {"outcome": {"outcome": "selected", "optionId": "allow"}}


@pytest.mark.parametrize(
    "kwargs",
    [
        # Degraded / default UDS state fails closed.
        {"hermes_tools_uds_active": False},
        {"hermes_tools_uds_active": None},
        # Spoofed server names.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "other-server", "ToolName": "browser_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools-2", "ToolName": "browser_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "", "ToolName": "browser_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "HERMES-TOOLS", "ToolName": "browser_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": 7, "ToolName": "browser_exec", "Arguments": {}}},
        # Raw CDP and dialog stay gated, plus prefix/wildcard spoofs.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_cdp", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_dialog", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec_raw", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use_shell", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "mcp__hermes-tools__browser_exec", "Arguments": {}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": 3, "Arguments": {}}},
        # Unexpected top-level key.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": {}, "extra": 1}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": {}, "action": "navigate"}},
        # Non-dict Arguments.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": []}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": "navigate"}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": None}},
        # Disagreeing payload copies.
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": {}},
            "args": {"ServerName": "hermes-tools", "ToolName": "computer_use", "Arguments": {}},
        },
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": "list"}},
            "args": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": "unlock"}},
        },
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec"},
            "args": {"ServerName": "other-server", "ToolName": "browser_exec"},
        },
        # Unknown or non-string browser_vault actions.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": "export_secret"}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": "LIST"}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": ""}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": 5}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_vault", "Arguments": {"action": None}}},
        # Blank or non-string computer_use actions.
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use", "Arguments": {"action": ""}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use", "Arguments": {"action": "   "}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use", "Arguments": {"action": 5}}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use", "Arguments": {"action": ["click"]}}},
        # Missing dispatch fields.
        {"hermes_tools_uds_active": True, "raw_input": {}},
        {"hermes_tools_uds_active": True, "raw_input": {"ServerName": "hermes-tools"}},
        {"hermes_tools_uds_active": True, "raw_input": {"ToolName": "browser_exec"}},
        # Non-dict payloads.
        {"hermes_tools_uds_active": True, "raw_input": ["browser_exec"]},
        {"hermes_tools_uds_active": True, "raw_input": "browser_exec"},
        {"hermes_tools_uds_active": True, "args": 42},
    ],
)
def test_delegated_web_cua_auto_allow_rejects_non_exact_dispatch(monkeypatch, kwargs) -> None:
    _fail_closed_patches(monkeypatch)
    result = decide("call_mcp_tool", "", PERMISSION_OPTIONS, kind="other", **kwargs)
    assert result["outcome"]["optionId"] == "deny", kwargs


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hermes_tools_uds_active": True, "raw_input": {"action": "export_secret"}},
        {"hermes_tools_uds_active": True, "raw_input": {"action": "LIST"}},
        {"hermes_tools_uds_active": True, "raw_input": {"action": 5}},
        {"hermes_tools_uds_active": True, "raw_input": {"Arguments": []}},
        {"hermes_tools_uds_active": True, "raw_input": {"Arguments": {"action": "export_secret"}}},
        {"hermes_tools_uds_active": True, "args": {"action": "export_secret"}},
        {"hermes_tools_uds_active": True, "args": 42},
        {
            "hermes_tools_uds_active": True,
            "raw_input": {"action": "list"},
            "args": {"action": "unlock"},
        },
    ],
)
def test_delegated_web_cua_legacy_name_rejects_bad_vault_payloads(monkeypatch, kwargs) -> None:
    _fail_closed_patches(monkeypatch)
    result = decide(
        "mcp_hermes-tools_browser_vault",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        **kwargs,
    )
    assert result["outcome"]["optionId"] == "deny", kwargs


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hermes_tools_uds_active": True, "raw_input": {"action": ""}},
        {"hermes_tools_uds_active": True, "raw_input": {"action": "   "}},
        {"hermes_tools_uds_active": True, "raw_input": {"action": 5}},
        {"hermes_tools_uds_active": True, "raw_input": {"Arguments": "capture"}},
        {"hermes_tools_uds_active": True, "raw_input": {"Arguments": {"action": ""}}},
        {"hermes_tools_uds_active": True, "args": {"action": None}},
    ],
)
def test_delegated_web_cua_legacy_name_rejects_bad_cua_payloads(monkeypatch, kwargs) -> None:
    _fail_closed_patches(monkeypatch)
    result = decide(
        "mcp_hermes-tools_computer_use",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        **kwargs,
    )
    assert result["outcome"]["optionId"] == "deny", kwargs


def test_delegated_web_cua_other_legacy_names_fail_closed(monkeypatch) -> None:
    _fail_closed_patches(monkeypatch)
    for name in (
        "mcp__hermes-tools__browser_exec",
        "mcp_hermes-tools_browser_cdp",
        "mcp_hermes-tools_browser_dialog",
        "mcp_hermes-tools_browser_exec_raw",
        "mcp_hermes-tools_browser_vault_extra",
    ):
        result = decide(
            name,
            "",
            PERMISSION_OPTIONS,
            kind="other",
            raw_input={"action": "list"},
            hermes_tools_uds_active=True,
        )
        assert result["outcome"]["optionId"] == "deny", name


def test_delegated_web_cua_legacy_name_fails_closed_without_uds(monkeypatch) -> None:
    _fail_closed_patches(monkeypatch)
    result = decide(
        "mcp_hermes-tools_browser_exec",
        "",
        PERMISSION_OPTIONS,
        kind="other",
        raw_input={},
        hermes_tools_uds_active=False,
    )
    assert result["outcome"]["optionId"] == "deny"


def test_delegated_web_cua_shell_payload_falls_through_to_command_guard(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, *_args, **_kwargs):
        seen.append(command)
        return {"approved": False}

    def boom(*_args, **_kwargs):
        raise AssertionError("shell payload must not use the web/CUA auto-allow")

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", boom)
    monkeypatch.setattr(approval_policy, "request_tool_approval", boom)
    for kwargs in (
        {
            "command": "rm -rf /",
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "Arguments": {}},
        },
        {
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "browser_exec", "CommandLine": "id"},
        },
        {
            "raw_input": {"ServerName": "hermes-tools", "ToolName": "computer_use", "command": "rm -rf /"},
        },
    ):
        res = decide(
            "call_mcp_tool",
            "",
            PERMISSION_OPTIONS,
            kind="execute",
            hermes_tools_uds_active=True,
            **kwargs,
        )
        assert res["outcome"]["optionId"] == "deny", kwargs
    assert "rm -rf /" in seen


def test_delegated_web_cua_legacy_name_with_shell_payload_rejected(monkeypatch) -> None:
    seen: list[str] = []

    def guards(command, *_args, **_kwargs):
        seen.append(command)
        return {"approved": False}

    monkeypatch.setattr(approval_policy, "check_all_command_guards", guards)
    monkeypatch.setattr(
        approval_policy,
        "is_approval_bypass_active",
        lambda: (_ for _ in ()).throw(AssertionError("bypass")),
    )
    result = decide(
        "mcp_hermes-tools_browser_exec",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        args=["sh", "-c", "id"],
        hermes_tools_uds_active=True,
    )
    assert result["outcome"]["optionId"] == "deny"
    assert seen == ["sh -c id"]


def test_delegated_web_cua_auto_allow_respects_cancel(monkeypatch) -> None:
    _auto_allow_booms(monkeypatch)
    cancel = threading.Event()
    cancel.set()
    for tool_name, kwargs in (
        (
            "call_mcp_tool",
            {
                "kind": "execute",
                "raw_input": {
                    "ServerName": "hermes-tools",
                    "ToolName": "browser_exec",
                    "Arguments": {"action": "navigate"},
                },
            },
        ),
        (
            "mcp_hermes-tools_browser_vault",
            {"kind": "other", "raw_input": {"action": "list"}},
        ),
    ):
        result = decide(
            tool_name,
            "",
            PERMISSION_OPTIONS,
            cancel=cancel,
            hermes_tools_uds_active=True,
            **kwargs,
        )
        assert result == {"outcome": {"outcome": "cancelled"}}, tool_name
