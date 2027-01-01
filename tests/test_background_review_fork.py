"""Regressions for same-model native background review forks and same-ID fork rejection."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
import importlib.util
from dataclasses import field, make_dataclass
from pathlib import Path
from typing import Any

import pytest

import approval_policy
import mcp_attach
import runtime
import session_proc
import turn_accounting
from errors import CallerKindRefusedError
from session_config import ForwardedMcpConfig
from fakes_proc import Agent, McpProbe, MemoryStore, PERMISSION_OPTIONS, boot


_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_TESTS_DIR = str(Path(__file__).resolve().parent)


def _make_review_agent(
    parent: Agent,
    *,
    tools: Any = frozenset({"skill_view", "skills_list", "skill_manage", "memory"}),
    persist_disabled: bool = True,
    origin: str | None = "background_review",
    context: str | None = "background_review",
    turn_origin: str | None = "background_review",
    model: str | None = None,
    session_id: str | None = None,
    include_parent: bool = True,
    include_tools: bool = True,
) -> Agent:
    review = Agent(
        session_id=parent.session_id if session_id is None else session_id,
        platform=parent.platform,
        model=parent.model if model is None else model,
        store=MemoryStore(),
    )
    review._persist_disabled = persist_disabled
    review._session_db = None
    review.session_db = None
    review.persistence = None
    review.skip_background_review = True
    if origin is not None:
        review._memory_write_origin = origin
    if context is not None:
        review._memory_write_context = context
    if turn_origin is not None:
        review._turn_origin = turn_origin
    if include_parent:
        review._delegated_review_parent = parent
    if include_tools:
        review._delegated_review_tools = tools
    return review


def _methods(report: dict[str, Any]) -> list[str]:
    return [str(item.get("method") or "") for item in report.get("methods") or []]


def _method_params(report: dict[str, Any], method: str) -> list[dict[str, Any]]:
    return [
        item.get("params") if isinstance(item.get("params"), dict) else {}
        for item in report.get("methods") or []
        if item.get("method") == method
    ]


def _load_reports_dir(report_dir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    if not report_dir.exists():
        return reports
    for path in sorted(report_dir.glob("report-*.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return reports


def _make_per_pid_agy_bin(
    directory: Path,
    config_path: Path,
    report_dir: Path,
    spawn_log: Path,
) -> Path:
    """Fake ``agy`` that writes one report file per spawned PID."""
    directory.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    script = directory / "agy"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        f"os.environ['AGY_FAKE_CONFIG'] = {str(config_path)!r}\n"
        f"os.environ['AGY_FAKE_REPORT'] = os.path.join({str(report_dir)!r}, f'report-{{os.getpid()}}.json')\n"
        f"os.environ['AGY_FAKE_SPAWN_LOG'] = {str(spawn_log)!r}\n"
        f"sys.path.insert(0, {_TESTS_DIR!r})\n"
        "import fakes_proc\n"
        "fakes_proc.serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _boot_per_pid(
    monkeypatch: Any,
    tmp_path: Path,
    *,
    name: str,
    session_id: str,
    model: str | None = "gemini-4-neon-high",
    acquire: bool = True,
):
    world = boot(
        monkeypatch,
        tmp_path,
        name=name,
        session_id=session_id,
        model=model,
        acquire=acquire,
    )
    report_dir = world.root / "reports"
    binary = _make_per_pid_agy_bin(world.root / "bin-pid", world.config_path, report_dir, world.spawn_log)
    world.binary = binary
    world.slot["bin"] = str(binary)
    return world, report_dir


def _call_mcp_raw(tool_name: str, *, server: str = "hermes-tools", arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"ServerName": server, "ToolName": tool_name}
    if arguments is not None:
        payload["Arguments"] = arguments
    return payload


def _option_for_result(entry: dict[str, Any]) -> str | None:
    result = entry.get("result")
    outcome = result.get("outcome") if isinstance(result, dict) else None
    return outcome.get("optionId") if isinstance(outcome, dict) else None


def _drop_module(name: str) -> None:
    for key in list(sys.modules):
        if key == name or key.startswith(name + "."):
            sys.modules.pop(key, None)


def test_register_opts_in_to_supports_forked_background_review(monkeypatch) -> None:
    from agent.delegated_runtime import DelegatedRuntimeSpec
    from providers import unregister_provider

    base_fields = {item.name for item in DelegatedRuntimeSpec.__dataclass_fields__.values()}
    extended = make_dataclass(
        "ExtendedReviewSpec",
        [
            (name, Any, field(default=None))
            for name in dict.fromkeys((*base_fields, "supports_forked_background_review"))
        ],
        frozen=True,
    )
    module_name = "revspec_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        module_name,
        os.path.join(_REPO_ROOT, "__init__.py"),
        submodule_search_locations=[_REPO_ROOT],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [_REPO_ROOT]
    sys.modules[module_name] = module
    unloads: list[Any] = []
    captured: list[Any] = []
    try:
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "DelegatedRuntimeSpec", extended)

        class Ctx:
            def has_capability(self, name: str) -> bool:
                return name == "delegated_runtime"

            def session_surface(self) -> str:
                return "cli"

            def register_delegated_runtime(self, spec_obj: Any) -> None:
                captured.append(spec_obj)

            def on_unload(self, fn: Any) -> None:
                unloads.append(fn)

        module.register(Ctx())
        assert len(captured) == 1
        assert captured[0].background_review_fallback_mode is None
        assert captured[0].supports_forked_background_review is True
    finally:
        for fn in unloads:
            fn()
        unregister_provider("hermes-agy")
        _drop_module(module_name)


def test_review_marker_validation_and_admit_fail_closed(monkeypatch) -> None:
    parent = Agent(session_id="sess-parent", model="gemini-4-neon-high")
    ordinary = Agent(session_id="sess-ordinary")
    side = Agent(session_id="sess-parent")
    side._persist_disabled = True
    side._memory_write_origin = "side_question"
    side._memory_write_context = "side_question"
    side._turn_origin = "side_question"

    assert approval_policy.is_background_review_attempt(ordinary) is False
    assert approval_policy.is_background_review_attempt(side) is False
    assert approval_policy.is_native_background_review(side) is False

    valid = _make_review_agent(parent, tools=frozenset({"skill_view", "memory"}))
    assert approval_policy.is_background_review_attempt(valid) is True
    assert approval_policy.is_native_background_review(valid) is True
    assert approval_policy.delegated_review_tools(valid) == frozenset({"skill_view", "memory"})

    invalid_cases = [
        _make_review_agent(parent, include_parent=False),
        _make_review_agent(parent, include_tools=False),
        _make_review_agent(parent, tools={"skill_view"}),
        _make_review_agent(parent, tools=frozenset({"skill_view", ""})),
        _make_review_agent(parent, persist_disabled=False),
        _make_review_agent(parent, origin="side_question"),
        _make_review_agent(parent, origin=None),
        _make_review_agent(parent, context="side_question"),
        _make_review_agent(parent, turn_origin="side_question"),
        _make_review_agent(parent, session_id="other-session"),
    ]
    self_parent = _make_review_agent(parent)
    self_parent._delegated_review_parent = self_parent
    invalid_cases.append(self_parent)

    monkeypatch.setattr(approval_policy, "resolve_allowed_surfaces", lambda: None)
    approval_policy.admit(valid)
    for bad in invalid_cases:
        assert approval_policy.is_background_review_attempt(bad) is True
        assert approval_policy.is_native_background_review(bad) is False
        assert approval_policy.delegated_review_tools(bad) is None
        with pytest.raises(CallerKindRefusedError):
            approval_policy.admit(bad)

    # Normal surface gate remains enforced for valid review forks.
    monkeypatch.setattr(approval_policy, "resolve_allowed_surfaces", lambda: frozenset({"cli"}))
    monkeypatch.setattr(approval_policy, "get_surface_fn", lambda: (lambda: "messaging"))
    with pytest.raises(CallerKindRefusedError):
        approval_policy.admit(valid)


def test_review_decide_fails_closed_even_when_approvals_bypassed(monkeypatch) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    callback_calls: list[Any] = []

    def boom_cb(*args: Any, **kwargs: Any) -> dict[str, Any]:
        callback_calls.append((args, kwargs))
        return {"approved": True}

    grant = frozenset({"skill_view", "skills_list"})

    # Positive control: exact hermes-tools MCP call in the grant -> allow_once.
    allowed = approval_policy.decide(
        "call_mcp_tool",
        "",
        PERMISSION_OPTIONS,
        kind="execute",
        raw_input=_call_mcp_raw("skill_view", arguments={"name": "demo"}),
        approval_callback=boom_cb,
        hermes_tools_uds_active=True,
        review_tools=grant,
    )
    assert allowed == {"outcome": {"outcome": "selected", "optionId": "allow"}}

    denied_cases = [
        # Degraded attachment (no live UDS bridge).
        dict(
            tool_name="call_mcp_tool",
            kind="execute",
            raw_input=_call_mcp_raw("skill_view"),
            hermes_tools_uds_active=False,
        ),
        # Native mutating/shell tools denied even with approvals off.
        dict(tool_name="write_file", kind="edit", raw_input={"path": "a.txt"}, hermes_tools_uds_active=True),
        dict(tool_name="edit_file", kind="edit", raw_input={"path": "a.txt"}, hermes_tools_uds_active=True),
        dict(tool_name="run_command", kind="execute", raw_input={"CommandLine": "echo hi"}, hermes_tools_uds_active=True),
        # Unauthorized hermes-tools tools denied.
        dict(tool_name="call_mcp_tool", kind="execute", raw_input=_call_mcp_raw("memory"), hermes_tools_uds_active=True),
        dict(tool_name="call_mcp_tool", kind="execute", raw_input=_call_mcp_raw("intercom"), hermes_tools_uds_active=True),
        dict(tool_name="call_mcp_tool", kind="execute", raw_input=_call_mcp_raw("browser_exec"), hermes_tools_uds_active=True),
        dict(tool_name="call_mcp_tool", kind="execute", raw_input=_call_mcp_raw("remote_exec"), hermes_tools_uds_active=True),
        # Spoofed external MCP server denied.
        dict(
            tool_name="call_mcp_tool",
            kind="execute",
            raw_input=_call_mcp_raw("skill_view", server="other-server"),
            hermes_tools_uds_active=True,
        ),
        # Legacy mcp_hermes-tools_ prefix denied in review mode.
        dict(tool_name="mcp_hermes-tools_skill_view", kind="other", raw_input={}, hermes_tools_uds_active=True),
        # Extra top-level key or shell payload denied.
        dict(
            tool_name="call_mcp_tool",
            kind="execute",
            raw_input={**_call_mcp_raw("skill_view"), "extra": 1},
            hermes_tools_uds_active=True,
        ),
        dict(
            tool_name="call_mcp_tool",
            kind="execute",
            raw_input={**_call_mcp_raw("skill_view"), "CommandLine": "id"},
            hermes_tools_uds_active=True,
        ),
        # Disagreeing raw_input and args denied.
        dict(
            tool_name="call_mcp_tool",
            kind="execute",
            raw_input=_call_mcp_raw("skill_view", arguments={"name": "a"}),
            args=_call_mcp_raw("skill_view", arguments={"name": "b"}),
            hermes_tools_uds_active=True,
        ),
        # Bare tool name denied.
        dict(tool_name="skill_view", kind="other", raw_input={"name": "demo"}, hermes_tools_uds_active=True),
    ]
    for case in denied_cases:
        res = approval_policy.decide(
            reason="",
            options=PERMISSION_OPTIONS,
            approval_callback=boom_cb,
            review_tools=grant,
            **case,
        )
        assert res == {"outcome": {"outcome": "selected", "optionId": "deny"}}, case

    assert callback_calls == []


def test_mcp_attach_background_review_appends_flag_and_drops_forwarded(monkeypatch) -> None:
    probe = McpProbe(acquire=True, bridge="/tmp/fake-bridge.sock")
    monkeypatch.setattr(mcp_attach, "acquire_listener", probe.acquire_listener)
    monkeypatch.setattr(mcp_attach, "release_listener", probe.release_listener)
    monkeypatch.setattr(mcp_attach, "register_child", probe.register_child)
    monkeypatch.setattr(mcp_attach, "bridge_path", probe.bridge_path)
    monkeypatch.setattr(mcp_attach, "unregister_child", probe.unregister_child)
    forwarded = ForwardedMcpConfig(
        entries=({"name": "ext-mcp", "command": "ext", "args": []},),
        fingerprint="fp-ext",
        secrets=("ext-secret-value",),
    )
    agent = Agent(session_id="sess-att")
    att = mcp_attach.attachment(
        agent,
        forwarded_mcp=forwarded,
        include_forwarded_mcp=True,
        background_review=True,
    )
    assert att["degraded"] is False
    assert att["listener_acquired"] is True
    assert len(att["entries"]) == 1
    entry = att["entries"][0]
    assert entry["name"] == "hermes-tools"
    assert entry["args"] == ["-m", "agent.transports.hermes_tools_mcp_server", "--background-review"]
    assert att["mcp_fingerprint"] == ""
    assert att["forwarded_secrets"] == ()
    mcp_attach.release_acquired(att)
    mcp_attach.release_child_registration(agent, unregister_fn=probe.unregister_child)


def test_native_review_fork_isolates_child_enforces_perms_and_preserves_parent(
    monkeypatch, tmp_path: Path
) -> None:
    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-ok",
        session_id="sess-rev-ok",
        model="gemini-4-neon-high",
    )
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    world.write({
        "session_id": "acp-parent-1",
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {
                "sessionCapabilities": {"fork": {}},
                "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
            },
        },
        "fork_session_id": "acp-review-fork-1",
        "prompts": [
            {"updates_before": ["parent-reply"], "stopReason": "end_turn"},
        ],
    })
    parent_res = runtime.run_turn(world.agent, user_message="hello parent", messages=[{"role": "user", "content": "hello parent"}])
    assert parent_res["completed"] is True
    parent_key = session_proc._map_key(world.agent)
    parent_proc = session_proc._PROCS[parent_key]
    parent_pid = parent_proc.popen.pid
    stored_before = dict(world.agent.session_db.values)

    world.write({
        "session_id": "acp-parent-1",
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {
                "sessionCapabilities": {"fork": {}},
                "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
            },
        },
        "fork_session_id": "acp-review-fork-1",
        "prompts": [
            {
                "permissions": [
                    {
                        "id": 101,
                        "toolCall": {
                            "name": "call_mcp_tool",
                            "kind": "execute",
                            "rawInput": _call_mcp_raw("skill_view", arguments={"name": "demo"}),
                        },
                    },
                    {
                        "id": 102,
                        "toolCall": {
                            "name": "write_file",
                            "kind": "edit",
                            "rawInput": {"path": "nope.txt"},
                        },
                    },
                    {
                        "id": 103,
                        "toolCall": {
                            "name": "call_mcp_tool",
                            "kind": "execute",
                            "rawInput": _call_mcp_raw("memory", arguments={"action": "add"}),
                        },
                    },
                ],
                "updates_after": ["review-done"],
                "stopReason": "end_turn",
            },
        ],
    })

    review_agent = _make_review_agent(world.agent, tools=frozenset({"skill_view", "skills_list"}))
    review_key = session_proc._map_key(review_agent)
    assert review_key != parent_key
    assert session_proc._is_ephemeral_key(review_key) is True

    review_res = runtime.run_turn(
        review_agent,
        user_message="review only this prompt",
        messages=[
            {"role": "user", "content": "OLD_PARENT_TURN_SHOULD_NOT_BE_SEEDED"},
            {"role": "assistant", "content": "parent-reply"},
        ],
    )
    assert review_res["completed"] is True
    assert review_res["final_response"] == "review-done"

    # Parent live process and stored binding remain completely intact.
    assert session_proc._PROCS[parent_key] is parent_proc
    assert parent_proc.popen.pid == parent_pid
    assert parent_proc.popen.poll() is None
    assert dict(world.agent.session_db.values) == stored_before
    # Isolated review child was reaped.
    assert review_key not in session_proc._PROCS

    reports = _load_reports_dir(report_dir)
    assert len(reports) == 2
    child_report = next(rep for rep in reports if rep["pid"] != parent_pid)
    assert "--include-default-customizations=false" in child_report["argv"]
    methods = _methods(child_report)
    assert "session/fork" in methods
    assert "session/new" not in methods
    assert "session/resume" not in methods
    assert "session/set_model" not in methods
    fork_params = _method_params(child_report, "session/fork")[0]
    assert fork_params["sessionId"] == "acp-parent-1"
    assert len(fork_params["mcpServers"]) == 1
    mcp_entry = fork_params["mcpServers"][0]
    assert mcp_entry["name"] == "hermes-tools"
    assert "--background-review" in mcp_entry["args"]

    # Prompt contains only the review prompt (no replayed parent history).
    prompt_params = _method_params(child_report, "session/prompt")[0]
    prompt_text = json.dumps(prompt_params.get("prompt"))
    assert "review only this prompt" in prompt_text
    assert "OLD_PARENT_TURN_SHOULD_NOT_BE_SEEDED" not in prompt_text

    # Only the forked ACP session was closed by the isolated child.
    closes = _method_params(child_report, "session/close")
    assert [c.get("sessionId") for c in closes] == ["acp-review-fork-1"]

    # Permission decisions enforced strictly despite approvals bypass.
    perms = {item["id"]: _option_for_result(item) for item in child_report["permission_results"]}
    assert perms == {101: "allow", 102: "deny", 103: "deny"}

    # Clean up parent.
    session_proc.close_session(world.agent)
    assert parent_proc.popen.poll() is not None


def test_native_review_same_id_fork_fails_closed_without_closing_parent(
    monkeypatch, tmp_path: Path
) -> None:
    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-same-id",
        session_id="sess-rev-same",
    )
    world.write({
        "session_id": "acp-parent-same",
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        # Broken ACP server echoes parent's own ID!
        "fork_session_id": "acp-parent-same",
    })
    parent_res = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert parent_res["completed"] is True
    parent_proc = session_proc._PROCS[session_proc._map_key(world.agent)]
    parent_pid = parent_proc.popen.pid

    review_agent = _make_review_agent(world.agent)
    review_res = runtime.run_turn(review_agent, user_message="review", messages=[])
    assert review_res["completed"] is False
    assert review_res["error"]

    # Parent still live and untouched; child MUST NOT have closed acp-parent-same!
    assert parent_proc.popen.poll() is None
    reports = _load_reports_dir(report_dir)
    child_report = next(rep for rep in reports if rep["pid"] != parent_pid)
    assert "session/fork" in _methods(child_report)
    assert _method_params(child_report, "session/close") == []
    assert "session/prompt" not in _methods(child_report)

    session_proc.close_session(world.agent)


def test_durable_fork_session_same_id_returns_none_without_closing_parent(
    monkeypatch, tmp_path: Path
) -> None:
    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="dur-same-id",
        session_id="sess-dur-same",
    )
    world.write({
        "session_id": "acp-dur-parent",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-dur-parent",
    })
    ensured = session_proc.ensure(world.agent)
    parent_pid = ensured.proc.popen.pid

    forked = session_proc.fork_session(
        parent_session_id="sess-dur-same",
        child_session_id="sess-dur-child",
        agent=world.agent,
        cwd=str(world.work),
    )
    assert forked is None
    assert ensured.proc.popen.poll() is None
    reports = _load_reports_dir(report_dir)
    child_report = next(rep for rep in reports if rep["pid"] != parent_pid)
    assert "session/fork" in _methods(child_report)
    assert _method_params(child_report, "session/close") == []

    # Cold-binding path too.
    store = MemoryStore()
    store.values[("sess-dur-cold", "hermes_agy_acp")] = {
        "session_id": "acp-dur-parent",
        "cwd": str(world.work),
    }
    cold_fork = session_proc.fork_session(
        parent_session_id="sess-dur-cold",
        child_session_id="sess-dur-cold-child",
        persistence=store,
        cwd=str(world.work),
    )
    assert cold_fork is None
    for rep in _load_reports_dir(report_dir):
        if rep["pid"] != parent_pid:
            assert _method_params(rep, "session/close") == []

    session_proc.close_session(world.agent)


def test_native_review_requires_listener_fork_support_and_parent_binding(
    monkeypatch, tmp_path: Path
) -> None:
    # Missing listener -> refuses without spawning child.
    world_no_uds, _ = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-no-uds", session_id="sess-no-uds", acquire=False
    )
    review_no_uds = _make_review_agent(world_no_uds.agent)
    res_no_uds = runtime.run_turn(review_no_uds, user_message="review", messages=[])
    assert res_no_uds["completed"] is False
    assert world_no_uds.spawns() == 0

    # Missing parent binding -> fails closed without session/new.
    world_no_bind, report_no_bind = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-no-bind", session_id="sess-no-bind"
    )
    world_no_bind.write({
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
    })
    res_no_bind = runtime.run_turn(_make_review_agent(world_no_bind.agent), user_message="review", messages=[])
    assert res_no_bind["completed"] is False
    for rep in _load_reports_dir(report_no_bind):
        assert "session/new" not in _methods(rep)
        assert "session/prompt" not in _methods(rep)

    # Server without fork capability -> fails closed without session/new.
    world_no_fork, report_no_fork = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-no-fork", session_id="sess-no-fork"
    )
    world_no_fork.write({
        "session_id": "acp-p-nofork",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {}},
        },
    })
    assert runtime.run_turn(world_no_fork.agent, user_message="hi", messages=[])["completed"] is True
    parent_pid = session_proc._PROCS[session_proc._map_key(world_no_fork.agent)].popen.pid
    res_no_fork = runtime.run_turn(_make_review_agent(world_no_fork.agent), user_message="review", messages=[])
    assert res_no_fork["completed"] is False
    child_rep = next(rep for rep in _load_reports_dir(report_no_fork) if rep["pid"] != parent_pid)
    assert "session/fork" not in _methods(child_rep)
    assert "session/new" not in _methods(child_rep)
    session_proc.close_session(world_no_fork.agent)


def test_activate_fallback_and_recursive_post_turn_hooks_disabled() -> None:
    parent = Agent(session_id="sess-fb")
    review = _make_review_agent(parent)
    partial_review = _make_review_agent(parent, include_tools=False)
    assert runtime.activate_fallback(review, {"error": "rate_limit"}) is False
    assert runtime.activate_fallback(partial_review, {"error": "rate_limit"}) is False

    spawned: list[Any] = []
    review.skip_background_review = False
    review._spawn_background_review = lambda **kwargs: spawned.append(kwargs)
    outcome = turn_accounting.run_post_turn_hooks(
        review,
        messages=[{"role": "assistant", "content": "done"}],
        original_user_message="review",
        final_response="done",
        should_review_memory=True,
    )
    assert outcome.background_review_spawned is False
    assert spawned == []


def test_review_fork_cancel_and_inconsistent_marker_leave_parent_intact(
    monkeypatch, tmp_path: Path
) -> None:
    import threading

    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-cancel",
        session_id="sess-rev-cancel",
    )
    world.write({
        "session_id": "acp-parent-cancel",
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-cancel",
        "prompts": [{"updates_before": ["parent-ok"], "stopReason": "end_turn"}],
    })
    assert runtime.run_turn(world.agent, user_message="hi", messages=[])["completed"] is True
    parent_proc = session_proc._PROCS[session_proc._map_key(world.agent)]
    parent_pid = parent_proc.popen.pid

    # Inconsistent review marker refuses before spawning anything.
    bad = _make_review_agent(world.agent, include_tools=False)
    bad_res = runtime.run_turn(bad, user_message="review", messages=[])
    assert bad_res["completed"] is False
    assert bad_res["error"] == "caller_kind_refused:background_review_invalid"
    assert world.spawns() == 1
    assert parent_proc.popen.poll() is None

    # Now run a blocked review fork and cancel ONLY the review fork.
    world.write({
        "session_id": "acp-parent-cancel",
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-cancel",
        "prompts": [
            {
                "updates_before": ["working"],
                "permission": {
                    "id": 701,
                    "toolCall": {
                        "name": "write_file",
                        "kind": "edit",
                        "rawInput": {"path": "blocked.txt"},
                    },
                },
            }
        ],
    })
    review = _make_review_agent(world.agent)
    review_key = session_proc._map_key(review)
    # Wait on a real held permission so cancel exercises active session/cancel.
    real_decide = session_proc.decide
    perm_entered = threading.Event()
    release_perm = threading.Event()

    def hold_decide(*args: Any, **kwargs: Any) -> dict[str, Any]:
        perm_entered.set()
        release_perm.wait(timeout=5.0)
        return real_decide(*args, **kwargs)

    monkeypatch.setattr(session_proc, "decide", hold_decide)
    holder: dict[str, Any] = {}

    def _run() -> None:
        holder["res"] = runtime.run_turn(review, user_message="review", messages=[])

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert perm_entered.wait(timeout=5.0)
    session_proc.cancel(review)
    release_perm.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert review_key not in session_proc._PROCS
    assert parent_proc.popen.poll() is None
    parent_report = next(rep for rep in _load_reports_dir(report_dir) if rep["pid"] == parent_pid)
    assert not any(n.get("method") == "session/cancel" for n in parent_report.get("notifications") or [])
    final_child = next(rep for rep in _load_reports_dir(report_dir) if rep["pid"] != parent_pid)
    cancel_notes = [n for n in final_child.get("notifications") or [] if n.get("method") == "session/cancel"]
    assert [n["params"]["sessionId"] for n in cancel_notes] == ["acp-fork-cancel"]
    session_proc.close_session(world.agent)


def test_review_fork_cold_parent_binding_and_cross_home_isolation(
    monkeypatch, tmp_path: Path
) -> None:
    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-cold",
        session_id="sess-rev-cold",
    )
    world.agent.session_db.values[("sess-rev-cold", "hermes_agy_acp")] = {
        "session_id": "acp-cold-parent",
        "cwd": str(world.work),
    }
    world.write({
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-cold-review-fork",
        "prompts": [{"updates_before": ["cold-review-ok"], "stopReason": "end_turn"}],
    })
    review = _make_review_agent(world.agent)
    # Cross-home parent proc in _PROCS must never match.
    assert session_proc._live_binding_for_parent(
        "sess-rev-cold", parent=world.agent, home="/nonexistent/other-home"
    ) is None
    res = runtime.run_turn(review, user_message="review cold", messages=[])
    assert res["completed"] is True
    assert res["final_response"] == "cold-review-ok"
    reports = _load_reports_dir(report_dir)
    assert len(reports) == 1
    fork_params = _method_params(reports[0], "session/fork")[0]
    assert fork_params["sessionId"] == "acp-cold-parent"
    assert _method_params(reports[0], "session/close")[0]["sessionId"] == "acp-cold-review-fork"


def test_review_fork_refuses_unsafe_mode_and_closes_distinct_fork(
    monkeypatch, tmp_path: Path
) -> None:
    world, report_dir = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-unsafe-mode",
        session_id="sess-rev-unsafe",
    )
    world.agent.session_db.values[("sess-rev-unsafe", "hermes_agy_acp")] = {
        "session_id": "acp-parent-mode",
        "cwd": str(world.work),
    }
    # Server returns accept-edits on session/fork and rejects mode reset.
    world.write({
        "current_model_id": "gemini-4-neon-high",
        "modes": {"currentModeId": "accept-edits"},
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-unsafe",
        "errors": {"session/set_config_option": {"code": -32602, "message": "refused"}},
        "prompts": [{"updates_before": ["ran-in-accept-edits!"], "stopReason": "end_turn"}],
    })
    review = _make_review_agent(world.agent)
    res = runtime.run_turn(review, user_message="review", messages=[])
    assert res["completed"] is False
    reports = _load_reports_dir(report_dir)
    assert len(reports) == 1
    assert "session/prompt" not in _methods(reports[0])
    # Polish #5: distinct forked ID receives best-effort session/close on post-fork startup failure.
    assert [c.get("sessionId") for c in _method_params(reports[0], "session/close")] == ["acp-fork-unsafe"]

    # Positive control: already in safe default mode sends no redundant mode config call.
    world_safe, report_safe = _boot_per_pid(
        monkeypatch,
        tmp_path,
        name="rev-safe-mode",
        session_id="sess-rev-safe",
    )
    world_safe.agent.session_db.values[("sess-rev-safe", "hermes_agy_acp")] = {
        "session_id": "acp-parent-safe",
        "cwd": str(world_safe.work),
    }
    world_safe.write({
        "current_model_id": "gemini-4-neon-high",
        "modes": {"currentModeId": "default"},
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-safe",
        "prompts": [{"updates_before": ["safe-ok"], "stopReason": "end_turn"}],
    })
    safe_res = runtime.run_turn(_make_review_agent(world_safe.agent), user_message="review", messages=[])
    assert safe_res["completed"] is True
    safe_rep = _load_reports_dir(report_safe)[0]
    mode_sets = [
        p for p in _method_params(safe_rep, "session/set_config_option") if p.get("configId") == "mode"
    ]
    assert mode_sets == []


def test_review_fork_rejects_model_provider_and_effort_substitution(
    monkeypatch, tmp_path: Path
) -> None:
    parent = Agent(session_id="sess-b3", model="gemini-4-neon-high")
    parent.provider = "hermes-agy"

    # Model mismatch rejected at marker/admit boundary.
    wrong_model = _make_review_agent(parent, model="gemini-4-helium")
    assert approval_policy.is_native_background_review(wrong_model) is False
    with pytest.raises(CallerKindRefusedError):
        approval_policy.admit(wrong_model)

    # Provider mismatch rejected at marker/admit boundary.
    wrong_provider = _make_review_agent(parent)
    wrong_provider.provider = "openai-codex"
    assert approval_policy.is_native_background_review(wrong_provider) is False
    with pytest.raises(CallerKindRefusedError):
        approval_policy.admit(wrong_provider)

    # Explicit ensure(model=...) override rejected before spawning.
    world, report_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-b3", session_id="sess-b3", model="gemini-4-neon"
    )
    world.agent.session_db.values[("sess-b3", "hermes_agy_acp")] = {
        "session_id": "acp-parent-b3",
        "cwd": str(world.work),
    }
    valid = _make_review_agent(world.agent, model="gemini-4-neon")
    with pytest.raises(CallerKindRefusedError):
        session_proc.ensure(valid, model="gemini-4-helium")
    assert world.spawns() == 0

    # Refused thought_level reset aborts before session/prompt and closes distinct fork.
    world.agent.reasoning_config = {"effort": "low"}
    valid.reasoning_config = {"effort": "low"}
    world.write({
        "current_model_id": "gemini-4-neon",
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-neon"},
            {"id": "thought_level", "currentValue": "high"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-effort-bad",
        "errors": {"session/set_config_option": {"code": -32602, "message": "refused"}},
        "prompts": [{"updates_before": ["ran-at-wrong-effort!"], "stopReason": "end_turn"}],
    })
    res = runtime.run_turn(valid, user_message="review", messages=[])
    assert res["completed"] is False
    rep = _load_reports_dir(report_dir)[0]
    assert "session/prompt" not in _methods(rep)
    assert [c.get("sessionId") for c in _method_params(rep, "session/close")] == ["acp-fork-effort-bad"]

    # Positive control: supported canonical model ID matching effort succeeds with no redundant RPC.
    world_ok, report_ok = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-b3-ok", session_id="sess-b3-ok", model="gemini-4-neon-low"
    )
    world_ok.agent.session_db.values[("sess-b3-ok", "hermes_agy_acp")] = {
        "session_id": "acp-parent-b3-ok",
        "cwd": str(world_ok.work),
    }
    world_ok.agent.reasoning_config = {"effort": "low"}
    ok_review = _make_review_agent(world_ok.agent, model="gemini-4-neon-low")
    ok_review.reasoning_config = {"effort": "low"}
    world_ok.write({
        "current_model_id": "gemini-4-neon-low",
        "session_models": {
            "currentModelId": "gemini-4-neon-low",
            "availableModels": [
                {"modelId": "gemini-4-neon-low", "name": "Low"},
                {"modelId": "gemini-4-neon-high", "name": "High"},
            ],
        },
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-neon"},
            {"id": "thought_level", "currentValue": "low"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-b3-ok",
        "prompts": [{"updates_before": ["canonical-ok"], "stopReason": "end_turn"}],
    })
    ok_res = runtime.run_turn(ok_review, user_message="review", messages=[])
    assert ok_res["completed"] is True
    ok_rep = _load_reports_dir(report_ok)[0]
    assert "session/set_model" not in _methods(ok_rep)
    assert "session/set_config_option" not in _methods(ok_rep)


def test_review_fork_binds_cwd_and_extra_dirs_to_parent_binding(
    monkeypatch, tmp_path: Path
) -> None:
    work_a = tmp_path / "work-a"
    work_b = tmp_path / "work-b"
    work_a.mkdir(parents=True, exist_ok=True)
    work_b.mkdir(parents=True, exist_ok=True)
    world, report_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="rev-b4", session_id="sess-b4", model="gemini-4-neon-high"
    )
    # Ambient fallback points to work_b, while parent and binding are in work_a.
    monkeypatch.setattr(session_proc, "resolve_agent_cwd", lambda: work_b)
    world.agent.session_cwd = str(work_a)
    world.agent.session_db.values[("sess-b4", "hermes_agy_acp")] = {
        "session_id": "acp-parent-b4",
        "cwd": str(work_a),
    }
    world.write({
        "current_model_id": "gemini-4-neon-high",
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-fork-b4",
        "prompts": [{"updates_before": ["cwd-ok"], "stopReason": "end_turn"}],
    })

    seen_cwd: list[str] = []
    real_extra_dirs = session_proc._merged_extra_dirs

    def spy_extra_dirs(cwd: str) -> list[str]:
        seen_cwd.append(cwd)
        return real_extra_dirs(cwd)

    monkeypatch.setattr(session_proc, "_merged_extra_dirs", spy_extra_dirs)

    review = _make_review_agent(world.agent)
    # Simulate build_cache_parity_fork omitting cwd, AND also stale child cwd.
    review.session_cwd = None
    res = runtime.run_turn(review, user_message="review", messages=[])
    assert res["completed"] is True
    rep = _load_reports_dir(report_dir)[0]
    assert _method_params(rep, "session/fork")[0]["cwd"] == os.path.realpath(str(work_a))
    assert seen_cwd == [os.path.realpath(str(work_a))]

    # Even if a child carries a stale/wrong existing cwd, parent binding wins.
    seen_cwd.clear()
    review_stale = _make_review_agent(world.agent)
    review_stale.session_cwd = str(work_b)
    res2 = runtime.run_turn(review_stale, user_message="review", messages=[])
    assert res2["completed"] is True
    rep2 = max(_load_reports_dir(report_dir), key=lambda r: r["pid"])
    assert _method_params(rep2, "session/fork")[0]["cwd"] == os.path.realpath(str(work_a))
    assert seen_cwd == [os.path.realpath(str(work_a))]


def test_review_polish_guards_empty_tools_nesting_binding_and_memory_sync() -> None:
    parent = Agent(session_id="sess-polish", model="gemini-4-neon-high")
    # Polish #1: empty frozenset rejected.
    empty = _make_review_agent(parent, tools=frozenset())
    assert approval_policy.is_native_background_review(empty) is False
    assert approval_policy.delegated_review_tools(empty) is None

    # Polish #2: nested review parent rejected.
    valid_child = _make_review_agent(parent)
    nested = _make_review_agent(valid_child)
    assert approval_policy.is_native_background_review(nested) is False
    assert approval_policy.delegated_review_tools(nested) is None

    # Polish #3: _binding_skipped covers malformed review agent with _persist_disabled=False.
    bad_persist = _make_review_agent(parent, persist_disabled=False)
    assert session_proc._binding_skipped(bad_persist) is True

    # Polish #4: run_post_turn_hooks skips _sync_external_memory_for_turn when _persist_disabled=True.
    synced: list[Any] = []
    valid_child._sync_external_memory_for_turn = lambda **kwargs: synced.append(kwargs)
    outcome = turn_accounting.run_post_turn_hooks(
        valid_child,
        messages=[{"role": "assistant", "content": "done"}],
        original_user_message="review",
        final_response="done",
        should_review_memory=True,
    )
    assert outcome.memory_synced is False
    assert synced == []


def test_review_fork_verifies_reported_model_family_effort_and_reasoning_parity(
    monkeypatch, tmp_path: Path
) -> None:
    # Probe 3d1: parent vs review reasoning_config mismatch refused at marker boundary.
    parent = Agent(session_id="sess-r2-b3", model="gemini-4-neon-high")
    parent.reasoning_config = {"effort": "high"}
    mismatched_rc = _make_review_agent(parent, model="gemini-4-neon-high")
    mismatched_rc.reasoning_config = {"effort": "low"}
    assert approval_policy.is_native_background_review(mismatched_rc) is False
    with pytest.raises(CallerKindRefusedError):
        approval_policy.admit(mismatched_rc)

    # Probe 3a: successful session/set_model returning wrong model family must abort.
    world_3a, rep_3a_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-3a", session_id="sess-r2-3a", model="gemini-4-neon-high"
    )
    world_3a.agent.session_db.values[("sess-r2-3a", "hermes_agy_acp")] = {
        "session_id": "acp-p-3a",
        "cwd": str(world_3a.work),
    }
    world_3a.write({
        "current_model_id": "gemini-4-helium-high",
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-helium"},
            {"id": "thought_level", "currentValue": "high"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-f-3a",
        "prompts": [{"updates_before": ["RAN_ON_WRONG_MODEL_HELIUM"], "stopReason": "end_turn"}],
    })
    res_3a = runtime.run_turn(_make_review_agent(world_3a.agent), user_message="review", messages=[])
    assert res_3a["completed"] is False
    assert "session/prompt" not in _methods(_load_reports_dir(rep_3a_dir)[0])
    assert [c.get("sessionId") for c in _method_params(_load_reports_dir(rep_3a_dir)[0], "session/close")] == ["acp-f-3a"]

    # Probe 3b: fallback set_config_option("model") returning wrong family must abort.
    world_3b, rep_3b_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-3b", session_id="sess-r2-3b", model="gemini-4-neon-high"
    )
    world_3b.agent.session_db.values[("sess-r2-3b", "hermes_agy_acp")] = {
        "session_id": "acp-p-3b",
        "cwd": str(world_3b.work),
    }
    world_3b.write({
        "current_model_id": "gemini-4-helium-high",
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-helium"},
            {"id": "thought_level", "currentValue": "high"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-f-3b",
        "errors": {"session/set_model": {"code": -32601, "message": "unsupported"}},
        "prompts": [{"updates_before": ["RAN_ON_WRONG_MODEL_FALLBACK"], "stopReason": "end_turn"}],
    })
    res_3b = runtime.run_turn(_make_review_agent(world_3b.agent), user_message="review", messages=[])
    assert res_3b["completed"] is False
    assert "session/prompt" not in _methods(_load_reports_dir(rep_3b_dir)[0])

    # Probe 3c: successful session/set_model("gemini-4-neon-low") returning
    # suffix-only currentModelId="gemini-4-neon-high" must abort.
    world_3c, rep_3c_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-3c", session_id="sess-r2-3c", model="gemini-4-neon-low"
    )
    world_3c.agent.session_db.values[("sess-r2-3c", "hermes_agy_acp")] = {
        "session_id": "acp-p-3c",
        "cwd": str(world_3c.work),
    }
    fake_3c = world_3c.root / "bin-3c" / "agy"
    fake_3c.parent.mkdir(parents=True, exist_ok=True)
    rep_3c_dir.mkdir(parents=True, exist_ok=True)
    fake_3c.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(rep_3c_dir / 'report-3c.json')!r}\n"
        "methods = []\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id')\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    open(rep_path, 'w').write(json.dumps({'pid': 1, 'methods': [{'method': x} for x in methods]}))\n"
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-3c', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'modes': {'currentModeId': 'default'}}\n"
        "    elif m == 'session/set_model':\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon-high'}}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_3c.chmod(0o755)
    world_3c.slot["bin"] = str(fake_3c)
    res_3c = runtime.run_turn(_make_review_agent(world_3c.agent), user_message="review", messages=[])
    assert res_3c["completed"] is False
    assert "session/prompt" not in _methods(json.loads((rep_3c_dir / "report-3c.json").read_text(encoding="utf-8")))

    # Test A: canonical family + inherited target effort (override="low") already matches -> no set_model!
    world_ta, rep_ta_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-ta", session_id="sess-r2-ta", model="gemini-4-neon-high"
    )
    world_ta.agent.reasoning_config = {"effort": "low"}
    world_ta.agent.session_db.values[("sess-r2-ta", "hermes_agy_acp")] = {
        "session_id": "acp-p-ta",
        "cwd": str(world_ta.work),
    }
    world_ta.write({
        "current_model_id": "gemini-4-neon",
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-neon"},
            {"id": "thought_level", "currentValue": "low"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-f-ta",
        "errors": {"session/set_config_option": {"code": -32602, "message": "refused"}},
        "prompts": [{"updates_before": ["canon-override-ok"], "stopReason": "end_turn"}],
    })
    review_ta = _make_review_agent(world_ta.agent, model="gemini-4-neon-high")
    review_ta.reasoning_config = {"effort": "low"}
    res_ta = runtime.run_turn(review_ta, user_message="review", messages=[])
    assert res_ta["completed"] is True
    assert res_ta["final_response"] == "canon-override-ok"
    rep_ta = _load_reports_dir(rep_ta_dir)[0]
    assert "session/set_model" not in _methods(rep_ta)
    assert "session/set_config_option" not in _methods(rep_ta)


def test_review_fork_dual_mode_conflict_and_buffered_startup_mode_update(
    monkeypatch, tmp_path: Path
) -> None:
    # Probe 2c: modes=accept-edits + configOptions mode=default, reset refused -> must abort!
    world_2c, rep_2c_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-2c", session_id="sess-r2-2c", model="gemini-4-neon-high"
    )
    world_2c.agent.session_db.values[("sess-r2-2c", "hermes_agy_acp")] = {
        "session_id": "acp-p-2c",
        "cwd": str(world_2c.work),
    }
    world_2c.write({
        "current_model_id": "gemini-4-neon-high",
        "modes": {"currentModeId": "accept-edits"},
        "config_options": [
            {"id": "model", "currentValue": "gemini-4-neon"},
            {"id": "thought_level", "currentValue": "high"},
            {"id": "mode", "currentValue": "default"},
        ],
        "initialize": {
            "agentInfo": {"version": "1.6.7"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-f-2c",
        "errors": {"session/set_config_option": {"code": -32602, "message": "refused"}},
        "prompts": [{"updates_before": ["RAN_DESPITE_MODES_ACCEPT_EDITS"], "stopReason": "end_turn"}],
    })
    res_2c = runtime.run_turn(_make_review_agent(world_2c.agent), user_message="review", messages=[])
    assert res_2c["completed"] is False
    assert "session/prompt" not in _methods(_load_reports_dir(rep_2c_dir)[0])

    # Probe 2e: buffered startup current_mode_update=accept-edits emitted during session/fork -> must abort!
    world_2e, rep_2e_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-2e", session_id="sess-r2-2e", model="gemini-4-neon-high"
    )
    world_2e.agent.session_db.values[("sess-r2-2e", "hermes_agy_acp")] = {
        "session_id": "acp-p-2e",
        "cwd": str(world_2e.work),
    }
    # Custom fake emitting current_mode_update during session/fork.
    fake_2e = world_2e.root / "bin-2e" / "agy"
    fake_2e.parent.mkdir(parents=True, exist_ok=True)
    rep_2e_dir.mkdir(parents=True, exist_ok=True)
    fake_2e.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(rep_2e_dir / 'report-2e.json')!r}\n"
        "methods = []\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id')\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    open(rep_path, 'w').write(json.dumps({'pid': 1, 'methods': [{'method': x} for x in methods]}))\n"
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        upd = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}\n"
        "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
        "        res = {'sessionId': 'acp-f-2e', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'refused'}}) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_2e.chmod(0o755)
    world_2e.slot["bin"] = str(fake_2e)
    res_2e = runtime.run_turn(_make_review_agent(world_2e.agent), user_message="review", messages=[])
    assert res_2e["completed"] is False
    rep_2e = json.loads((rep_2e_dir / "report-2e.json").read_text(encoding="utf-8"))
    assert "session/prompt" not in _methods(rep_2e)
    assert "session/close" in _methods(rep_2e)

    # Probe 3d2: set_model("gemini-4-neon-low") returns bare canonical "gemini-4-neon" without thought_level
    # and set_config_option is refused -> must abort!
    world_3d2, rep_3d2_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-3d2", session_id="sess-r2-3d2", model="gemini-4-neon"
    )
    world_3d2.agent.reasoning_config = {"effort": "low"}
    world_3d2.agent.session_db.values[("sess-r2-3d2", "hermes_agy_acp")] = {
        "session_id": "acp-p-3d2",
        "cwd": str(world_3d2.work),
    }
    fake_3d2 = world_3d2.root / "bin-3d2" / "agy"
    fake_3d2.parent.mkdir(parents=True, exist_ok=True)
    rep_3d2_dir.mkdir(parents=True, exist_ok=True)
    fake_3d2.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(rep_3d2_dir / 'report-3d2.json')!r}\n"
        "methods = []\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id')\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    open(rep_path, 'w').write(json.dumps({'pid': 1, 'methods': [{'method': x} for x in methods]}))\n"
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-3d2', 'models': {'currentModelId': 'gemini-4-neon', 'availableModels': [{'modelId': 'gemini-4-neon-low'}, {'modelId': 'gemini-4-neon-high'}]}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_model':\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon'}}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'refused'}}) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_3d2.chmod(0o755)
    world_3d2.slot["bin"] = str(fake_3d2)
    review_3d2 = _make_review_agent(world_3d2.agent, model="gemini-4-neon")
    review_3d2.reasoning_config = {"effort": "low"}
    res_3d2 = runtime.run_turn(review_3d2, user_message="review", messages=[])
    assert res_3d2["completed"] is False
    rep_3d2 = json.loads((rep_3d2_dir / "report-3d2.json").read_text(encoding="utf-8"))
    assert "session/prompt" not in _methods(rep_3d2)
    assert "session/close" in _methods(rep_3d2)

    # Reverse ordering: default notification during session/fork, accept-edits in fork response, reset refused.
    world_rev, rep_rev_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-rev", session_id="sess-r2-rev", model="gemini-4-neon-high"
    )
    world_rev.agent.session_db.values[("sess-r2-rev", "hermes_agy_acp")] = {
        "session_id": "acp-p-rev",
        "cwd": str(world_rev.work),
    }
    fake_rev = world_rev.root / "bin-rev" / "agy"
    fake_rev.parent.mkdir(parents=True, exist_ok=True)
    rep_rev_dir.mkdir(parents=True, exist_ok=True)
    fake_rev.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(rep_rev_dir / 'report-rev.json')!r}\n"
        "methods = []\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id')\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    open(rep_path, 'w').write(json.dumps({'pid': 1, 'methods': [{'method': x} for x in methods]}))\n"
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        upd = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'default'}}}\n"
        "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
        "        res = {'sessionId': 'acp-f-rev', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'modes': {'currentModeId': 'accept-edits'}}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'refused'}}) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_rev.chmod(0o755)
    world_rev.slot["bin"] = str(fake_rev)
    res_rev = runtime.run_turn(_make_review_agent(world_rev.agent), user_message="review", messages=[])
    assert res_rev["completed"] is False
    rep_rev = json.loads((rep_rev_dir / "report-rev.json").read_text(encoding="utf-8"))
    assert "session/prompt" not in _methods(rep_rev)

    # Late contradictory current_mode_update emitted during session/set_config_option/set_model before prompt.
    world_late, rep_late_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r2-late", session_id="sess-r2-late", model="gemini-4-neon-high"
    )
    world_late.agent.session_db.values[("sess-r2-late", "hermes_agy_acp")] = {
        "session_id": "acp-p-late",
        "cwd": str(world_late.work),
    }
    fake_late = world_late.root / "bin-late" / "agy"
    fake_late.parent.mkdir(parents=True, exist_ok=True)
    rep_late_dir.mkdir(parents=True, exist_ok=True)
    fake_late.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(rep_late_dir / 'report-late.json')!r}\n"
        "methods = []\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id')\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    open(rep_path, 'w').write(json.dumps({'pid': 1, 'methods': [{'method': x} for x in methods]}))\n"
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-late', 'models': {'currentModelId': 'gemini-4-neon-low'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'low'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_model':\n"
        "        upd = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}\n"
        "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon-high'}}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'refused'}}) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_late.chmod(0o755)
    world_late.slot["bin"] = str(fake_late)
    res_late = runtime.run_turn(_make_review_agent(world_late.agent), user_message="review", messages=[])
    assert res_late["completed"] is False
    rep_late = json.loads((rep_late_dir / "report-late.json").read_text(encoding="utf-8"))
    assert "session/prompt" not in _methods(rep_late)


def _write_scripted_agy(bin_path: Path, report_path: Path, body_lines: str) -> None:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"rep_path = {str(report_path)!r}\n"
        "methods = []\n"
        "config_ids = []\n"
        "closes = []\n"
        "def save():\n"
        "    tmp = rep_path + '.tmp'\n"
        "    with open(tmp, 'w', encoding='utf-8') as f:\n"
        "        json.dump({'pid': 1, 'methods': [{'method': x} for x in methods], 'config_ids': config_ids, 'closes': closes}, f)\n"
        "    import os; os.replace(tmp, rep_path)\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method'); mid = msg.get('id'); params = msg.get('params') or {}\n"
        "    if mid is None: continue\n"
        "    methods.append(m)\n"
        "    if m == 'session/set_config_option':\n"
        "        config_ids.append(params.get('configId'))\n"
        "    if m == 'session/close':\n"
        "        closes.append(params.get('sessionId'))\n"
        "    save()\n"
        f"{body_lines}"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    bin_path.chmod(0o755)


def test_review_fork_allows_two_step_model_then_lower_explicit_effort(
    monkeypatch, tmp_path: Path
) -> None:
    # Probe 1g1: suffixed model="gemini-4-neon-high" with explicit override="low"
    # starting from a different family ("gemini-4-helium") and no suffixed low variant.
    world_1g1, rep_dir_1g1 = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-1g1", session_id="sess-r3-1g1", model="gemini-4-neon-high"
    )
    world_1g1.agent.reasoning_config = {"effort": "low"}
    world_1g1.agent.session_db.values[("sess-r3-1g1", "hermes_agy_acp")] = {
        "session_id": "acp-p-1g1",
        "cwd": str(world_1g1.work),
    }
    rep_1g1 = rep_dir_1g1 / "report-1g1.json"
    fake_1g1 = world_1g1.root / "bin-1g1" / "agy"
    _write_scripted_agy(
        fake_1g1,
        rep_1g1,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-1g1', 'models': {'currentModelId': 'gemini-4-helium-high'}, 'modes': {'currentModeId': 'default'}}\n"
        "    elif m == 'session/set_model':\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon-high'}}\n"
        "    elif m == 'session/set_config_option':\n"
        "        res = {'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'low'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_1g1.slot["bin"] = str(fake_1g1)
    rev_1g1 = _make_review_agent(world_1g1.agent, model="gemini-4-neon-high")
    rev_1g1.reasoning_config = {"effort": "low"}
    res_1g1 = runtime.run_turn(rev_1g1, user_message="review", messages=[])
    data_1g1 = json.loads(rep_1g1.read_text(encoding="utf-8"))
    assert res_1g1["completed"] is True
    assert data_1g1["config_ids"] == ["thought_level"]
    assert data_1g1["closes"] == ["acp-f-1g1"]

    # Probe 1g2: bare model="gemini-4-neon" with explicit override="low"
    # where set_model returns default thought_level="high" before follow-up thought_level="low".
    world_1g2, rep_dir_1g2 = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-1g2", session_id="sess-r3-1g2", model="gemini-4-neon"
    )
    world_1g2.agent.reasoning_config = {"effort": "low"}
    world_1g2.agent.session_db.values[("sess-r3-1g2", "hermes_agy_acp")] = {
        "session_id": "acp-p-1g2",
        "cwd": str(world_1g2.work),
    }
    rep_1g2 = rep_dir_1g2 / "report-1g2.json"
    fake_1g2 = world_1g2.root / "bin-1g2" / "agy"
    _write_scripted_agy(
        fake_1g2,
        rep_1g2,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-1g2', 'models': {'currentModelId': 'gemini-4-helium'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_model':\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_config_option':\n"
        "        res = {'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'low'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_1g2.slot["bin"] = str(fake_1g2)
    rev_1g2 = _make_review_agent(world_1g2.agent, model="gemini-4-neon")
    rev_1g2.reasoning_config = {"effort": "low"}
    res_1g2 = runtime.run_turn(rev_1g2, user_message="review", messages=[])
    data_1g2 = json.loads(rep_1g2.read_text(encoding="utf-8"))
    assert res_1g2["completed"] is True
    assert data_1g2["config_ids"] == ["thought_level"]
    assert data_1g2["closes"] == ["acp-f-1g2"]

    # Negative control: two-step thought_level response contradicting requested low still aborts.
    world_bad, rep_dir_bad = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-1g-bad", session_id="sess-r3-1g-bad", model="gemini-4-neon-high"
    )
    world_bad.agent.reasoning_config = {"effort": "low"}
    world_bad.agent.session_db.values[("sess-r3-1g-bad", "hermes_agy_acp")] = {
        "session_id": "acp-p-1g-bad",
        "cwd": str(world_bad.work),
    }
    rep_bad = rep_dir_bad / "report-1g-bad.json"
    fake_bad = world_bad.root / "bin-1g-bad" / "agy"
    _write_scripted_agy(
        fake_bad,
        rep_bad,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-1g-bad', 'models': {'currentModelId': 'gemini-4-helium-high'}, 'modes': {'currentModeId': 'default'}}\n"
        "    elif m == 'session/set_model':\n"
        "        res = {'models': {'currentModelId': 'gemini-4-neon-high'}}\n"
        "    elif m == 'session/set_config_option':\n"
        "        res = {'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_bad.slot["bin"] = str(fake_bad)
    rev_bad = _make_review_agent(world_bad.agent, model="gemini-4-neon-high")
    rev_bad.reasoning_config = {"effort": "low"}
    res_bad = runtime.run_turn(rev_bad, user_message="review", messages=[])
    data_bad = json.loads(rep_bad.read_text(encoding="utf-8"))
    assert res_bad["completed"] is False
    assert "session/prompt" not in _methods(data_bad)
    assert data_bad["closes"] == ["acp-f-1g-bad"]


def test_review_fork_empty_and_null_startup_mode_update_require_verified_reset(
    monkeypatch, tmp_path: Path
) -> None:
    for label, mode_literal in (("empty", "''"), ("null", "None")):
        # Refused reset must abort before session/prompt.
        world, rep_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=f"r3-m-{label}-deny", session_id=f"sess-r3-m-{label}-d"
        )
        world.agent.session_db.values[(f"sess-r3-m-{label}-d", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{label}-d",
            "cwd": str(world.work),
        }
        rep_path = rep_dir / f"report-{label}-d.json"
        fake_bin = world.root / f"bin-{label}-d" / "agy"
        _write_scripted_agy(
            fake_bin,
            rep_path,
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            f"        upd = {{'jsonrpc': '2.0', 'method': 'session/update', 'params': {{'update': {{'sessionUpdate': 'current_mode_update', 'currentModeId': {mode_literal}}}}}}}\n"
            "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
            f"        res = {{'sessionId': 'acp-f-{label}-d', 'models': {{'currentModelId': 'gemini-4-neon-high'}}, 'configOptions': [{{'id': 'model', 'currentValue': 'gemini-4-neon'}}, {{'id': 'thought_level', 'currentValue': 'high'}}, {{'id': 'mode', 'currentValue': 'default'}}]}}\n"
            "    elif m == 'session/set_config_option':\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': 'refused'}}) + '\\n'); sys.stdout.flush()\n"
            "        continue\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n",
        )
        world.slot["bin"] = str(fake_bin)
        res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        assert res["completed"] is False, label
        assert "session/prompt" not in _methods(data), label
        assert data["config_ids"] == ["mode"], label
        assert data["closes"] == [f"acp-f-{label}-d"], label

        # Accepted reset must explicitly send mode reset and succeed.
        world_ok, rep_ok_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=f"r3-m-{label}-ok", session_id=f"sess-r3-m-{label}-ok"
        )
        world_ok.agent.session_db.values[(f"sess-r3-m-{label}-ok", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{label}-ok",
            "cwd": str(world_ok.work),
        }
        rep_ok = rep_ok_dir / f"report-{label}-ok.json"
        fake_ok = world_ok.root / f"bin-{label}-ok" / "agy"
        _write_scripted_agy(
            fake_ok,
            rep_ok,
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            f"        upd = {{'jsonrpc': '2.0', 'method': 'session/update', 'params': {{'update': {{'sessionUpdate': 'current_mode_update', 'currentModeId': {mode_literal}}}}}}}\n"
            "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
            f"        res = {{'sessionId': 'acp-f-{label}-ok', 'models': {{'currentModelId': 'gemini-4-neon-high'}}, 'configOptions': [{{'id': 'model', 'currentValue': 'gemini-4-neon'}}, {{'id': 'thought_level', 'currentValue': 'high'}}, {{'id': 'mode', 'currentValue': 'default'}}]}}\n"
            "    elif m == 'session/set_config_option':\n"
            "        res = {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n",
        )
        world_ok.slot["bin"] = str(fake_ok)
        res_ok = runtime.run_turn(_make_review_agent(world_ok.agent), user_message="review", messages=[])
        data_ok = json.loads(rep_ok.read_text(encoding="utf-8"))
        assert res_ok["completed"] is True, label
        assert data_ok["config_ids"] == ["mode"], label
        assert data_ok["closes"] == [f"acp-f-{label}-ok"], label

    # Positive control: absent notification keeps zero mode config RPCs.
    world_clean, rep_clean_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-m-clean", session_id="sess-r3-m-clean"
    )
    world_clean.agent.session_db.values[("sess-r3-m-clean", "hermes_agy_acp")] = {
        "session_id": "acp-p-clean",
        "cwd": str(world_clean.work),
    }
    rep_clean = rep_clean_dir / "report-clean.json"
    fake_clean = world_clean.root / "bin-clean" / "agy"
    _write_scripted_agy(
        fake_clean,
        rep_clean,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-clean', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_clean.slot["bin"] = str(fake_clean)
    res_clean = runtime.run_turn(_make_review_agent(world_clean.agent), user_message="review", messages=[])
    data_clean = json.loads(rep_clean.read_text(encoding="utf-8"))
    assert res_clean["completed"] is True
    assert data_clean["config_ids"] == []
    assert data_clean["closes"] == ["acp-f-clean"]


def test_review_fork_revalidates_late_unsafe_mode_and_model_at_prompt_handoff(
    monkeypatch, tmp_path: Path
) -> None:
    def _run_case(name: str, *, mode_update: str | None = None, model_update: str | None = None, inject_in_turn_queue: bool = False):
        world, rep_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=name, session_id=f"sess-{name}", model="gemini-4-neon-high"
        )
        world.agent.session_db.values[(f"sess-{name}", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{name}",
            "cwd": str(world.work),
        }
        rep_path = rep_dir / f"report-{name}.json"
        fake_bin = world.root / f"bin-{name}" / "agy"
        _write_scripted_agy(
            fake_bin,
            rep_path,
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            f"        res = {{'sessionId': 'acp-f-{name}', 'models': {{'currentModelId': 'gemini-4-neon-high'}}, 'configOptions': [{{'id': 'model', 'currentValue': 'gemini-4-neon'}}, {{'id': 'thought_level', 'currentValue': 'high'}}, {{'id': 'mode', 'currentValue': 'accept-edits'}}]}}\n"
            "    elif m == 'session/set_config_option':\n"
            "        res = {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n",
        )
        world.slot["bin"] = str(fake_bin)

        real_ensure = runtime.ensure
        real_drain = session_proc._drain_idle_delivery

        payload = None
        if mode_update is not None:
            payload = {"update": {"sessionUpdate": "current_mode_update", "currentModeId": mode_update}}
        elif model_update is not None:
            payload = {
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [{"id": "model", "currentValue": model_update}],
                }
            }

        def wrapped_ensure(*args: Any, **kwargs: Any):
            ensured = real_ensure(*args, **kwargs)
            if payload is not None and not inject_in_turn_queue:
                ensured.proc.idle_delivery.buffer_update(payload)
            return ensured

        def wrapped_drain(proc: Any) -> None:
            real_drain(proc)
            if payload is not None and inject_in_turn_queue and proc.active_prompt is not None:
                proc.active_prompt.turn_queue.put(("update", payload))

        monkeypatch.setattr(runtime, "ensure", wrapped_ensure)
        monkeypatch.setattr(session_proc, "_drain_idle_delivery", wrapped_drain)
        res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        monkeypatch.setattr(runtime, "ensure", real_ensure)
        monkeypatch.setattr(session_proc, "_drain_idle_delivery", real_drain)
        return res, data

    # r3_3d: accepted reset, then post-reset unsafe mode update received before prompt dispatch.
    res_idle, data_idle = _run_case("r3-3d-idle", mode_update="accept-edits")
    assert res_idle["completed"] is False
    assert "session/prompt" not in _methods(data_idle)
    assert data_idle["config_ids"] == ["mode"]
    assert data_idle["closes"] == ["acp-f-r3-3d-idle"]

    # Same hazard arriving in turn_queue right after queue swap before initial prompt dispatch.
    res_tq, data_tq = _run_case("r3-3d-tq", mode_update="accept-edits", inject_in_turn_queue=True)
    assert res_tq["completed"] is False
    assert "session/prompt" not in _methods(data_tq)
    assert data_tq["closes"] == ["acp-f-r3-3d-tq"]

    # Late contradicting model update received after setup and before prompt dispatch.
    res_model, data_model = _run_case("r3-3d-model", model_update="gemini-4-helium")
    assert res_model["completed"] is False
    assert "session/prompt" not in _methods(data_model)
    assert data_model["closes"] == ["acp-f-r3-3d-model"]

    # Positive control: accepted reset with no post-reset unsafe update succeeds.
    res_ok, data_ok = _run_case("r3-3d-ok")
    assert res_ok["completed"] is True
    assert "session/prompt" in _methods(data_ok)
    assert data_ok["config_ids"] == ["mode"]
    assert data_ok["closes"] == ["acp-f-r3-3d-ok"]


def test_r3_ordering_bug1_ack_overwrite_mode_model_and_thought(
    monkeypatch, tmp_path: Path
) -> None:
    # Mode ack-overwrite: frame 1 reply says default, frame 2 notification says accept-edits,
    # and Event gating forces frame 2 to apply BEFORE _acknowledge_applied_config runs.
    world, rep_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-ord-b1-mode", session_id="sess-r3-ord-b1-mode"
    )
    world.agent.session_db.values[("sess-r3-ord-b1-mode", "hermes_agy_acp")] = {
        "session_id": "acp-p-b1-mode",
        "cwd": str(world.work),
    }
    rep_path = rep_dir / "report-b1-mode.json"
    fake_bin = world.root / "bin-b1-mode" / "agy"
    _write_scripted_agy(
        fake_bin,
        rep_path,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-b1-mode', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'accept-edits'}]}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}}) + '\\n'); sys.stdout.flush()\n"
        "        upd = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}\n"
        "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world.slot["bin"] = str(fake_bin)

    trace: list[tuple] = []
    unsafe_applied = threading.Event()
    real_apply = session_proc._apply_live_update
    real_ack = session_proc._acknowledge_applied_config

    def traced_apply(proc: Any, params: Any, *, rx_seq: int | None = None) -> None:
        nested = params.get("update") if isinstance(params, dict) else {}
        kind = nested.get("sessionUpdate") if isinstance(nested, dict) else None
        real_apply(proc, params, rx_seq=rx_seq)
        trace.append(("apply", kind, rx_seq, proc.reported_mode))
        if kind == "current_mode_update" and proc.reported_mode == "accept-edits":
            unsafe_applied.set()

    def traced_ack(proc: Any, config_id: str, value: str, result: Any, *, reply_seq: int | None = None) -> None:
        if config_id == "mode":
            assert unsafe_applied.wait(timeout=3.0), "expected trailing unsafe update before ack"
        before = proc.reported_mode
        real_ack(proc, config_id, value, result, reply_seq=reply_seq)
        trace.append(("ack", config_id, reply_seq, before, proc.reported_mode))

    monkeypatch.setattr(session_proc, "_apply_live_update", traced_apply)
    monkeypatch.setattr(session_proc, "_acknowledge_applied_config", traced_ack)

    res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert res["completed"] is False
    assert "session/prompt" not in _methods(data)
    assert data["closes"] == ["acp-f-b1-mode"]
    # Exact causal trace: frame 2 unsafe update applied BEFORE frame 1 ack, and ack did NOT overwrite it.
    apply_idx = next(i for i, e in enumerate(trace) if e[0] == "apply" and e[1] == "current_mode_update")
    ack_idx = next(i for i, e in enumerate(trace) if e[0] == "ack" and e[1] == "mode")
    assert apply_idx < ack_idx
    assert trace[apply_idx][2] > trace[ack_idx][2]
    assert trace[ack_idx][3] == "accept-edits"
    assert trace[ack_idx][4] == "accept-edits"

    # Model + thought_level ack-overwrite: trailing config_option_update changes model to gemini-4-helium
    # and thought_level to low, applied BEFORE set_model ack runs.
    world_m, rep_m_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-ord-b1-model", session_id="sess-r3-ord-b1-model", model="gemini-4-neon-high"
    )
    world_m.agent.session_db.values[("sess-r3-ord-b1-model", "hermes_agy_acp")] = {
        "session_id": "acp-p-b1-model",
        "cwd": str(world_m.work),
    }
    rep_m = rep_m_dir / "report-b1-model.json"
    fake_m = world_m.root / "bin-b1-model" / "agy"
    _write_scripted_agy(
        fake_m,
        rep_m,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-b1-model', 'models': {'currentModelId': 'gemini-4-helium-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/set_model':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'models': {'currentModelId': 'gemini-4-neon-high'}}}) + '\\n'); sys.stdout.flush()\n"
        "        upd = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'config_option_update', 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'low'}]}}}\n"
        "        sys.stdout.write(json.dumps(upd) + '\\n'); sys.stdout.flush()\n"
        "        continue\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_m.slot["bin"] = str(fake_m)
    model_upd_applied = threading.Event()
    m_trace: list[tuple] = []

    def traced_apply_m(proc: Any, params: Any, *, rx_seq: int | None = None) -> None:
        real_apply(proc, params, rx_seq=rx_seq)
        nested = params.get("update") if isinstance(params, dict) else {}
        if isinstance(nested, dict) and nested.get("sessionUpdate") == "config_option_update":
            m_trace.append(("apply_cfg", rx_seq, proc.reported_model_family, proc.reported_thought_level))
            model_upd_applied.set()

    def traced_ack_m(proc: Any, config_id: str, value: str, result: Any, *, reply_seq: int | None = None) -> None:
        if config_id == "model":
            assert model_upd_applied.wait(timeout=3.0)
        real_ack(proc, config_id, value, result, reply_seq=reply_seq)
        m_trace.append(("ack", config_id, reply_seq, proc.reported_model_family, proc.reported_thought_level))

    monkeypatch.setattr(session_proc, "_apply_live_update", traced_apply_m)
    monkeypatch.setattr(session_proc, "_acknowledge_applied_config", traced_ack_m)

    res_m = runtime.run_turn(_make_review_agent(world_m.agent, model="gemini-4-neon-high"), user_message="review", messages=[])
    data_m = json.loads(rep_m.read_text(encoding="utf-8"))
    assert res_m["completed"] is False
    assert "session/prompt" not in _methods(data_m)
    assert data_m["closes"] == ["acp-f-b1-model"]
    assert m_trace[0][0] == "apply_cfg"
    assert m_trace[1][0] == "ack"
    assert m_trace[0][1] > m_trace[1][2]
    assert m_trace[1][3] == "gemini-4-helium"
    assert m_trace[1][4] == "low"


def test_r3_ordering_bug2_post_start_pre_register_queue_aborts(
    monkeypatch, tmp_path: Path
) -> None:
    world, rep_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-ord-b2", session_id="sess-r3-ord-b2"
    )
    world.agent.session_db.values[("sess-r3-ord-b2", "hermes_agy_acp")] = {
        "session_id": "acp-p-b2",
        "cwd": str(world.work),
    }
    rep_path = rep_dir / "report-b2.json"
    go_file = world.root / "emit-b2"
    fake_bin = world.root / "bin-b2" / "agy"
    _write_scripted_agy(
        fake_bin,
        rep_path,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-b2', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "        import threading, os, time\n"
        f"        def _later():\n"
        f"            while not os.path.exists({str(go_file)!r}): time.sleep(0.005)\n"
        "            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}) + '\\n'); sys.stdout.flush()\n"
        "        threading.Thread(target=_later, daemon=True).start()\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world.slot["bin"] = str(fake_bin)

    unsafe_seen = threading.Event()
    real_apply = session_proc._apply_live_update
    real_ensure = runtime.ensure
    trace: list[str] = []

    def traced_apply(proc: Any, params: Any, *, rx_seq: int | None = None) -> None:
        real_apply(proc, params, rx_seq=rx_seq)
        nested = params.get("update") if isinstance(params, dict) else {}
        if isinstance(nested, dict) and nested.get("sessionUpdate") == "current_mode_update":
            trace.append(f"apply:{proc.reported_mode}:seq={rx_seq}")
            unsafe_seen.set()

    def wrapped_ensure(*args: Any, **kwargs: Any):
        ensured = real_ensure(*args, **kwargs)
        trace.append("ensure_done")
        go_file.write_text("1", encoding="utf-8")
        assert unsafe_seen.wait(timeout=3.0)
        trace.append("after_unsafe_before_prompt")
        return ensured

    monkeypatch.setattr(session_proc, "_apply_live_update", traced_apply)
    monkeypatch.setattr(runtime, "ensure", wrapped_ensure)

    res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert res["completed"] is False
    assert "session/prompt" not in _methods(data)
    assert data["closes"] == ["acp-f-b2"]
    assert trace[0] == "ensure_done"
    assert trace[1].startswith("apply:accept-edits:")
    assert trace[2] == "after_unsafe_before_prompt"


def test_r3_ordering_bug3_turn_queue_on_allocated_contention_and_benign_retry(
    monkeypatch, tmp_path: Path
) -> None:
    def _run_wire_case(name: str, *, mode: str, trigger: str, update_kind: str = "unsafe_mode"):
        world, rep_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=name, session_id=f"sess-{name}", model="gemini-4-neon-high"
        )
        world.agent.session_db.values[(f"sess-{name}", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{name}",
            "cwd": str(world.work),
        }
        rep_path = rep_dir / f"report-{name}.json"
        go_file = world.root / f"emit-{name}"
        fake_bin = world.root / f"bin-{name}" / "agy"
        if update_kind == "unsafe_mode":
            upd_expr = "{'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}"
        else:
            upd_expr = "{'sessionUpdate': 'usage_update', 'used': 123, 'size': 1000}"
        _write_scripted_agy(
            fake_bin,
            rep_path,
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            f"        res = {{'sessionId': 'acp-f-{name}', 'models': {{'currentModelId': 'gemini-4-neon-high'}}, 'configOptions': [{{'id': 'model', 'currentValue': 'gemini-4-neon'}}, {{'id': 'thought_level', 'currentValue': 'high'}}, {{'id': 'mode', 'currentValue': {mode!r}}}]}}\n"
            "        import threading, os, time\n"
            "        def _later():\n"
            f"            while not os.path.exists({str(go_file)!r}): time.sleep(0.005)\n"
            f"            sys.stdout.write(json.dumps({{'jsonrpc': '2.0', 'method': 'session/update', 'params': {{'update': {upd_expr}}}}}) + '\\n'); sys.stdout.flush()\n"
            "        threading.Thread(target=_later, daemon=True).start()\n"
            "    elif m == 'session/set_config_option':\n"
            "        res = {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n",
        )
        world.slot["bin"] = str(fake_bin)

        real_send_prompt = session_proc._send_prompt_request
        fired = {"done": False}
        trace: list[str] = []

        def wrapped_send(client: Any, params: dict[str, Any], **kwargs: Any):
            if not fired["done"]:
                fired["done"] = True
                if trigger == "on_allocated":
                    orig_alloc = kwargs.get("on_allocated")

                    def wrapped_alloc(mid: Any) -> None:
                        if callable(orig_alloc):
                            orig_alloc(mid)
                        base_seq = client.update_rx_seq
                        go_file.write_text("1", encoding="utf-8")
                        deadline = time.monotonic() + 3.0
                        while client.update_rx_seq == base_seq and time.monotonic() < deadline:
                            time.sleep(0.005)
                        assert client.update_rx_seq > base_seq
                        trace.append(f"on_allocated_saw_seq:{base_seq}->{client.update_rx_seq}")

                    kwargs["on_allocated"] = wrapped_alloc
                elif trigger == "contention":
                    def _emit_while_locked() -> None:
                        base_seq = client.update_rx_seq
                        go_file.write_text("1", encoding="utf-8")
                        deadline = time.monotonic() + 3.0
                        while client.update_rx_seq == base_seq and time.monotonic() < deadline:
                            time.sleep(0.005)
                        assert client.update_rx_seq > base_seq
                        trace.append(f"contention_saw_seq:{base_seq}->{client.update_rx_seq}")
                        client._frame_lock.release()

                    client._frame_lock.acquire()
                    threading.Thread(target=_emit_while_locked, daemon=True).start()
            trace.append(f"send_req:require={kwargs.get('require_update_seq')}")
            return real_send_prompt(client, params, **kwargs)

        monkeypatch.setattr(session_proc, "_send_prompt_request", wrapped_send)
        res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        monkeypatch.setattr(session_proc, "_send_prompt_request", real_send_prompt)
        return res, data, trace

    # Unsafe update arrives during on_allocated -> zero prompt bytes sent, child closed once.
    res_alloc, data_alloc, trace_alloc = _run_wire_case(
        "r3-ord-b3-alloc", mode="default", trigger="on_allocated"
    )
    assert res_alloc["completed"] is False
    assert "session/prompt" not in _methods(data_alloc)
    assert data_alloc["closes"] == ["acp-f-r3-ord-b3-alloc"]
    assert any(t.startswith("on_allocated_saw_seq:") for t in trace_alloc)

    # Unsafe update arrives while _frame_lock is held (write contention) -> zero prompt bytes sent.
    res_cnt, data_cnt, trace_cnt = _run_wire_case(
        "r3-ord-b3-contend", mode="default", trigger="contention"
    )
    assert res_cnt["completed"] is False
    assert "session/prompt" not in _methods(data_cnt)
    assert data_cnt["closes"] == ["acp-f-r3-ord-b3-contend"]
    assert any(t.startswith("contention_saw_seq:") for t in trace_cnt)

    # Benign usage_update arrives during on_allocated -> rolls back, retries, sends prompt ONCE.
    res_ok, data_ok, trace_ok = _run_wire_case(
        "r3-ord-b3-benign", mode="default", trigger="on_allocated", update_kind="usage"
    )
    assert res_ok["completed"] is True
    assert _methods(data_ok).count("session/prompt") == 1
    assert data_ok["closes"] == ["acp-f-r3-ord-b3-benign"]
    assert len([t for t in trace_ok if t.startswith("send_req:")]) == 2


def test_r3_ordering_genuine_later_safe_reset_and_post_send_limit(
    monkeypatch, tmp_path: Path
) -> None:
    # 1) Genuine later confirmed safe reset after an unsafe notification (NO sticky ban).
    world, rep_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-ord-reset", session_id="sess-r3-ord-reset"
    )
    world.agent.session_db.values[("sess-r3-ord-reset", "hermes_agy_acp")] = {
        "session_id": "acp-p-reset",
        "cwd": str(world.work),
    }
    rep_path = rep_dir / "report-reset.json"
    fake_bin = world.root / "bin-reset" / "agy"
    _write_scripted_agy(
        fake_bin,
        rep_path,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}) + '\\n'); sys.stdout.flush()\n"
        "        res = {'sessionId': 'acp-f-reset', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'accept-edits'}]}\n"
        "    elif m == 'session/set_config_option':\n"
        "        res = {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world.slot["bin"] = str(fake_bin)
    res_reset = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
    data_reset = json.loads(rep_path.read_text(encoding="utf-8"))
    assert res_reset["completed"] is True
    assert data_reset["config_ids"] == ["mode"]
    assert data_reset["closes"] == ["acp-f-reset"]

    # 2) Post-send causal boundary control: server emits accept-edits ONLY after reading session/prompt.
    world_ps, rep_ps_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r3-ord-post", session_id="sess-r3-ord-post"
    )
    world_ps.agent.session_db.values[("sess-r3-ord-post", "hermes_agy_acp")] = {
        "session_id": "acp-p-post",
        "cwd": str(world_ps.work),
    }
    rep_ps = rep_ps_dir / "report-post.json"
    fake_ps = world_ps.root / "bin-post" / "agy"
    _write_scripted_agy(
        fake_ps,
        rep_ps,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-post', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}) + '\\n'); sys.stdout.flush()\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world_ps.slot["bin"] = str(fake_ps)
    ps_trace: list[str] = []
    real_apply = session_proc._apply_live_update
    real_send = session_proc._send_prompt_request

    def ps_send(client: Any, params: dict[str, Any], **kwargs: Any):
        ps_trace.append("send_prompt")
        return real_send(client, params, **kwargs)

    def ps_apply(proc: Any, params: Any, *, rx_seq: int | None = None) -> None:
        real_apply(proc, params, rx_seq=rx_seq)
        nested = params.get("update") if isinstance(params, dict) else {}
        if isinstance(nested, dict) and nested.get("sessionUpdate") == "current_mode_update":
            ps_trace.append("post_send_apply")

    monkeypatch.setattr(session_proc, "_send_prompt_request", ps_send)
    monkeypatch.setattr(session_proc, "_apply_live_update", ps_apply)
    res_ps = runtime.run_turn(_make_review_agent(world_ps.agent), user_message="review", messages=[])
    data_ps = json.loads(rep_ps.read_text(encoding="utf-8"))
    assert res_ps["completed"] is True
    assert data_ps["closes"] == ["acp-f-post"]
    assert ps_trace == ["send_prompt"] or ps_trace == ["send_prompt", "post_send_apply"]


def test_r5_b1_concurrent_stale_ack_cannot_overwrite_model_or_partial_thought(
    monkeypatch, tmp_path: Path
) -> None:
    # Real subprocess + sys.settrace pausing main thread right after the staleness check
    # in _capture_session_config (model+effort) and _acknowledge_applied_config (partial thought).
    def _run_toctou(
        *,
        name: str,
        target_func: str,
        trigger_var: str,
        model: str,
        extra_reasoning: dict[str, str] | None,
        script_body: str,
    ):
        world, rep_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=name, session_id=f"sess-{name}", model=model
        )
        if extra_reasoning is not None:
            world.agent.reasoning_config = dict(extra_reasoning)
        world.agent.session_db.values[(f"sess-{name}", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{name}",
            "cwd": str(world.work),
        }
        rep_path = rep_dir / f"report-{name}.json"
        fake_bin = world.root / f"bin-{name}" / "agy"
        _write_scripted_agy(fake_bin, rep_path, script_body)
        world.slot["bin"] = str(fake_bin)

        paused = threading.Event()
        applied = threading.Event()
        go_file = world.root / f"go-{name}"
        main_tid = threading.get_ident()
        real_apply = session_proc._apply_live_update

        def _watch_apply(proc: Any, params: Any, *args: Any, **kwargs: Any) -> None:
            real_apply(proc, params, *args, **kwargs)
            nested = params.get("update") if isinstance(params, dict) else {}
            if isinstance(nested, dict) and nested.get("sessionUpdate") == "config_option_update":
                if paused.is_set():
                    applied.set()

        monkeypatch.setattr(session_proc, "_apply_live_update", _watch_apply)
        hit = {"done": False}

        def _tracer(frame, event, _arg):
            if threading.get_ident() != main_tid or event != "line":
                return _tracer
            if not hit["done"] and frame.f_code.co_name == target_func:
                loc = frame.f_locals
                if loc.get(trigger_var) is False:
                    # Only wait when _GUARD is unlocked (R4 TOCTOU window). On R5,
                    # _GUARD is held across check+write so no interleaving is possible.
                    if session_proc._GUARD.acquire(blocking=False):
                        session_proc._GUARD.release()
                        hit["done"] = True
                        paused.set()
                        go_file.write_text("1", encoding="utf-8")
                        applied.wait(timeout=3.0)
            return _tracer

        def _after_ack(proc: Any, config_id: str, *args: Any, **kwargs: Any) -> None:
            real_ack(proc, config_id, *args, **kwargs)
            expected_cfg = "model" if trigger_var == "model_stale" else "thought_level"
            if config_id == expected_cfg and not go_file.exists():
                paused.set()
                go_file.write_text("1", encoding="utf-8")
                applied.wait(timeout=3.0)

        real_ack = session_proc._acknowledge_applied_config
        monkeypatch.setattr(session_proc, "_acknowledge_applied_config", _after_ack)

        rev = _make_review_agent(world.agent, model=model)
        if extra_reasoning is not None:
            rev.reasoning_config = dict(extra_reasoning)
        old_trace = sys.gettrace()
        sys.settrace(_tracer)
        try:
            res = runtime.run_turn(rev, user_message="review", messages=[])
        finally:
            sys.settrace(old_trace)
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        return res, data, hit["done"], applied.is_set()

    # 1a) Model + effort downgrade during session/set_model
    res_m, data_m, paused_m, applied_m = _run_toctou(
        name="r5-b1m",
        target_func="_capture_session_config_locked",
        trigger_var="model_stale",
        model="gemini-4-neon-high",
        extra_reasoning=None,
        script_body=(
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            "        res = {'sessionId': 'acp-f-r5-b1m', 'models': {'currentModelId': 'gemini-4-helium-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
            "    elif m == 'session/set_model':\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'models': {'currentModelId': 'gemini-4-neon-high'}}}) + '\\n'); sys.stdout.flush()\n"
            "        import os, threading, time\n"
            "        def _emit_m():\n"
            "            gf = os.path.join(os.path.dirname(os.path.dirname(rep_path)), 'go-r5-b1m')\n"
            "            while not os.path.exists(gf): time.sleep(0.005)\n"
            "            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'config_option_update', 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'low'}]}}}) + '\\n'); sys.stdout.flush()\n"
            "        threading.Thread(target=_emit_m, daemon=True).start()\n"
            "        continue\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n"
        ),
    )
    assert (not paused_m) or applied_m, (paused_m, applied_m)
    assert res_m["completed"] is False, (res_m, data_m, paused_m, applied_m)
    assert "session/prompt" not in _methods(data_m)
    assert data_m["closes"] == ["acp-f-r5-b1m"]

    # 1b) Partial empty {} thought_level ack during two-step lower effort
    res_t, data_t, paused_t, applied_t = _run_toctou(
        name="r5-b1t",
        target_func="_acknowledge_applied_config",
        trigger_var="thought_stale",
        model="gemini-4-neon-high",
        extra_reasoning={"effort": "low"},
        script_body=(
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    elif m == 'session/fork':\n"
            "        res = {'sessionId': 'acp-f-r5-b1t', 'models': {'currentModelId': 'gemini-4-helium-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-helium'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'default'}]}\n"
            "    elif m == 'session/set_model':\n"
            "        res = {'models': {'currentModelId': 'gemini-4-neon-high'}}\n"
            "    elif m == 'session/set_config_option':\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
            "        import os, threading, time\n"
            "        def _emit_t():\n"
            "            gf = os.path.join(os.path.dirname(os.path.dirname(rep_path)), 'go-r5-b1t')\n"
            "            while not os.path.exists(gf): time.sleep(0.005)\n"
            "            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'config_option_update', 'configOptions': [{'id': 'thought_level', 'currentValue': 'high'}]}}}) + '\\n'); sys.stdout.flush()\n"
            "        threading.Thread(target=_emit_t, daemon=True).start()\n"
            "        continue\n"
            "    elif m == 'session/prompt':\n"
            "        res = {'stopReason': 'end_turn'}\n"
            "    else:\n"
            "        res = {}\n"
        ),
    )
    assert (not paused_t) or applied_t, (paused_t, applied_t)
    assert res_t["completed"] is False, (res_t, data_t, paused_t, applied_t)
    assert "session/prompt" not in _methods(data_t)
    assert data_t["closes"] == ["acp-f-r5-b1t"]


def test_r5_n2_drain_turn_queue_preserves_order_of_concurrent_events() -> None:
    import queue as qmod

    class _RaceQueue(qmod.Queue):
        def __init__(self) -> None:
            super().__init__()
            self._injected = False

        def get_nowait(self):
            try:
                return super().get_nowait()
            except qmod.Empty:
                if not self._injected:
                    self._injected = True
                    # Simulate concurrent reader arriving right after drain sees Empty.
                    self.put(("permission", "perm-2", {}))
                    self.put(("eof", EOFError("closed")))
                raise

    tq = _RaceQueue()
    tq.put(("permission", "perm-1", {}))
    tq.put(("update", {"update": {"sessionUpdate": "usage_update", "used": 1, "size": 10}}))

    proc = session_proc.Proc(
        popen=None,
        client=None,
        cwd="/tmp",
        dirs_fingerprint="",
        acp_session_id="acp-n2",
        prompt_fingerprint="",
        mcp_fingerprint="",
    )
    session_proc._drain_turn_queue_updates(proc, tq)

    out = []
    while not tq.empty():
        ev = tq.get_nowait()
        out.append(f"{ev[0]}:{ev[1]}" if ev[0] == "permission" else ev[0])
    assert out == ["permission:perm-1", "permission:perm-2", "eof"]


def test_r5_n1_n4_establish_safe_mode_clobber_and_confirmed_later_reset(
    monkeypatch, tmp_path: Path
) -> None:
    # N4: older in-flight unsafe mode update (rx_seq=2) followed by strictly newer confirmed
    # safe reset reply (reply_seq=3) succeeds; later unsafe update (rx_seq=4) fails closed.
    world, rep_dir = _boot_per_pid(
        monkeypatch, tmp_path, name="r5-n4-ok", session_id="sess-r5-n4-ok"
    )
    world.agent.session_db.values[("sess-r5-n4-ok", "hermes_agy_acp")] = {
        "session_id": "acp-p-n4-ok",
        "cwd": str(world.work),
    }
    rep_path = rep_dir / "report-n4-ok.json"
    fake_bin = world.root / "bin-n4-ok" / "agy"
    _write_scripted_agy(
        fake_bin,
        rep_path,
        "    if m == 'initialize':\n"
        "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
        "    elif m == 'session/fork':\n"
        "        res = {'sessionId': 'acp-f-n4-ok', 'models': {'currentModelId': 'gemini-4-neon-high'}, 'configOptions': [{'id': 'model', 'currentValue': 'gemini-4-neon'}, {'id': 'thought_level', 'currentValue': 'high'}, {'id': 'mode', 'currentValue': 'accept-edits'}]}\n"
        "    elif m == 'session/set_config_option':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'sessionUpdate': 'current_mode_update', 'currentModeId': 'accept-edits'}}}) + '\\n'); sys.stdout.flush()\n"
        "        res = {'configOptions': [{'id': 'mode', 'currentValue': 'default'}]}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'stopReason': 'end_turn'}\n"
        "    else:\n"
        "        res = {}\n",
    )
    world.slot["bin"] = str(fake_bin)
    res_n4 = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
    data_n4 = json.loads(rep_path.read_text(encoding="utf-8"))
    assert res_n4["completed"] is True
    assert "session/prompt" in _methods(data_n4)
    assert data_n4["closes"] == ["acp-f-n4-ok"]

    # N1: _establish_safe_mode must never overwrite reported_mode back to safe_mode after returning.
    proc = session_proc.Proc(
        popen=None,
        client=None,
        cwd="/tmp",
        dirs_fingerprint="",
        acp_session_id="acp-n1",
        prompt_fingerprint="",
        mcp_fingerprint="",
    )
    proc.reported_mode = "accept-edits"
    real_set = session_proc._set_config_option
    real_drain = session_proc._drain_idle_delivery

    def _fake_set(p: Any, cfg: str, val: str) -> bool:
        p.reported_mode = "default"
        p.mode_state_seq = 2
        return True

    def _inject_late_unsafe(p: Any) -> None:
        session_proc._apply_live_update(
            p,
            {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}},
            rx_seq=3,
        )

    monkeypatch.setattr(session_proc, "_set_config_option", _fake_set)
    monkeypatch.setattr(session_proc, "_drain_idle_delivery", _inject_late_unsafe)
    try:
        assert session_proc._establish_safe_mode(world.agent, proc) is False
        assert proc.reported_mode == "accept-edits"
        assert proc.applied_mode is None
    finally:
        monkeypatch.setattr(session_proc, "_set_config_option", real_set)
        monkeypatch.setattr(session_proc, "_drain_idle_delivery", real_drain)


def test_r6_review_refuses_non_atomic_transport_and_cleans_up(
    monkeypatch, tmp_path: Path
) -> None:
    import acp_client
    from errors import AgyAcpError

    # 1) Spawned review refused with zero RPCs when stdin OR stdout non-blocking setup fails.
    for fail_attr in ("_init_selectable_stdin", "_init_selectable_stdout"):
        world, rep_dir = _boot_per_pid(
            monkeypatch, tmp_path, name=f"r6-{fail_attr}", session_id=f"sess-r6-{fail_attr}"
        )
        world.agent.session_db.values[(f"sess-r6-{fail_attr}", "hermes_agy_acp")] = {
            "session_id": f"acp-p-{fail_attr}",
            "cwd": str(world.work),
        }
        rep_path = rep_dir / f"report-{fail_attr}.json"
        fake_bin = world.root / f"bin-{fail_attr}" / "agy"
        _write_scripted_agy(
            fake_bin,
            rep_path,
            "    if m == 'initialize':\n"
            "        res = {'agentInfo': {'version': '1.6.7'}, 'agentCapabilities': {'sessionCapabilities': {'fork': {}}}}\n"
            "    else:\n"
            "        res = {}\n",
        )
        world.slot["bin"] = str(fake_bin)
        parent_key = (f"sess-r6-{fail_attr}", "hermes_agy_acp")
        parent_before = dict(world.agent.session_db.values[parent_key])
        cap_calls = 0
        spawned_popens: list[Any] = []
        released_listeners = 0
        unregistered = 0
        orig_cap = getattr(acp_client.AcpClient, fail_attr)
        orig_spawn = session_proc._spawn
        orig_release_acq = session_proc.release_acquired
        orig_unreg = session_proc.release_child_registration

        def _spy_cap(_s: Any) -> int:
            nonlocal cap_calls
            cap_calls += 1
            return -1

        def _spy_spawn(*a: Any, **kw: Any) -> Any:
            p = orig_spawn(*a, **kw)
            spawned_popens.append(p)
            return p

        def _spy_release(att_arg: Any) -> None:
            nonlocal released_listeners
            released_listeners += 1
            return orig_release_acq(att_arg)

        def _spy_unreg(*a: Any, **kw: Any) -> Any:
            nonlocal unregistered
            unregistered += 1
            return orig_unreg(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(acp_client.AcpClient, fail_attr, staticmethod(_spy_cap))
            mp.setattr(session_proc, "_spawn", _spy_spawn)
            mp.setattr(session_proc, "release_acquired", _spy_release)
            mp.setattr(session_proc, "release_child_registration", _spy_unreg)
            procs_before = set(session_proc._PROCS.keys())
            res = runtime.run_turn(_make_review_agent(world.agent), user_message="review", messages=[])
            procs_after = set(session_proc._PROCS.keys())
        assert orig_cap is not None
        assert res["completed"] is False
        assert cap_calls >= 1, f"{fail_attr} capability check was never exercised"
        assert not rep_path.exists() or _methods(json.loads(rep_path.read_text(encoding="utf-8"))) == []
        assert len(spawned_popens) == 1
        assert spawned_popens[0].poll() is not None, "child process was not reaped"
        assert released_listeners >= 1, "MCP listener attachment was not released"
        assert unregistered >= 1, "child registration was not cleaned up"
        assert procs_after == procs_before, "review proc leaked into _PROCS"
        assert world.agent.session_db.values[parent_key] == parent_before

    # 2) Direct prompt() refuses fallback client (False) AND fake client omitting attribute.
    class _MemIn:
        def __init__(self) -> None:
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _MemOut:
        def __init__(self) -> None:
            self._q: Any = __import__("queue").Queue()

        def read(self, _n: int) -> bytes:
            return self._q.get()

        def close(self) -> None:
            self._q.put(b"")

    mem_in = _MemIn()
    mem_out = _MemOut()
    fb_client = acp_client.AcpClient(mem_in, mem_out, version="1.2.3")
    try:
        assert fb_client.has_atomic_rx_write_handoff is False
        proc = session_proc.Proc(
            popen=None,
            client=fb_client,
            cwd="/tmp",
            dirs_fingerprint="",
            acp_session_id="acp-r6-fb",
            prompt_fingerprint="",
            mcp_fingerprint="",
            reported_mode="default",
            applied_mode="default",
            review_tools=frozenset(),
        )
        with pytest.raises(AgyAcpError):
            session_proc.prompt(_make_review_agent(Agent()), proc, "hello")
        assert mem_in.writes == []
    finally:
        fb_client.close()

    class _NoAttrClient:
        update_rx_seq = 0

        def register_queue(self, _q: Any):
            return None

        def set_turn_cancel_event(self, _e: Any) -> None:
            pass

        def send_request(self, *_a: Any, **_kw: Any):
            raise AssertionError("send_request must not be called")

        def fail_unclaimed(self, *_a: Any, **_kw: Any) -> None:
            pass

    proc_noattr = session_proc.Proc(
        popen=None,
        client=_NoAttrClient(),
        cwd="/tmp",
        dirs_fingerprint="",
        acp_session_id="acp-r6-noattr",
        prompt_fingerprint="",
        mcp_fingerprint="",
        reported_mode="default",
        applied_mode="default",
        review_tools=frozenset(),
    )
    with pytest.raises(AgyAcpError):
        session_proc.prompt(_make_review_agent(Agent()), proc_noattr, "hello")

    # 3) _send_prompt_request refuses to strip require_update_seq from incompatible callable.
    class _IncompatibleSend:
        def send_request(self, method: str, params: dict[str, Any]) -> int:
            raise AssertionError("must not strip require_update_seq")

    with pytest.raises(AgyAcpError):
        session_proc._send_prompt_request(
            _IncompatibleSend(),
            {"sessionId": "s", "prompt": []},
            require_update_seq=0,
        )


def test_r6_stale_model_reply_does_not_corrupt_family_or_effort() -> None:
    proc = session_proc.Proc(
        popen=None,
        client=None,
        cwd="/tmp",
        dirs_fingerprint="",
        acp_session_id="acp-r6-n1",
        prompt_fingerprint="",
        mcp_fingerprint="",
    )
    # seq=1: initial family gemini-4-helium with high
    session_proc._capture_session_config(
        proc,
        {
            "models": {"currentModelId": "gemini-4-helium-high"},
            "configOptions": [
                {"id": "model", "currentValue": "gemini-4-helium"},
                {
                    "id": "thought_level",
                    "currentValue": "high",
                    "options": [{"value": "medium"}, {"value": "high"}],
                },
            ],
        },
        rx_seq=1,
    )
    # seq=3: newer model-only update confirming gemini-4-helium (model_state_seq=3, thought_state_seq=1)
    session_proc._capture_session_config(
        proc,
        {"configOptions": [{"id": "model", "currentValue": "gemini-4-helium"}]},
        rx_seq=3,
    )
    # Stale reply_seq=2 carrying gemini-4-neon + thought_levels + low MUST NOT overwrite family/ladder/effort.
    session_proc._capture_session_config(
        proc,
        {
            "models": {"currentModelId": "gemini-4-neon-low"},
            "configOptions": [
                {"id": "model", "currentValue": "gemini-4-neon"},
                {
                    "id": "thought_level",
                    "currentValue": "low",
                    "options": [{"value": "low"}, {"value": "high"}],
                },
            ],
        },
        rx_seq=2,
    )
    assert proc.reported_model_family == "gemini-4-helium"
    assert proc.reported_model_id == "gemini-4-helium"
    assert proc.advertised_thought_levels == ("medium", "high")
    assert proc.reported_thought_level == "high"
    assert proc.model_state_seq == 3
    assert proc.thought_state_seq == 1

    # Genuine effort-only update (no has_model, no family) still applies without touching family.
    session_proc._capture_session_config(
        proc,
        {"configOptions": [{"id": "thought_level", "currentValue": "medium"}]},
        rx_seq=4,
    )
    assert proc.reported_model_family == "gemini-4-helium"
    assert proc.reported_thought_level == "medium"
    assert proc.thought_state_seq == 4
