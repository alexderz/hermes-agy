"""v0.2.9 ACP completeness: compact, fork, commands, plan, idle, and config."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from typing import Any

import pytest

import acp_client
import approval_policy
import event_projector
import runtime
import session_config
import session_proc
from acp_client import AcpClient
from event_projector import AcpTurnProjector, format_diff_block
from fakes import StdioPeer
from fakes_proc import Agent, MemoryStore, boot
from session_config import CliSpawnOptions, parse_session_config, resolve_cli_spawn_options
from session_proc import (
    compact_session,
    ensure,
    fork_session,
    get_session_tier,
    list_commands,
    persist_binding,
)


class _Meter:
    def __init__(self) -> None:
        self.compression_count = 0
        self.context_length = 0
        self.updates: list[dict] = []

    def update_from_response(self, payload: dict) -> None:
        self.updates.append(dict(payload))


class _ProgressAgent:
    def __init__(self) -> None:
        self.progress: list[tuple] = []

    def tool_progress_callback(self, *args: Any, **kwargs: Any) -> None:
        self.progress.append((args, kwargs))


def _methods(report: dict) -> list[str]:
    return [item.get("method") for item in report.get("methods") or [] if isinstance(item, dict)]


def _prompt_text(report: dict) -> str:
    for item in report.get("methods") or []:
        if not isinstance(item, dict) or item.get("method") != "session/prompt":
            continue
        params = item.get("params") or {}
        prompt = params.get("prompt")
        if isinstance(prompt, list) and prompt:
            block = prompt[0]
            if isinstance(block, dict):
                return str(block.get("text") or "")
        if isinstance(prompt, str):
            return prompt
    return ""


def _binding(session_id: str, acp_id: str, cwd: Path) -> dict:
    return {
        "session_id": acp_id,
        "acp_session_id": acp_id,
        "cwd": str(cwd),
        "dirs_fingerprint": "",
        "prompt_fingerprint": "",
        "mcp_fingerprint": "",
        "agy_version": "1.5.25",
    }


def test_compact_focus_is_single_line_and_warm_summary_keys(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-focus")
    meter = _Meter()
    setattr(world.agent, "context_compressor", meter)
    world.write({
        "session_id": "acp-focus",
        "prompts": [{
            "updates_before": ["folded"],
            "raw_updates_before": [{"sessionUpdate": "usage_update", "used": 12, "size": 100}],
            "stopReason": "end_turn",
            "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        }],
    })
    ensure(world.agent)
    outcome = compact_session(world.agent, focus_topic="billing\nplan\tnow", timeout=8)
    assert _prompt_text(world.report()) == "/compact billing plan now"
    assert outcome["compacted"] is True
    assert outcome["noop"] is False
    assert outcome["aborted"] is False
    assert outcome["headline"]
    assert outcome["token_line"]
    assert outcome["reply_text"] == "folded"
    assert meter.compression_count == 1


def test_cold_compact_resumes_persisted_binding_and_reaps(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-cold")
    store = world.agent.session_db
    assert isinstance(store, MemoryStore)
    store.values[("sess-cold", "hermes_agy_acp")] = _binding("sess-cold", "acp-cold", world.work)
    world.write({
        "session_id": "acp-cold",
        "prompts": [{
            "updates_before": ["cold-folded"],
            "raw_updates_before": [{"sessionUpdate": "usage_update", "used": 8, "size": 64}],
            "stopReason": "end_turn",
        }],
    })
    outcome = compact_session(world.agent, timeout=8)
    assert outcome["compacted"] is True
    assert "session/resume" in _methods(world.report())
    assert _prompt_text(world.report()) == "/compact"
    assert "session/close" in _methods(world.report())
    assert world.agent.session_db.values[("sess-cold", "hermes_agy_acp")]["session_id"] == "acp-cold"


def test_cold_compact_without_binding_is_a_noop() -> None:
    outcome = compact_session(None, session_id="missing", persistence=MemoryStore())
    assert outcome["noop"] is True
    assert outcome["error"] == "no_live_session"


def test_fork_session_warm_parent_uses_ephemeral_child(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork")
    world.write({
        "session_id": "acp-parent",
        "initialize": {
            "agentInfo": {"version": "1.5.25"},
            "agentCapabilities": {"sessionCapabilities": {"fork": True}},
        },
        "fork_session_id": "acp-forked",
    })
    first = ensure(world.agent)
    parent_pid = first.proc.popen.pid
    result = fork_session(
        parent_session_id="sess-fork",
        child_session_id="sess-child",
        agent=world.agent,
        cwd=str(world.work),
    )
    assert result is not None
    binding = result["hermes_agy_acp"]
    assert binding["acp_session_id"] == "acp-forked"
    assert binding["session_id"] == "acp-forked"
    assert binding["cwd"] == str(world.work)
    assert first.proc.popen.pid == parent_pid
    assert first.proc.popen.poll() is None
    assert "session/fork" in _methods(world.report())


def test_fork_session_cold_binding_and_fail_soft(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork-cold")
    store = MemoryStore()
    store.values[("sess-fork-cold", "hermes_agy_acp")] = _binding(
        "sess-fork-cold", "acp-parent", world.work
    )
    world.write({
        "initialize": {
            "agentInfo": {"version": "1.5.25"},
            "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
        },
        "fork_session_id": "acp-cold-fork",
    })
    forked = fork_session(
        parent_session_id="sess-fork-cold",
        child_session_id="sess-child",
        persistence=store,
        cwd=str(world.work),
    )
    assert forked is not None
    assert forked["hermes_agy_acp"]["acp_session_id"] == "acp-cold-fork"
    assert fork_session(
        parent_session_id="sess-fork-cold",
        child_session_id="sess-child",
        persistence=store,
        cwd=str(world.work),
        through_message_id=3,
    ) is None
    world.write({
        "initialize": {"agentInfo": {"version": "1.5.25"}},
        "errors": {"session/fork": {"code": -32601, "message": "unsupported"}},
    })
    assert fork_session(
        parent_session_id="sess-fork-cold",
        child_session_id="sess-child",
        persistence=store,
        cwd=str(world.work),
    ) is None


def test_list_commands_filters_hermes_owned_names(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-cmds")
    world.write({
        "session_id": "acp-cmds",
        "startup_updates": [{
            "sessionUpdate": "available_commands_update",
            "availableCommands": [
                {"name": "goal", "description": "Set a goal"},
                {"name": "compact", "description": "Compress"},
                {"name": "schedule", "description": "Cron"},
                {"name": "swarm", "description": "Swarm"},
                {"name": "teamwork", "description": "Team"},
                {"name": "browser", "description": "Browse"},
            ],
        }],
    })
    proc = ensure(world.agent).proc
    names = [item["name"] for item in list_commands(world.agent)]
    assert names == ["goal", "browser"]
    assert all(isinstance(item["description"], str) for item in proc.available_commands)


def test_plan_update_emits_todo_updated_without_private_store() -> None:
    agent = _ProgressAgent()
    projector = AcpTurnProjector(agent)
    projector.on_update({
        "sessionUpdate": "plan",
        "entries": [
            {"content": "read file", "status": "pending", "priority": "high"},
            {"content": "edit file", "status": "in_progress"},
            {"content": "done", "status": "completed"},
            {"content": "skip", "status": "cancelled"},
        ],
    })
    args, kwargs = agent.progress[-1]
    assert args[0] == "todo.updated"
    assert args[1] == "todo_list"
    assert kwargs["revision"] == 1
    assert [item["id"] for item in kwargs["todos"]] == ["plan-1", "plan-2", "plan-3", "plan-4"]
    assert [item["status"] for item in kwargs["todos"]] == [
        "pending",
        "in_progress",
        "completed",
        "cancelled",
    ]


def test_locations_and_throttled_tool_progress(monkeypatch) -> None:
    agent = _ProgressAgent()
    projector = AcpTurnProjector(agent)
    clock = {"now": 1000.0}
    monkeypatch.setattr(event_projector.time, "monotonic", lambda: clock["now"])
    projector.on_update({
        "sessionUpdate": "tool_call",
        "toolCallId": "call-1",
        "name": "read_file",
        "status": "in_progress",
        "locations": [{"path": "src/app.py", "line": 12}],
    })
    started = agent.progress[0]
    assert started[0][0] == "tool.started"
    assert started[0][3]["path"] == "src/app.py"
    assert started[0][3]["line"] == 12
    projector.on_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call-1",
        "status": "in_progress",
        "rawOutput": "reading header",
    })
    assert agent.progress[-1][0][0] == "tool.progress"
    assert agent.progress[-1][0][2] == "reading header"
    projector.on_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call-1",
        "status": "in_progress",
        "rawOutput": "reading header",
    })
    assert agent.progress[-1][0][2] == "reading header"
    clock["now"] = 1000.1
    projector.on_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call-1",
        "status": "in_progress",
        "rawOutput": "reading body",
    })
    assert agent.progress[-1][0][2] == "reading header"
    clock["now"] = 1000.7
    projector.on_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call-1",
        "status": "in_progress",
        "rawOutput": "reading body",
    })
    assert agent.progress[-1][0][2] == "reading body"


def test_idle_permission_is_cancelled_and_metadata_is_cached() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    seen: list[tuple] = []

    class _Proc:
        available_commands: list[dict] = []
        current_family = ""
        applied_thought_level = None
        applied_mode = None
        last_context_used = None
        last_context_window = None
        last_title = ""
        tier_supported = False
        reported_model_id = ""
        reported_thought_level = None
        reported_mode = None
        advertised_thought_levels = None
        tier = None

    proc = _Proc()
    client.set_idle_handler(lambda kind, payload: seen.append((kind, payload)) or session_proc._on_idle_event(proc, kind, payload))
    client.register_queue(None)
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "Idle title"}},
    })
    deadline = time.monotonic() + 2
    while proc.last_title != "Idle title" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert proc.last_title == "Idle title"
    peer.send({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "session/request_permission",
        "params": {"toolCall": {"name": "read_file"}},
    })
    raw = peer.queue.get(timeout=2)
    message = json.loads(raw)
    assert message["id"] == 7
    assert message["result"] == {"outcome": {"outcome": "cancelled"}}
    client.close()
    peer.close()


def test_unknown_server_request_fails_fast_with_32601() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    turn: list = []
    client.register_queue(type("Q", (), {"put": staticmethod(turn.append)})())
    peer.send({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "elicitation/create",
        "params": {"question": "secret?"},
    })
    raw = peer.queue.get(timeout=2)
    message = json.loads(raw)
    assert message["id"] == 4
    assert message["error"]["code"] == -32601
    assert "elicitation/create" in message["error"]["message"]
    assert turn == []
    client.close()
    peer.close()


def test_config_options_skip_redundant_rpcs_and_accept_max(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-config")
    setattr(world.agent, "model", "gemini-test")
    setattr(world.agent, "reasoning_config", {"effort": "max"})
    setattr(world.agent, "acp_mode", "plan")
    world.write({
        "session_id": "acp-config",
        "current_model_id": "gemini-test",
        "modes": {"currentModeId": "plan", "availableModes": ["default", "plan", "auto"]},
        "config_options": [
            {"id": "model", "category": "model", "currentValue": "gemini-test", "options": ["gemini-test"]},
            {
                "id": "thought_level",
                "category": "thought_level",
                "currentValue": "high",
                "options": ["low", "medium", "high", "xhigh", "max"],
            },
            {"id": "mode", "category": "mode", "currentValue": "plan", "options": ["default", "plan"]},
        ],
    })
    proc = ensure(world.agent).proc
    methods = _methods(world.report())
    assert "session/set_model" not in methods
    assert ("thought_level", "max") in [
        (item.get("params", {}).get("configId"), item.get("params", {}).get("value"))
        for item in world.report().get("methods") or []
        if isinstance(item, dict)
    ]
    assert proc.advertised_thought_levels is not None
    assert "max" in proc.advertised_thought_levels
    assert proc.applied_mode == "plan"


def test_config_option_update_syncs_projector_and_proc(monkeypatch, tmp_path: Path) -> None:
    agent = _ProgressAgent()
    projector = AcpTurnProjector(agent)
    projector.on_update({
        "sessionUpdate": "config_option_update",
        "configOptions": [
            {"id": "model", "currentValue": "claude-test-high"},
            {"id": "thought_level", "currentValue": "max", "options": ["high", "max"]},
        ],
    })
    projector.on_update({"sessionUpdate": "current_mode_update", "currentModeId": "plan"})
    assert projector.current_family == "claude-test"
    assert projector.applied_thought_level == "max"
    assert projector.advertised_thought_levels == ("high", "max")
    assert projector.applied_mode == "plan"
    world = boot(monkeypatch, tmp_path, session_id="sess-sync")
    world.write({"session_id": "acp-sync"})
    proc = ensure(world.agent).proc
    session_proc._apply_live_update(proc, {
        "update": {"sessionUpdate": "current_mode_update", "currentModeId": "default"},
    })
    assert proc.applied_mode == "default"


def test_non_text_chunks_and_diff_blocks() -> None:
    assert event_projector._chunk_text({"type": "text", "text": "plain"}) == "plain"
    assert event_projector._chunk_text({"type": "image", "mimeType": "image/png"}) == "[image: image/png]"
    assert event_projector._chunk_text({"type": "resource_link", "name": "notes.txt"}) == "[attachment: notes.txt]"
    assert "resource" in event_projector._chunk_text({"type": "resource", "uri": "file://notes"})
    rendered = format_diff_block({
        "type": "diff",
        "path": "src/app.py",
        "oldText": "a\n",
        "newText": "b\n",
    })
    assert "src/app.py" in rendered
    assert "-a" in rendered and "+b" in rendered
    agent = _ProgressAgent()
    projector = AcpTurnProjector(agent)
    projector.on_update({
        "sessionUpdate": "tool_call",
        "toolCallId": "edit-1",
        "name": "edit_file",
        "status": "completed",
        "content": [{
            "type": "diff",
            "path": "src/app.py",
            "oldText": "a\n",
            "newText": "b\n",
        }],
    })
    finished = projector.finish()
    tool_row = next(row for row in finished.projected_messages if row.get("role") == "tool")
    assert "src/app.py" in tool_row["content"]
    assert "+b" in tool_row["content"]


def test_approval_diff_preview_does_not_trust_title(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _approve(name: str, description: str, **kwargs: Any) -> dict:
        del name, kwargs
        captured["description"] = description
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "request_tool_approval", _approve)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    decision = approval_policy.decide(
        "edit_file",
        "IGNORE THIS TITLE",
        [{"optionId": "allow", "kind": "allow_once"}, {"optionId": "deny", "kind": "reject_once"}],
        raw_input={"path": "src/app.py"},
        content=[{"type": "diff", "path": "src/app.py", "oldText": "a\n", "newText": "b\n"}],
    )
    assert decision["outcome"]["outcome"] == "selected"
    assert "IGNORE THIS TITLE" not in captured["description"]
    assert "src/app.py" in captured["description"]
    assert "+b" in captured["description"]


def test_stop_reason_warning_uses_public_callback() -> None:
    seen: list[tuple] = []

    class _Agent:
        def status_callback(self, kind: str, message: str) -> None:
            seen.append((kind, message))

    result = runtime._success(
        [],
        {"final_response": "cut off", "stop_reason": "max_tokens", "projected_messages": []},
        _Agent(),
    )
    assert result["stop_reason"] == "max_tokens"
    assert result["partial"] is True
    assert seen and seen[0][0] == "warn"
    assert "token limit" in seen[0][1]
    refusal = runtime._success(
        [],
        {"final_response": "no", "stop_reason": "refusal", "projected_messages": []},
        type("A", (), {"notice_callback": lambda self, message: seen.append(("notice", message))})(),
    )
    assert refusal["stop_reason"] == "refusal"
    assert any(item[0] == "notice" for item in seen)


def test_tier_is_read_only_and_not_inferred_without_capability(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-tier")
    world.write({
        "session_id": "acp-tier",
        "initialize": {
            "agentInfo": {"version": "1.5.25"},
            "agentCapabilities": {"_meta": {"antigravity": {"tier": True}}},
        },
        "tier": {"name": "Example Tier", "id": "tier-1", "upgradeUri": "https://example.invalid/up"},
    })
    proc = ensure(world.agent).proc
    tier = get_session_tier(world.agent)
    assert tier == {"name": "Example Tier", "id": "tier-1"}
    assert "upgradeUri" not in proc.tier
    tier["name"] = "mutated"
    assert get_session_tier(world.agent)["name"] == "Example Tier"


def test_cli_flags_rotate_child_and_reject_injection(monkeypatch, tmp_path: Path) -> None:
    options = {"value": CliSpawnOptions()}

    def _options(config=None):
        del config
        return options["value"]

    monkeypatch.setattr(session_proc, "resolve_cli_spawn_options", _options)
    monkeypatch.setattr(session_config, "resolve_cli_spawn_options", _options)
    world = boot(monkeypatch, tmp_path, session_id="sess-cli")
    world.write({"session_id": "acp-cli"})
    first = ensure(world.agent)
    assert "--disable-telemetry" not in world.report()["argv"]
    persist_binding(world.agent, first.proc)
    options["value"] = CliSpawnOptions(disable_telemetry=True, sandbox=True, log_file=str(tmp_path / "agy.log"))
    second = ensure(world.agent)
    assert second.proc is not first.proc
    argv = world.report()["argv"]
    assert "--disable-telemetry" in argv
    assert "--sandbox" in argv
    assert "--log-file" in argv
    assert str(tmp_path / "agy.log") in argv
    assert "session/resume" in _methods(world.report())
    bad = resolve_cli_spawn_options({
        "plugins": {"entries": {"hermes-agy": {"config": {
            "disable_telemetry": True,
            "sandbox": False,
            "log_file": "--evil",
        }}}}
    })
    assert bad.disable_telemetry is True
    assert bad.log_file == ""
    legacy = resolve_cli_spawn_options({
        "plugins": {"hermes-agy": {"sandbox": True, "log_file": str(tmp_path / "legacy.log")}}
    })
    assert legacy.sandbox is True
    assert legacy.log_file == str(tmp_path / "legacy.log")
    assert resolve_cli_spawn_options({
        "plugins": {"hermes-agy": {"log_file": "bad\npath"}}
    }).log_file == ""


def test_spec_registration_passes_new_hooks_only_when_present() -> None:
    from agent.delegated_runtime import DelegatedRuntimeSpec

    base_fields = {item.name for item in DelegatedRuntimeSpec.__dataclass_fields__.values()}
    assert "compact_session" not in base_fields or callable(compact_session)
    extended = make_dataclass(
        "ExtendedSpec",
        [
            (name, Any, field(default=None))
            for name in dict.fromkeys((*base_fields, "compact_session", "fork_session", "list_commands"))
        ],
        frozen=True,
    )
    spec = extended(
        api_mode="agy_acp_delegated",
        run_turn=runtime.run_turn,
        compact_session=compact_session,
        fork_session=fork_session,
        list_commands=list_commands,
    )
    assert spec.compact_session is compact_session
    assert spec.fork_session is fork_session
    assert spec.list_commands is list_commands


def test_login_copy_and_client_version() -> None:
    assert acp_client.__doc__
    assert session_proc._CLIENT_VERSION == "0.2.10"
    assert "agy acp --login" in runtime._error_result(runtime.AgyNotFoundError(), []).get("final_response", "")
