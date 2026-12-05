"""Regression tests for the Codex round-1 revise findings."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import approval_policy
import event_projector
import session_proc
from acp_client import AcpClient
from event_projector import AcpTurnProjector
from fakes import StdioPeer
from fakes_proc import Agent, MemoryStore, boot
from session_config import ACP_MODES, parse_session_config


_PATTERN_SECRET = "hf_" + ("a" * 20)
_EXACT_SECRET = "opaque-attach-91ab"


class _Rpc:
    def __init__(self, result: dict | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.result = {} if result is None else result

    def request(self, method: str, params: dict, timeout: float) -> dict:
        del timeout
        self.calls.append((method, dict(params)))
        return dict(self.result)


class _Live:
    pid = 4242

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return 0


def _proc(**kwargs: Any) -> session_proc.Proc:
    client = kwargs.pop("client", _Rpc())
    return session_proc.Proc(
        popen=kwargs.pop("popen", _Live()),
        client=client,
        cwd=kwargs.pop("cwd", "/tmp"),
        dirs_fingerprint=kwargs.pop("dirs_fingerprint", "fp"),
        acp_session_id=kwargs.pop("acp_session_id", "acp-1"),
        **kwargs,
    )


def _config_values(calls: list[tuple[str, dict]], config_id: str) -> list[str]:
    return [
        str(params.get("value"))
        for method, params in calls
        if method == "session/set_config_option" and params.get("configId") == config_id
    ]


def _methods(report: dict) -> list[str]:
    return [
        str(item.get("method"))
        for item in report.get("methods") or []
        if isinstance(item, dict)
    ]


def test_reported_mode_switch_back_is_not_suppressed_when_response_omits_config() -> None:
    client = _Rpc()
    proc = _proc(client=client)
    proc.reported_mode = "default"
    proc.applied_mode = "default"
    agent = Agent()
    agent.acp_mode = "plan"
    session_proc._apply_session_mode(agent, proc)
    assert proc.reported_mode == "plan"
    assert proc.applied_mode == "plan"
    agent.acp_mode = "default"
    session_proc._apply_session_mode(agent, proc)
    assert _config_values(client.calls, "mode") == ["plan", "default"]
    assert proc.reported_mode == "default"


def test_reported_thought_and_model_switch_back_send_a_second_rpc() -> None:
    client = _Rpc()
    proc = _proc(client=client)
    proc.reported_thought_level = "low"
    proc.applied_thought_level = "low"
    assert session_proc._set_config_option(proc, "thought_level", "high") is True
    assert proc.reported_thought_level == "high"
    assert session_proc._thought_already_current(proc, "low") is False
    assert session_proc._set_config_option(proc, "thought_level", "low") is True
    assert _config_values(client.calls, "thought_level") == ["high", "low"]

    proc.reported_model_id = "gemini-test"
    proc.current_family = "gemini-test"
    proc.reported_model_family = "gemini-test"
    agent = Agent()
    session_proc._select_model(agent, proc, "claude-test")
    assert proc.reported_model_id != "gemini-test"
    session_proc._select_model(agent, proc, "gemini-test")
    model_ids = [
        params.get("modelId")
        for method, params in client.calls
        if method == "session/set_model"
    ]
    assert model_ids == ["claude-test", "gemini-test"]


def test_unsafe_reported_mode_invalidates_applied_mode_and_is_reapplied() -> None:
    parsed = parse_session_config({"modes": {"currentModeId": "auto"}})
    assert parsed.mode_present is True
    assert parsed.mode_unsafe is True
    assert parsed.has_mode is False
    assert parsed.raw_mode == "auto"
    absent = parse_session_config({"models": {"currentModelId": "gemini-test"}})
    assert absent.mode_present is False
    assert absent.mode_unsafe is False

    client = _Rpc()
    proc = _proc(client=client)
    proc.applied_mode = "default"
    proc.reported_mode = "default"
    session_proc._capture_session_config(proc, {"modes": {"currentModeId": "accept-edits"}})
    assert proc.reported_mode == "accept-edits"
    assert proc.applied_mode is None
    session_proc._apply_live_update(
        proc,
        {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "auto"}},
    )
    assert proc.reported_mode == "auto"
    assert proc.applied_mode is None
    agent = Agent()
    session_proc._apply_session_mode(agent, proc)
    assert _config_values(client.calls, "mode") == ["default"]
    assert proc.applied_mode == "default"
    assert proc.applied_mode in ACP_MODES


def test_cold_compact_establishes_safe_mode_before_prompt(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-cold-mode")
    store = world.agent.session_db
    assert isinstance(store, MemoryStore)
    store.values[("sess-cold-mode", "hermes_agy_acp")] = {
        "session_id": "acp-cold-mode",
        "acp_session_id": "acp-cold-mode",
        "cwd": str(world.work),
        "dirs_fingerprint": "",
        "prompt_fingerprint": "",
        "mcp_fingerprint": "",
    }
    world.write({
        "session_id": "acp-cold-mode",
        "modes": {"currentModeId": "auto"},
        "prompts": [{"updates_before": ["folded"], "stopReason": "end_turn"}],
    })
    outcome = session_proc.compact_session(world.agent, timeout=8)
    assert outcome["compacted"] is True
    methods = world.report().get("methods") or []
    names = [item.get("method") for item in methods if isinstance(item, dict)]
    resume_at = names.index("session/resume")
    prompt_at = names.index("session/prompt")
    mode_calls = [
        item
        for item in methods
        if isinstance(item, dict)
        and item.get("method") == "session/set_config_option"
        and (item.get("params") or {}).get("configId") == "mode"
    ]
    assert mode_calls
    mode_at = names.index("session/set_config_option")
    assert resume_at < mode_at < prompt_at
    assert mode_calls[0]["params"]["value"] in ACP_MODES


def test_ephemeral_prompt_cancels_permission_before_prompt_finishes(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-cold-perm")
    store = world.agent.session_db
    assert isinstance(store, MemoryStore)
    store.values[("sess-cold-perm", "hermes_agy_acp")] = {
        "session_id": "acp-perm",
        "acp_session_id": "acp-perm",
        "cwd": str(world.work),
    }
    world.write({
        "session_id": "acp-perm",
        "prompts": [{
            "permission": {"id": 42, "toolCall": {"name": "shell", "kind": "execute"}},
            "updates_after": ["after-cancel"],
            "stopReason": "end_turn",
        }],
    })
    started = time.monotonic()
    outcome = session_proc.compact_session(world.agent, timeout=8)
    assert time.monotonic() - started < 7
    assert outcome["compacted"] is True
    results = world.report().get("permission_results") or []
    assert results
    assert results[0]["id"] == 42
    assert results[0]["result"] == {"outcome": {"outcome": "cancelled"}}


def test_startup_idle_handler_cancels_permission_without_blocking_request() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    proc = _proc(client=client, acp_session_id="")
    client.set_idle_handler(lambda kind, payload: session_proc._on_ephemeral_idle(proc, kind, payload))
    client.register_queue(None)

    def _drive() -> None:
        raw = peer.queue.get(timeout=2)
        message = json.loads(raw)
        peer.send({
            "jsonrpc": "2.0",
            "id": 77,
            "method": "session/request_permission",
            "params": {"toolCall": {"name": "shell"}},
        })
        cancel = json.loads(peer.queue.get(timeout=2))
        assert cancel["id"] == 77
        assert cancel["result"] == {"outcome": {"outcome": "cancelled"}}
        peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {"agentInfo": {"version": "1"}}})

    threading.Thread(target=_drive, daemon=True).start()
    try:
        result = client.request("initialize", client.initialize_params(), 3)
        assert result["agentInfo"]["version"] == "1"
    finally:
        client.close()
        peer.close()


def test_reader_reply_is_off_the_read_loop_and_close_does_not_hang() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    started = threading.Event()
    release = threading.Event()
    writers: list[str] = []
    original = client._dispatch_write_message

    def _blocking_write(message: dict, **kwargs: Any) -> bool:
        writers.append(threading.current_thread().name)
        started.set()
        release.wait(timeout=5)
        return original(message, **kwargs)

    client._dispatch_write_message = _blocking_write  # type: ignore[method-assign]
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    peer.send({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "elicitation/create",
        "params": {},
    })
    assert started.wait(timeout=2)
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "still-reading"}},
    })
    event = turn.get(timeout=1)
    assert event[0] == "update"
    assert "agy-acp-read" not in writers
    assert any(name.startswith("agy-acp-reply") for name in writers)
    began = time.monotonic()
    release.set()
    client.close()
    assert time.monotonic() - began < 3.5
    peer.close()


def test_close_returns_while_a_reader_reply_is_still_blocked() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    started = threading.Event()
    release = threading.Event()

    def _block(message: dict, **kwargs: Any) -> bool:
        del message, kwargs
        started.set()
        release.wait(timeout=8)
        return False

    client._dispatch_write_message = _block  # type: ignore[method-assign]
    peer.send({"jsonrpc": "2.0", "id": 9, "method": "unknown/method", "params": {}})
    assert started.wait(timeout=2)
    began = time.monotonic()
    client.close()
    elapsed = time.monotonic() - began
    release.set()
    peer.close()
    assert elapsed < 3.5


def test_compact_reply_is_scrubbed_without_an_attachment(monkeypatch) -> None:
    secret = _PATTERN_SECRET
    outcome = session_proc._compact_summary(
        {"final_response": f"folded {secret} tail", "stop_reason": "end_turn"},
        proc=None,
    )
    assert secret not in outcome["reply_text"]
    assert secret not in outcome["headline"]
    assert outcome["compacted"] is True

    proc = _proc(attachment={"entries": []})
    monkeypatch.setattr(session_proc, "attachment_secrets", lambda _att: (_EXACT_SECRET,))
    exact = session_proc._compact_summary(
        {
            "final_response": f"keep {_EXACT_SECRET} here",
            "stop_reason": "end_turn",
        },
        proc=proc,
    )
    assert _EXACT_SECRET not in exact["reply_text"]
    assert _EXACT_SECRET not in exact["headline"]
    assert _EXACT_SECRET not in exact["note"]


def test_presentation_sinks_scrub_before_truncation() -> None:
    secret = _EXACT_SECRET + "-crossed-limit"
    agent = type("A", (), {"progress": []})()

    class _Agent:
        def __init__(self) -> None:
            self.progress: list[tuple] = []

        def tool_progress_callback(self, *args: Any, **kwargs: Any) -> None:
            self.progress.append((args, kwargs))

    host = _Agent()
    projector = AcpTurnProjector(host, extra_secrets=(secret,))
    long_priority = ("p" * 40) + secret
    projector.on_update({
        "sessionUpdate": "plan",
        "entries": [{
            "content": f"step {secret}",
            "priority": long_priority,
            "status": "pending",
        }],
    })
    todos = host.progress[-1][1]["todos"]
    assert secret not in todos[0]["content"]
    assert secret not in todos[0].get("priority", "")
    assert "p" * 40 not in todos[0].get("priority", "") or secret not in todos[0]["priority"]

    path = ("d" * 200) + secret
    projector.on_update({
        "sessionUpdate": "tool_call",
        "toolCallId": "loc-1",
        "name": "read_file",
        "status": "in_progress",
        "locations": [{"path": path, "line": 3}],
    })
    started = next(item for item in host.progress if item[0][0] == "tool.started")
    shown = started[0][3]["path"]
    assert secret not in shown
    progress = ("n" * 150) + secret + " tail"
    projector.on_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "loc-1",
        "status": "in_progress",
        "rawOutput": progress,
    })
    snippets = [item for item in host.progress if item[0][0] == "tool.progress"]
    assert snippets
    assert secret not in snippets[-1][0][2]


def test_diff_preview_scrubs_exact_secret_before_truncation(monkeypatch) -> None:
    secret = _EXACT_SECRET
    captured: dict[str, str] = {}

    def _approve(name: str, description: str, **kwargs: Any) -> dict:
        del name, kwargs
        captured["description"] = description
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "request_tool_approval", _approve)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    old = "a\n" + secret + ("\n" * 80)
    approval_policy.decide(
        "edit_file",
        "",
        [{"optionId": "allow", "kind": "allow_once"}, {"optionId": "deny", "kind": "reject_once"}],
        raw_input={"path": "src/app.py"},
        content=[{"type": "diff", "path": f"src/{secret}.py", "oldText": old, "newText": "b\n"}],
        extra_secrets=(secret,),
    )
    assert secret not in captured["description"]


def test_sanitize_commands_drops_the_command_when_redaction_raises(monkeypatch) -> None:
    def _explode(text: str, **kwargs: Any) -> str:
        del text, kwargs
        raise RuntimeError("redactor failed")

    monkeypatch.setattr(session_proc, "redact_sensitive_text", _explode)
    cleaned = session_proc._sanitize_commands([
        {"name": "goal", "description": "Set a goal"},
    ])
    assert cleaned == []


def test_plan_revision_increases_across_projectors() -> None:
    agent = type("Agent", (), {})()
    first = AcpTurnProjector(agent, initial_plan_revision=0)
    first.on_update({"sessionUpdate": "plan", "entries": [{"content": "one", "status": "pending"}]})
    first.on_update({"sessionUpdate": "plan", "entries": [{"content": "two", "status": "pending"}]})
    assert first.plan_revision == 2
    second = AcpTurnProjector(agent, initial_plan_revision=first.plan_revision)
    second.on_update({"sessionUpdate": "plan", "entries": [{"content": "three", "status": "pending"}]})
    assert second.plan_revision == 3


def test_ephemeral_proc_reaps_when_client_setup_fails(monkeypatch) -> None:
    class _Child:
        def __init__(self) -> None:
            self.pid = -1
            self.stdin = None
            self.stdout = None
            self.stderr = None
            self.terminated = False
            self.returncode = None

        def poll(self) -> int | None:
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def kill(self) -> None:
            self.terminated = True
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.terminated = True
            return 0

    child = _Child()
    monkeypatch.setattr(session_proc, "_spawn", lambda *_a, **_k: child)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("client setup failed")

    monkeypatch.setattr(session_proc, "AcpClient", _boom)
    with pytest.raises(RuntimeError, match="client setup failed"):
        with session_proc._ephemeral_proc("/tmp"):
            raise AssertionError("yielded after setup failure")
    assert child.terminated is True


def test_unsuccessful_stop_reasons_are_not_compacted(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-refuse")
    meter = type("Meter", (), {"compression_count": 0, "context_length": 0, "updates": []})()

    def _update(payload: dict) -> None:
        meter.updates.append(payload)

    meter.update_from_response = _update  # type: ignore[attr-defined]
    world.agent.context_compressor = meter
    world.write({
        "session_id": "acp-refuse",
        "prompts": [{"updates_before": ["no"], "stopReason": "refusal"}],
    })
    session_proc.ensure(world.agent)
    outcome = session_proc.compact_session(world.agent, timeout=8)
    assert outcome["compacted"] is False
    assert outcome["aborted"] is True
    assert outcome["stop_reason"] == "refusal"
    assert meter.compression_count == 0
    for reason in ("max_tokens", "max_turn_requests", "cancelled"):
        summary = session_proc._compact_summary({"stop_reason": reason, "final_response": "x"})
        assert summary["compacted"] is False
        assert summary["aborted"] is True


def test_advertised_thought_levels_do_not_cross_families() -> None:
    proc = _proc()
    proc.reported_model_family = "gemini-test"
    proc.advertised_thought_levels = ("low", "high")
    proc.advertised_thought_levels_by_family = {"gemini-test": ("low", "high")}
    assert session_proc._supported_efforts_for(proc, "gemini-test") == ("low", "high")
    other = session_proc._supported_efforts_for(proc, "claude-test")
    assert other != ("low", "high")
    session_proc._acknowledge_applied_config(proc, "model", "claude-test", {})
    assert proc.reported_model_family == "claude-test"
    assert proc.reported_model_id == ""
    assert proc.advertised_thought_levels != ("low", "high")
    assert proc.reported_thought_level is None


def test_idle_to_active_handoff_does_not_drop_the_captured_notification() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    started = threading.Event()
    release = threading.Event()
    seen: list[tuple] = []

    def _handler(kind: str, payload: dict) -> None:
        started.set()
        assert release.wait(timeout=2)
        seen.append((kind, payload))

    client.set_idle_handler(_handler)
    client.register_queue(None)
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "boundary"}},
    })
    assert started.wait(timeout=2)
    new_q: queue.Queue = queue.Queue()
    client.register_queue(new_q)
    release.set()
    deadline = time.monotonic() + 2
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen
    assert seen[0][0] == "update"
    assert new_q.empty()
    client.close()
    peer.close()


def test_register_queue_returns_previous_after_the_swap() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    warn: queue.Queue = queue.Queue()
    client.register_queue(warn)
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "queued"}},
    })
    assert warn.get(timeout=2)[0] == "update"
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "stranded"}},
    })
    deadline = time.monotonic() + 2
    while warn.empty() and time.monotonic() < deadline:
        time.sleep(0.01)
    new_q: queue.Queue = queue.Queue()
    previous = client.register_queue(new_q)
    assert previous is warn
    drained = []
    while True:
        try:
            drained.append(previous.get_nowait())
        except queue.Empty:
            break
    assert drained
    peer.send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"sessionUpdate": "session_info_update", "title": "next"}},
    })
    assert new_q.get(timeout=2)[0] == "update"
    assert previous.empty()
    client.close()
    peer.close()


def test_fork_preserves_fingerprints_only_for_the_same_cwd(monkeypatch, tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    other = tmp_path / "other"
    parent.mkdir()
    other.mkdir()
    world = boot(monkeypatch, tmp_path, session_id="sess-fork-fp")
    world.write({
        "session_id": "acp-parent",
        "initialize": {
            "agentInfo": {"version": "1.5.25"},
            "agentCapabilities": {"sessionCapabilities": {"fork": True}},
        },
        "fork_session_id": "acp-forked",
    })
    ensured = session_proc.ensure(world.agent)
    ensured.proc.cwd = str(parent)
    ensured.proc.dirs_fingerprint = "dirs-fp"
    ensured.proc.prompt_fingerprint = "prompt-fp"
    ensured.proc.mcp_fingerprint = "mcp-fp"
    ensured.proc.cli_fingerprint = "cli-fp"
    same = session_proc.fork_session(
        parent_session_id="sess-fork-fp",
        child_session_id="sess-child",
        agent=world.agent,
        cwd=str(parent),
    )
    assert same is not None
    binding = same["hermes_agy_acp"]
    assert binding["dirs_fingerprint"] == "dirs-fp"
    assert binding["prompt_fingerprint"] == "prompt-fp"
    assert binding["mcp_fingerprint"] == "mcp-fp"
    assert binding["cli_fingerprint"] == "cli-fp"
    moved = session_proc.fork_session(
        parent_session_id="sess-fork-fp",
        child_session_id="sess-child",
        agent=world.agent,
        cwd=str(other),
    )
    assert moved is not None
    cleared = moved["hermes_agy_acp"]
    assert cleared["cwd"] == str(other)
    assert cleared["dirs_fingerprint"] == ""
    assert cleared["prompt_fingerprint"] == ""
    assert cleared["mcp_fingerprint"] == ""
    assert cleared["cli_fingerprint"] == ""
