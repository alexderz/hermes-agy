"""Regression tests for the Codex round-2 revise findings."""

from __future__ import annotations

import json
import queue
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import session_proc
from acp_client import AcpClient, AcpRpcError
from fakes import StdioPeer
from fakes_proc import Agent, boot
from session_config import ACP_MODES


_SPACE_SECRET = "opaque attach\nsecret 91ab"


class _Rpc:
    def __init__(self, result: dict | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.result = {} if result is None else result

    def request(self, method: str, params: dict, timeout: float) -> dict:
        del timeout
        self.calls.append((method, dict(params)))
        return dict(self.result)

    def initialize_params(self) -> dict:
        return {"protocolVersion": 1}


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


class _GateQueue(queue.Queue):
    """Block the first ``put_nowait`` so a test can observe the held lock."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self._hold = True

    def put_nowait(self, item: Any) -> None:
        if self._hold:
            self._hold = False
            self.entered.set()
            assert self.release.wait(timeout=3)
        super().put_nowait(item)


def _swap_during_blocked_put(client: AcpClient, deliver) -> tuple[_GateQueue, queue.Queue, Any]:
    old = _GateQueue()
    client.register_queue(old)
    worker = threading.Thread(target=deliver)
    worker.start()
    assert old.entered.wait(timeout=2)
    assert client._lock.acquire(blocking=False) is False
    new_q: queue.Queue = queue.Queue()
    swapped: list[queue.Queue | None] = []
    swapper = threading.Thread(target=lambda: swapped.append(client.register_queue(new_q)))
    swapper.start()
    old.release.set()
    worker.join(timeout=3)
    swapper.join(timeout=3)
    assert not worker.is_alive()
    assert not swapper.is_alive()
    assert swapped == [old]
    item = old.get_nowait()
    assert old.empty()
    return old, new_q, item


def test_register_queue_swap_cannot_strand_inflight_events() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    try:
        def _deliver_update() -> None:
            client._on_message(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "update": {"sessionUpdate": "session_info_update", "title": "race"}
                    },
                }
            )

        old, new_q, item = _swap_during_blocked_put(client, _deliver_update)
        assert item[0] == "update"
        assert new_q.empty()
        client._on_message(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "session_info_update", "title": "next"}},
            }
        )
        assert new_q.get(timeout=1)[0] == "update"
        assert old.empty()

        def _deliver_permission() -> None:
            client._on_server_request(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "session/request_permission",
                    "params": {"toolCall": {"name": "shell"}},
                }
            )

        old, perm_new, perm = _swap_during_blocked_put(client, _deliver_permission)
        assert perm[0] == "permission"
        assert perm[1] == 9
        assert perm_new.empty()
        client._on_server_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "session/request_permission",
                "params": {"toolCall": {"name": "shell"}},
            }
        )
        follow = perm_new.get(timeout=1)
        assert follow[0] == "permission"
        assert follow[1] == 10
        assert old.empty()
    finally:
        client.close()
        peer.close()


def test_idle_handler_runs_outside_the_delivery_lock() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    seen: list[str] = []

    def _handler(kind: str, payload: dict) -> None:
        del payload
        assert client._lock.acquire(blocking=False) is True
        client._lock.release()
        seen.append(kind)

    client.set_idle_handler(_handler)
    client.register_queue(None)
    try:
        client._on_message(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "session_info_update", "title": "idle"}},
            }
        )
        client._on_server_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/request_permission",
                "params": {"toolCall": {"name": "shell"}},
            }
        )
        raw = peer.queue.get(timeout=2)
        assert isinstance(raw, str)
        cancel = json.loads(raw)
        assert cancel["id"] == 3
        assert cancel["result"] == {"outcome": {"outcome": "cancelled"}}
        assert seen == ["update", "permission"]
    finally:
        client.close()
        peer.close()


def test_cold_compact_aborts_without_prompt_when_safe_mode_fails(
    monkeypatch, tmp_path: Path
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    prompted: list[str] = []

    def _prompt(*_args: Any, **_kwargs: Any) -> dict:
        prompted.append("sent")
        return {"stop_reason": "end_turn"}

    monkeypatch.setattr(session_proc, "_ephemeral_prompt", _prompt)

    class _ModeClient(_Rpc):
        def __init__(self, mode_result: Any) -> None:
            super().__init__()
            self.mode_result = mode_result

        def request(self, method: str, params: dict, timeout: float) -> dict:
            del timeout
            self.calls.append((method, dict(params)))
            if method == "session/set_config_option":
                if isinstance(self.mode_result, Exception):
                    raise self.mode_result
                return dict(self.mode_result)
            if method in {"session/resume", "session/load"}:
                return {"sessionId": "acp-unsafe", "modes": {"currentModeId": "auto"}}
            return {"agentInfo": {"version": "1"}}

    def _run(client: _ModeClient) -> dict:
        proc = _proc(client=client, cwd=str(work), acp_session_id="")

        @contextmanager
        def _fake(_cwd: str):
            yield proc

        monkeypatch.setattr(session_proc, "_ephemeral_proc", _fake)
        return session_proc._cold_compact(
            {"acp_session_id": "acp-unsafe", "cwd": str(work)},
            "/compact",
            cwd=str(work),
            timeout=2,
            agent=Agent(),
        )

    unsafe = _ModeClient({"modes": {"currentModeId": "auto"}})
    outcome = _run(unsafe)
    assert outcome["compacted"] is False
    assert outcome["aborted"] is True
    assert outcome["error"] == "unsafe_mode"
    assert outcome["headline"] == ""
    assert outcome["note"] == ""
    assert prompted == []
    assert not any(method == "session/prompt" for method, _params in unsafe.calls)
    assert any(
        method == "session/set_config_option" and params.get("configId") == "mode"
        for method, params in unsafe.calls
    )

    refused = _ModeClient(AcpRpcError("session/set_config_option", -32601, "unsupported"))
    outcome = _run(refused)
    assert outcome["compacted"] is False
    assert outcome["aborted"] is True
    assert outcome["error"] == "unsafe_mode"
    assert prompted == []
    assert not any(method == "session/prompt" for method, _params in refused.calls)


def test_non_string_current_mode_update_invalidates_applied_mode() -> None:
    proc = _proc()
    for bad in (None, 123, {"id": "plan"}, "auto", "accept-edits"):
        proc.applied_mode = "default"
        proc.reported_mode = "default"
        session_proc._apply_live_update(
            proc,
            {"update": {"sessionUpdate": "current_mode_update", "currentModeId": bad}},
        )
        assert proc.applied_mode is None
        assert proc.reported_mode not in ACP_MODES


def test_ordinary_start_cancels_permission_and_keeps_startup_updates(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(session_proc, "SET_MODEL_TIMEOUT", 4.0)
    world = boot(monkeypatch, tmp_path, session_id="sess-start-gate")
    world.write(
        {
            "session_id": "acp-start-gate",
            "startup_permission": {
                "methods": ["session/set_config_option"],
                "id": 61,
                "permission": {
                    "id": 61,
                    "toolCall": {"name": "shell", "kind": "execute"},
                },
                "updates": [
                    {
                        "sessionUpdate": "available_commands_update",
                        "availableCommands": [
                            {"name": "goal", "description": "Set a goal"}
                        ],
                    },
                    {
                        "sessionUpdate": "config_option_update",
                        "configOptions": [{"id": "mode", "currentValue": "plan"}],
                    },
                ],
            },
        }
    )
    started = time.monotonic()
    try:
        ensured = session_proc.ensure(world.agent)
        elapsed = time.monotonic() - started
        assert elapsed < 4
        report = world.report()
        results = report.get("permission_results") or []
        assert results
        assert results[0]["id"] == 61
        assert results[0]["result"] == {"outcome": {"outcome": "cancelled"}}
        names = [item.get("name") for item in ensured.proc.available_commands]
        assert "goal" in names
        assert ensured.proc.reported_mode == "plan"
        assert ensured.proc.applied_mode == "plan"
    finally:
        session_proc.close_all()


def test_sanitize_commands_scrubs_spaced_secret_before_normalization(monkeypatch) -> None:
    secret = _SPACE_SECRET
    collapsed = " ".join(secret.split())
    proc = _proc(attachment={"entries": []})
    monkeypatch.setattr(session_proc, "attachment_secrets", lambda _att: (secret,))
    secrets = session_proc._attachment_extra_secrets(proc)
    prefix = "n" * 70
    cleaned = session_proc._sanitize_commands(
        [
            {
                "name": prefix + secret,
                "description": "keep " + secret + " tail\n" + ("d" * 300),
            }
        ],
        extra_secrets=secrets,
    )
    assert len(cleaned) == 1
    blob = cleaned[0]["name"] + " " + cleaned[0]["description"]
    assert secret not in blob
    assert collapsed not in blob
    assert "opaque attach" not in blob
    assert "<REDACTED>" in cleaned[0]["name"]
    assert "<REDACTED>" in cleaned[0]["description"]

    session_proc._apply_live_update(
        proc,
        {
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [
                    {"name": "goal", "description": "run " + secret + " now"}
                ],
            }
        },
    )
    assert secret not in proc.available_commands[0]["description"]
    assert collapsed not in proc.available_commands[0]["description"]
    monkeypatch.setattr(session_proc, "_lookup", lambda _agent: proc)
    visible = session_proc.list_commands(Agent())
    assert visible
    assert secret not in visible[0]["description"]
    assert collapsed not in visible[0]["description"]


def test_model_family_change_does_not_keep_the_previous_thought_ladder() -> None:
    proc = _proc()
    proc.reported_model_family = "gemini-test"
    proc.current_family = "gemini-test"
    proc.advertised_thought_levels = ("low", "high")
    proc.advertised_thought_levels_by_family = {"gemini-test": ("low", "high")}
    proc.reported_thought_level = "high"
    session_proc._acknowledge_applied_config(
        proc,
        "model",
        "claude-test",
        {"models": {"currentModelId": "claude-test"}},
    )
    assert proc.reported_model_family == "claude-test"
    assert proc.advertised_thought_levels == ()
    assert session_proc._supported_efforts_for(proc, "claude-test") != ("low", "high")

    proc = _proc()
    proc.reported_model_family = "gemini-test"
    proc.current_family = "gemini-test"
    proc.advertised_thought_levels = ("low", "high")
    proc.advertised_thought_levels_by_family = {"gemini-test": ("low", "high")}
    session_proc._apply_live_update(
        proc,
        {
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [{"id": "model", "currentValue": "claude-test"}],
            }
        },
    )
    assert proc.reported_model_family == "claude-test"
    assert proc.advertised_thought_levels == ()
    assert session_proc._supported_efforts_for(proc, "claude-test") != ("low", "high")


def test_compact_error_rejects_peer_stop_reason_text(monkeypatch) -> None:
    secret = _SPACE_SECRET
    proc = _proc(attachment={"entries": []})
    monkeypatch.setattr(session_proc, "attachment_secrets", lambda _att: (secret,))
    summary = session_proc._compact_summary(
        {
            "stop_reason": "boom " + secret + " tail",
            "error": True,
            "final_response": "reply " + secret,
        },
        proc=proc,
    )
    assert summary["error"] == "compact_failed"
    assert summary["compacted"] is False
    assert summary["aborted"] is True
    for key in ("error", "stop_reason", "headline", "note", "reply_text"):
        assert secret not in str(summary[key])
        assert " ".join(secret.split()) not in str(summary[key])
    known = session_proc._compact_summary({"stop_reason": "refusal", "final_response": "x"})
    assert known["error"] == "refusal"
    assert known["stop_reason"] == "refusal"
