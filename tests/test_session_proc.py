"""Process owner: spawn, resume, permissions, and reap. The agy child is fake."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import pytest

import mcp_attach
from acp_client import AcpClient
from errors import AcpRejectedError, AgyNotFoundError, AgyPromptTimeoutError, AuthRequiredError
from fakes import StdioPeer
from fakes_proc import PERMISSION_OPTIONS, Agent, McpProbe, MemoryStore, ScopedStore, boot
from project_dirs import dirs_fingerprint
from session_config import HERMES_TOOL_GUIDANCE, prompt_fingerprint
import session_proc
from session_proc import close_session, ensure, has_live, prompt


_ROOT = Path(__file__).resolve().parents[1]


_LEAKY_APPROVAL_ENV = (
    "HERMES_EXEC_ASK",
    "HERMES_GATEWAY_SESSION",
    "HERMES_INTERACTIVE",
    "HERMES_SESSION_PLATFORM",
    "HERMES_SESSION_KEY",
    "HERMES_YOLO_MODE",
)


@pytest.fixture(autouse=True)
def _reap(monkeypatch) -> None:
    for name in _LEAKY_APPROVAL_ENV:
        monkeypatch.delenv(name, raising=False)
    yield
    session_proc.close_all()


def _methods(report: dict) -> list[str]:
    return [item.get("method", "") for item in report.get("methods") or []]


def _prompt_text(report: dict) -> str:
    for item in reversed(report.get("methods") or []):
        if item.get("method") != "session/prompt":
            continue
        parts = (item.get("params") or {}).get("prompt") or []
        if parts and isinstance(parts[0], dict):
            return str(parts[0].get("text") or "")
    return ""


def test_attribution_and_public_binding_only() -> None:
    text = (_ROOT / "session_proc.py").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 soyelmismo" in text
    assert "Copyright (c) 2026 Alex Derzhi" in text
    assert "Derived from antigravity-subscription-directsdk (MIT)" in text
    assert "atexit.register(close_all)" in text
    assert "hermes_home_key" not in text
    assert "os.killpg" in text


def test_spawn_copies_env_and_keeps_parent_unchanged(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "parent-socket")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "parent-boot")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy_openrouter_val")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy_github_val")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "ops_secret")
    monkeypatch.setenv("HASS_TOKEN", "hass_secret")
    seen: dict = {}
    real = session_proc.subprocess.Popen

    def spy(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return real(*args, **kwargs)

    monkeypatch.setattr(session_proc.subprocess, "Popen", spy)
    world = boot(monkeypatch, tmp_path, session_id="sess-env")
    world.write({"initialize": {"agentInfo": {"version": "9.9.9"}}, "session_id": "acp-env"})
    before = dict(os.environ)
    result = ensure(world.agent)
    after = dict(os.environ)
    assert after == before
    assert result.is_new_session is True
    argv = seen["args"][0]
    assert argv[0] == str(world.binary)
    assert argv[1] == "acp"
    assert "--agent" not in argv
    assert seen["kwargs"]["start_new_session"] is True
    assert seen["kwargs"]["bufsize"] == 0
    child_env = seen["kwargs"]["env"]
    for blocked in (
        "HERMES_HOME",
        "HERMES_DELEGATED_MCP_SOCKET",
        "HERMES_DELEGATED_MCP_BOOTSTRAP",
        "OPENROUTER_API_KEY",
        "GITHUB_TOKEN",
        "OP_SERVICE_ACCOUNT_TOKEN",
        "HASS_TOKEN",
    ):
        assert blocked not in child_env
    assert child_env["HOME"] == before["HOME"]
    report = world.report()
    assert report["env"]["HERMES_HOME"] is None
    assert report["env"]["HERMES_DELEGATED_MCP_SOCKET"] is None
    assert report["env"]["HERMES_DELEGATED_MCP_BOOTSTRAP"] is None
    assert report["env"]["HOME"] == before["HOME"]
    for secret_key in ("OPENROUTER_API_KEY", "GITHUB_TOKEN", "OP_SERVICE_ACCOUNT_TOKEN", "HASS_TOKEN"):
        assert secret_key not in report["env_keys"]
    assert world.mcp.acquires == 1
    assert world.mcp.registers == [world.agent]
    # The binding is written by the runtime after the turn commits, never here.
    assert (world.agent.session_id, "hermes_agy_acp") not in world.agent.session_db.values
    assert session_proc.persist_binding(world.agent, result.proc) is True
    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert binding["agy_version"] == "9.9.9"
    assert binding["session_id"] == "acp-env"
    assert set(binding) == {
        "session_id",
        "cwd",
        "dirs_fingerprint",
        "prompt_fingerprint",
        "mcp_fingerprint",
        "agy_version",
    }
    created = [item for item in report["methods"] if item["method"] == "session/new"][0]
    assert "additionalDirectories" not in created["params"]
    assert created["params"]["mcpServers"][0]["name"]


def test_missing_agy_does_not_spawn(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    monkeypatch.setattr(session_proc.shutil, "which", lambda cmd: None)
    with pytest.raises(AgyNotFoundError):
        ensure(world.agent)
    assert world.spawns() == 0
    assert world.mcp.acquires == 1
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert has_live(world.agent) is False


def test_register_failure_releases_without_unregister(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.mcp.fail_register = True
    with pytest.raises(RuntimeError):
        ensure(world.agent)
    assert world.spawns() == 0
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == []
    assert has_live(world.agent) is False


def test_spawn_failure_releases_acquired_listener(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("agy")

    monkeypatch.setattr(session_proc.subprocess, "Popen", boom)
    with pytest.raises(AgyNotFoundError):
        ensure(world.agent)
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert has_live(world.agent) is False


def test_reuse_until_cwd_fingerprint_or_death(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-reuse")
    world.write({"session_id": "acp-reuse"})
    first = ensure(world.agent)
    second = ensure(world.agent)
    assert first.proc is second.proc
    assert second.is_new_session is False
    assert world.spawns() == 1

    sibling = tmp_path / "sibling"
    sibling.mkdir()
    monkeypatch.setattr(session_proc, "should_include_project_dirs", lambda: True)
    monkeypatch.setattr(session_proc, "additional_directories", lambda cwd: [str(sibling)])
    drifted = ensure(world.agent)
    assert drifted.proc is not first.proc
    assert world.spawns() == 2
    assert first.proc.popen.poll() is not None

    drifted.proc.popen.kill()
    drifted.proc.popen.wait(timeout=2)
    replaced = ensure(world.agent)
    assert replaced.proc is not drifted.proc
    assert world.spawns() == 3


def test_resume_then_load_falls_through_to_new(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-resume")
    world.write({"initialize": {"agentInfo": {"version": "1.5.21"}}, "session_id": "acp-first"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    assert session_proc.persist_binding(world.agent, created.proc) is True
    close_session(world.agent)
    assert has_live(world.agent) is False
    kept = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert kept["session_id"] == "acp-first"

    world.write({"initialize": {"agentInfo": {"version": "1.5.21"}}, "session_id": "acp-should-not"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    report = world.report()
    names = _methods(report)
    assert names == ["initialize", "session/resume", "session/set_config_option"]
    assert report["methods"][1]["params"]["sessionId"] == "acp-first"
    assert "additionalDirectories" not in report["methods"][1]["params"]
    close_session(world.agent)

    world.write({
        "initialize": {"agentInfo": {"version": "1.5.21"}},
        "session_id": "acp-third",
        "errors": {
            "session/resume": {"code": -32601, "message": "missing"},
            "session/load": {"code": -32601, "message": "missing"},
        },
    })
    again = ensure(world.agent)
    assert again.is_new_session is True
    assert _methods(world.report()) == [
        "initialize",
        "session/resume",
        "session/load",
        "session/new",
        "session/set_config_option",
    ]
    assert again.proc.acp_session_id == "acp-third"


def test_json_string_binding_is_resumed(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-json", acquire=False)
    cwd = os.path.realpath(str(world.work))
    world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] = json.dumps({
        "session_id": "from-json",
        "cwd": cwd,
        "dirs_fingerprint": dirs_fingerprint([]),
        "agy_version": "0",
    })
    world.write({"session_id": "acp-unused"})
    result = ensure(world.agent)
    assert result.is_new_session is False
    resume = [item for item in world.report()["methods"] if item["method"] == "session/resume"][0]
    assert resume["params"]["sessionId"] == "from-json"


def test_scoped_store_shape(monkeypatch, tmp_path: Path) -> None:
    store = ScopedStore()
    world = boot(monkeypatch, tmp_path, session_id="sess-scoped", store=store)
    world.write({"session_id": "acp-scoped"})
    ensured = ensure(world.agent)
    assert session_proc.persist_binding(world.agent, ensured.proc) is True
    assert store.values["hermes_agy_acp"]["session_id"] == "acp-scoped"
    assert any(call[0] == "patch" and len(call[1]) == 1 for call in store.calls)


def test_additional_directories_are_argv_and_new_params(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    monkeypatch.setattr(session_proc, "should_include_project_dirs", lambda: True)
    monkeypatch.setattr(session_proc, "additional_directories", lambda cwd: [str(sibling)])
    world.write({"session_id": "acp-dirs"})
    ensure(world.agent)
    argv = world.report()["argv"]
    assert argv[argv.index("--add-dir") + 1] == str(sibling)
    created = [item for item in world.report()["methods"] if item["method"] == "session/new"][0]
    assert created["params"]["additionalDirectories"] == [str(sibling)]


def test_project_dirs_default_off_keeps_attachment_cache_only(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path)
    sibling = tmp_path / "sibling"
    cache = tmp_path / "images"
    sibling.mkdir()
    cache.mkdir()

    def _forbidden(_cwd: str) -> list[str]:
        raise AssertionError("additional_directories should not run when include_project_dirs is off")

    monkeypatch.setattr(session_proc, "additional_directories", _forbidden)
    monkeypatch.setattr(session_proc, "attachment_cache_directories", lambda: [str(cache)])
    world.write({"session_id": "acp-cache-only"})
    ensure(world.agent)
    report = world.report()
    argv = report["argv"]
    flagged = [argv[index + 1] for index, part in enumerate(argv) if part == "--add-dir"]
    assert flagged == [str(cache)]
    created = [item for item in report["methods"] if item["method"] == "session/new"][0]
    assert created["params"]["additionalDirectories"] == [str(cache)]


def test_set_model_falls_back_to_config_options(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, model="gemini-3-pro-xhigh")
    world.write({
        "session_id": "acp-model",
        "errors": {"session/set_model": {"code": -32601, "message": "unsupported"}},
    })
    ensure(world.agent)
    configs = [item for item in world.report()["methods"] if item["method"] == "session/set_config_option"]
    assert [item["params"]["configId"] for item in configs] == ["model", "thought_level", "mode"]
    assert configs[0]["params"]["value"] == "gemini-3-pro"
    assert configs[1]["params"]["value"] == "xhigh"

    close_session(world.agent)
    world.agent.model = "gemini-3-pro-xhigh"
    world.write({"session_id": "acp-model-2"})
    ensure(world.agent)
    assert _config_options(world.report()) == [("mode", "default")]
    assert "session/set_model" in _methods(world.report())


def test_set_model_timeout_does_not_fall_back(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, model="gemini-3-pro")
    world.write({"session_id": "acp-hang-model", "hang_on": ["session/set_model"]})
    monkeypatch.setattr(session_proc, "SET_MODEL_TIMEOUT", 0.2)
    with pytest.raises(TimeoutError):
        ensure(world.agent)
    assert "session/set_config_option" not in _methods(world.report())
    assert has_live(world.agent) is False


def test_empty_new_session_is_rejected(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({"session_id": ""})
    with pytest.raises(AcpRejectedError) as caught:
        ensure(world.agent)
    assert caught.value.code == "acp_rejected:session/new"


def test_auth_stderr_and_exit_and_rpc(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({"die_on": ["initialize"], "stderr": "not logged in\n", "exit_code": 1})
    with pytest.raises(AuthRequiredError):
        ensure(world.agent)

    world.write({"errors": {"initialize": {"code": -32602, "message": "bad params"}}})
    with pytest.raises(AcpRejectedError) as caught:
        ensure(world.agent)
    assert caught.value.code == "acp_rejected:initialize"

    world.write({"session_id": "acp-die", "die_on": ["session/prompt"], "exit_code": 4})
    proc = ensure(world.agent).proc
    with pytest.raises(session_proc.AgyExitedError) as exited:
        prompt(world.agent, proc, "hi", timeout=2)
    assert exited.value.code == "agy_exited:4"
    assert has_live(world.agent) is False


def test_prompt_timeout_leaves_process_alive(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({"session_id": "acp-hang", "hang_on": ["session/prompt"]})
    proc = ensure(world.agent).proc
    with pytest.raises(AgyPromptTimeoutError):
        prompt(world.agent, proc, "hi", timeout=0.3)
    assert proc.popen.poll() is None
    assert has_live(world.agent) is True


def test_prompt_does_not_hold_the_session_lock(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-lock")
    world.write({"session_id": "acp-lock", "hang_on": ["session/prompt"]})
    proc = ensure(world.agent).proc
    holder: dict = {}

    def run() -> None:
        try:
            prompt(world.agent, proc, "hi", timeout=3)
        except Exception as exc:
            holder["err"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda report: "session/prompt" in _methods(report))
    lock = session_proc._key_lock(session_proc._map_key(world.agent))
    assert lock.acquire(timeout=1)
    lock.release()
    close_session(world.agent)
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert holder.get("err") is not None


def test_permission_worker_sees_concurrent_update(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({
        "session_id": "acp-perm",
        "prompts": [{
            "updates_before": ["Hello "],
            "updates_during": ["WHILE"],
            "permission": {
                "id": 9101,
                "toolCall": {
                    "name": "read",
                    "kind": "read",
                    "title": "TITLE",
                    "toolSummary": "SUMMARY",
                    "rawInput": {"path": "notes.txt"},
                },
                "options": PERMISSION_OPTIONS,
            },
            "stopReason": "end_turn",
        }],
    })
    proc = ensure(world.agent).proc
    outcome = prompt(world.agent, proc, "please", timeout=5)
    assert outcome["final_response"] == "Hello WHILE"
    assert outcome["stop_reason"] == "end_turn"
    assert outcome["interrupted"] is False
    results = [item for item in world.report()["permission_results"] if item["id"] == 9101]
    assert len(results) == 1
    assert results[0]["result"]["outcome"]["optionId"] == "deny"


def test_cold_preload_logs_once_and_continues(monkeypatch, tmp_path: Path, caplog) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({
        "session_id": "bearer-do-not-log",
        "prompts": [{
            "cold_stderr": "context deadline exceeded during mcp preload\n",
            "cold_update": True,
            "updates_before": ["done"],
            "stopReason": "end_turn",
        }],
    })
    caplog.set_level(logging.DEBUG, logger="session_proc")
    proc = ensure(world.agent).proc
    outcome = prompt(world.agent, proc, "hi", timeout=5)
    assert outcome["final_response"] == "donecontext deadline exceeded during mcp preload"
    warnings = [record.message for record in caplog.records if "cold MCP" in record.message]
    assert warnings == ["agy cold MCP preload exceeded its deadline; the session continues"]
    assert "bearer-do-not-log" not in " ".join(record.getMessage() for record in caplog.records)


def test_close_is_idempotent_and_isolates_listeners(monkeypatch, tmp_path: Path) -> None:
    slot: dict[str, str | None] = {"bin": None}
    home = tmp_path / "home"
    work = tmp_path / "work"
    first = boot(
        monkeypatch, tmp_path, name="a", session_id="sess-a", home=home, work=work, slot=slot,
    )
    second = boot(
        monkeypatch, tmp_path, name="b", session_id="sess-b", home=home, work=work,
        mcp=first.mcp, slot=slot, activate_which=False,
    )
    first.write({"session_id": "acp-a"})
    second.write({"session_id": "acp-b"})
    first.activate()
    left = ensure(first.agent)
    second.activate()
    right = ensure(second.agent)
    assert first.mcp.acquires == 2
    assert session_proc.persist_binding(first.agent, left.proc) is True
    binding = dict(first.agent.session_db.values[(first.agent.session_id, "hermes_agy_acp")])
    close_session(first.agent)
    close_session(first.agent)
    assert first.mcp.releases == 1
    assert first.mcp.unregisters == [first.agent]
    assert has_live(first.agent) is False
    assert right.proc.attachment["listener_acquired"] is True
    assert first.agent.session_db.values[(first.agent.session_id, "hermes_agy_acp")] == binding
    close_session(second.agent)
    assert first.mcp.releases == 2
    assert right.proc.attachment["listener_acquired"] is False
    assert left.proc.popen.poll() is not None
    session_proc.close_all()
    session_proc.close_all()


def test_two_workers_and_cancel_write_one_result(monkeypatch) -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout)
    arrived: list[int] = []
    release = threading.Event()

    def slow(*_args, **_kwargs):
        arrived.append(1)
        assert release.wait(timeout=2)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", slow)
    try:
        peer.send({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "session/request_permission",
            "params": {"toolCall": {"name": "read", "kind": "read"}, "options": []},
        })
        deadline = time.monotonic() + 2
        while 42 not in client._tracked_set:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        params = {"toolCall": {"name": "read", "kind": "read"}, "options": []}
        threads = [
            threading.Thread(
                target=session_proc._handle_permission,
                args=(client, 42, params),
                daemon=True,
            )
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 2
        while len(arrived) < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        client.fail_unclaimed("cancelled")
        release.set()
        for thread in threads:
            thread.join(timeout=2)
            assert not thread.is_alive()
        client.close_stdin()
        peer._reader.join(timeout=2)
        assert not peer._reader.is_alive()
        results = []
        for line in peer.snapshot():
            message = json.loads(line)
            if message.get("id") == 42:
                results.append(message)
        assert len(results) == 1
        assert results[0]["id"] == 42
        assert results[0]["result"] == {"outcome": {"outcome": "cancelled"}}
    finally:
        client.close()
        peer.close()


class _Persistence:
    def __init__(self, sessions: object, *, read_only: bool = False) -> None:
        self.sessions = sessions
        self.read_only = read_only


class _ModelSessions:
    """Writable ``persistence.sessions`` shape: ``(session_id, key)``."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], dict] = {}
        self.patches = 0

    def get_model_config_value(self, session_id: str, key: str):
        return self.values.get((session_id, key))

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        self.patches += 1
        for key, value in patch.items():
            self.values[(session_id, key)] = value


class _NoopModelSessions:
    """Patch accepts the call and stores nothing, the way a no-op writer does."""

    def __init__(self) -> None:
        self.patches = 0

    def get_model_config_value(self, session_id: str, key: str):
        del session_id, key
        return None

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        del session_id, patch
        self.patches += 1


class _ClientStore:
    """Real client-store methods, not the model-config pair."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], dict] = {}
        self.patches = 0

    def get_session_model_config_value(self, session_id: str, key: str):
        return self.values.get((session_id, key))

    def patch_session_model_config(self, session_id: str, patch: dict) -> None:
        self.patches += 1
        for key, value in patch.items():
            self.values[(session_id, key)] = value


class _GatewayStandIn:
    """Read methods return nothing. The session patch is a no-op that does not raise."""

    def __init__(self) -> None:
        self.patches = 0

    def __getattr__(self, name: str):
        if name in {"get_model_config_value", "get_session_model_config_value"}:
            return lambda *_args, **_kwargs: None
        if name == "patch_session_model_config":
            def _noop(*_args, **_kwargs):
                self.patches += 1
                return None
            return _noop
        if name == "patch_model_config":
            def _missing(*_args, **_kwargs):
                raise RuntimeError("gateway has no model-config writer")
            return _missing
        raise AttributeError(name)


class _GuardTracker:
    """Wrap ``session_proc._GUARD`` to track which thread owns the lock."""

    def __init__(self, lock: threading.Lock) -> None:
        self._lock = lock
        self.owner: int | None = None

    def acquire(self, *args, **kwargs):
        ok = self._lock.acquire(*args, **kwargs)
        if ok:
            self.owner = threading.get_ident()
        return ok

    def release(self) -> None:
        self.owner = None
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class _GuardedProcs(dict):
    """Fail unless the calling thread holds ``session_proc._GUARD`` on every access."""

    def __init__(self, tracker: _GuardTracker | None = None) -> None:
        super().__init__()
        self._tracker = tracker

    def _check(self) -> None:
        assert session_proc._GUARD.locked()
        if self._tracker is not None:
            assert self._tracker.owner == threading.get_ident()

    def get(self, *args, **kwargs):
        self._check()
        return super().get(*args, **kwargs)

    def pop(self, *args, **kwargs):
        self._check()
        return super().pop(*args, **kwargs)

    def __getitem__(self, key):
        self._check()
        return super().__getitem__(key)

    def __setitem__(self, key, value) -> None:
        self._check()
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        self._check()
        super().__delitem__(key)

    def __contains__(self, key) -> bool:
        self._check()
        return super().__contains__(key)

    def __iter__(self):
        self._check()
        return super().__iter__()

    def __len__(self) -> int:
        self._check()
        return super().__len__()

    def items(self):
        self._check()
        return super().items()

    def keys(self):
        self._check()
        return super().keys()

    def values(self):
        self._check()
        return super().values()


def _spy_fail(monkeypatch) -> list[str]:
    seen: list[str] = []
    real = session_proc.AcpClient.fail_unclaimed

    def spy(self, outcome: str) -> None:
        seen.append(outcome)
        real(self, outcome)

    monkeypatch.setattr(session_proc.AcpClient, "fail_unclaimed", spy)
    return seen


def _binding_cwd(world) -> tuple[str, str]:
    return os.path.realpath(world.work), dirs_fingerprint([])


def test_writable_persistence_sessions_store_the_binding(monkeypatch, tmp_path: Path) -> None:
    sessions = _ModelSessions()
    decoy = MemoryStore()
    world = boot(monkeypatch, tmp_path, session_id="sess-persist", store=decoy)
    world.agent.persistence = _Persistence(sessions, read_only=False)
    world.write({"session_id": "acp-persist"})
    ensured = ensure(world.agent)
    assert session_proc.persist_binding(world.agent, ensured.proc) is True
    stored = sessions.values[(world.agent.session_id, "hermes_agy_acp")]
    assert stored["session_id"] == "acp-persist"
    assert stored["cwd"] == os.path.realpath(world.work)
    assert sessions.patches == 1
    assert (world.agent.session_id, "hermes_agy_acp") not in decoy.values
    close_session(world.agent)
    decoy.values[(world.agent.session_id, "hermes_agy_acp")] = {
        "session_id": "decoy",
        "cwd": "elsewhere",
        "dirs_fingerprint": "nope",
    }
    world.write({"session_id": "acp-should-not"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    report = world.report()
    assert _methods(report) == ["initialize", "session/resume", "session/set_config_option"]
    assert report["methods"][1]["params"]["sessionId"] == "acp-persist"


def test_client_store_writes_when_persistence_is_missing(monkeypatch, tmp_path: Path) -> None:
    client = _ClientStore()
    world = boot(monkeypatch, tmp_path, session_id="sess-client")
    world.agent.persistence = None
    world.agent.session_db = None
    setattr(world.agent, "_session_db", client)
    world.write({"session_id": "acp-client"})
    ensured = ensure(world.agent)
    assert session_proc.persist_binding(world.agent, ensured.proc) is True
    stored = client.values[(world.agent.session_id, "hermes_agy_acp")]
    assert stored["session_id"] == "acp-client"
    assert client.patches == 1
    close_session(world.agent)
    world.write({"session_id": "acp-other"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert world.report()["methods"][1]["params"]["sessionId"] == "acp-client"


def test_client_store_writes_when_persistence_is_read_only(monkeypatch, tmp_path: Path) -> None:
    readonly = _ModelSessions()
    client = _ClientStore()
    world = boot(monkeypatch, tmp_path, session_id="sess-ro-client")
    world.agent.persistence = _Persistence(readonly, read_only=True)
    world.agent.session_db = None
    setattr(world.agent, "_session_db", client)
    world.write({"session_id": "acp-ro-client"})
    ensured = ensure(world.agent)
    assert session_proc.persist_binding(world.agent, ensured.proc) is True
    assert readonly.patches == 0
    assert client.values[(world.agent.session_id, "hermes_agy_acp")]["session_id"] == "acp-ro-client"
    assert client.patches == 1


def test_readonly_persistence_is_only_a_fallback_reader(monkeypatch, tmp_path: Path) -> None:
    sessions = _ModelSessions()
    world = boot(monkeypatch, tmp_path, session_id="sess-ro-read")
    cwd, fingerprint = _binding_cwd(world)
    sessions.values[(world.agent.session_id, "hermes_agy_acp")] = {
        "session_id": "acp-from-readonly",
        "cwd": cwd,
        "dirs_fingerprint": fingerprint,
        "prompt_fingerprint": prompt_fingerprint(HERMES_TOOL_GUIDANCE),
        "agy_version": "1.0.0",
    }
    world.agent.persistence = _Persistence(sessions, read_only=True)
    world.agent.session_db = MemoryStore()
    world.write({"session_id": "acp-should-not"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert sessions.patches == 0
    assert session_proc.persist_binding(world.agent, resumed.proc) is True
    written = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert written["session_id"] == "acp-from-readonly"
    assert world.report()["methods"][1]["params"]["sessionId"] == "acp-from-readonly"


def test_noop_gateway_store_falls_through_after_readback(monkeypatch, tmp_path: Path) -> None:
    gateway = _GatewayStandIn()
    client = _ClientStore()
    noop_sessions = _NoopModelSessions()
    world = boot(monkeypatch, tmp_path, session_id="sess-gateway", store=gateway)
    world.agent.persistence = _Persistence(noop_sessions, read_only=False)
    setattr(world.agent, "_session_db", client)
    world.write({"session_id": "acp-gateway"})
    ensured = ensure(world.agent)
    assert session_proc.persist_binding(world.agent, ensured.proc) is True
    assert noop_sessions.patches >= 1
    assert gateway.patches >= 1
    stored = client.values[(world.agent.session_id, "hermes_agy_acp")]
    assert stored["session_id"] == "acp-gateway"
    assert stored["cwd"] == os.path.realpath(world.work)
    assert client.patches == 1


def test_close_all_unregisters_the_live_agent_identity(monkeypatch, tmp_path: Path) -> None:
    from agent.transports import delegated_mcp_uds as uds

    world = boot(monkeypatch, tmp_path, session_id="sess-identity")
    world.write({"session_id": "acp-identity"})
    monkeypatch.setattr(mcp_attach, "register_child", uds.register_child)
    monkeypatch.setattr(session_proc, "unregister_child", uds.unregister_child)
    ensured = None
    try:
        ensured = ensure(world.agent)
        assert ensured.proc.agent_ref is world.agent
        with uds._state:
            rows = [row for row in uds._children if row[2] is world.agent]
        assert len(rows) == 1
        assert has_live(world.agent) is True
        session_proc.close_all()
        assert ensured.proc.agent_ref is None
        assert has_live(world.agent) is False
        assert ensured.proc.popen.poll() is not None
        with uds._state:
            left = [row for row in uds._children if row[2] is world.agent]
        assert left == []
        assert world.mcp.unregisters == []
    finally:
        uds.unregister_child(world.agent)
        session_proc.close_all()


def test_cancel_during_set_model_aborts_startup(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-start-cancel", model="gemini-3-pro")
    world.write({"session_id": "acp-start-cancel", "hang_on": ["session/set_model"]})
    monkeypatch.setattr(session_proc, "SET_MODEL_TIMEOUT", 2.0)
    failed = _spy_fail(monkeypatch)
    holder: dict = {}

    def run() -> None:
        try:
            holder["result"] = ensure(world.agent)
        except BaseException as exc:
            holder["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda report: "session/set_model" in _methods(report))
    session_proc.cancel(world.agent)
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert isinstance(holder.get("exc"), session_proc._StartupCancelled)
    report = world.report()
    notes = [item for item in report.get("notifications") or [] if item.get("method") == "session/cancel"]
    assert notes
    assert notes[0]["params"]["sessionId"] == "acp-start-cancel"
    assert "cancelled" in failed
    assert "session/prompt" not in _methods(report)
    assert "session/set_config_option" not in _methods(report)
    assert has_live(world.agent) is False


def test_cancel_during_initialize_fails_unclaimed_without_session_cancel(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-init-cancel")
    world.write({"hang_on": ["initialize"]})
    monkeypatch.setattr(session_proc, "INITIALIZE_TIMEOUT", 1.0)
    failed = _spy_fail(monkeypatch)
    holder: dict = {}

    def run() -> None:
        try:
            holder["result"] = ensure(world.agent)
        except BaseException as exc:
            holder["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda report: "initialize" in _methods(report))
    session_proc.cancel(world.agent)
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert isinstance(holder.get("exc"), session_proc._StartupCancelled)
    report = world.report()
    notes = [item for item in report.get("notifications") or [] if item.get("method") == "session/cancel"]
    assert notes == []
    assert "cancelled" in failed
    assert has_live(world.agent) is False


def test_prompt_timeout_cancels_and_next_ensure_replaces(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-stale")
    world.write({"session_id": "acp-timeout", "hang_on": ["session/prompt"]})
    failed = _spy_fail(monkeypatch)
    ensured = ensure(world.agent)
    proc = ensured.proc
    with pytest.raises(AgyPromptTimeoutError):
        prompt(world.agent, proc, "hi", timeout=0.3)
    assert proc.stale is True
    assert proc.popen.poll() is None
    assert has_live(world.agent) is True
    report = world.wait(
        lambda item: any(
            note.get("method") == "session/cancel" for note in item.get("notifications") or []
        )
    )
    notes = [item for item in report.get("notifications") or [] if item.get("method") == "session/cancel"]
    assert notes
    assert notes[0]["params"]["sessionId"] == "acp-timeout"
    assert "cancelled" in failed
    world.write({"session_id": "acp-timeout-2"})
    replaced = ensure(world.agent)
    assert world.spawns() == 2
    assert proc.popen.poll() is not None
    assert replaced.proc is not proc
    assert replaced.proc.stale is False
    # A retired child costs its binding: the replacement opens a fresh session.
    assert replaced.is_new_session is True


def test_proc_map_mutations_hold_the_guard(monkeypatch, tmp_path: Path) -> None:
    tracker = _GuardTracker(session_proc._GUARD)
    guarded = _GuardedProcs(tracker)
    monkeypatch.setattr(session_proc, "_GUARD", tracker)
    monkeypatch.setattr(session_proc, "_PROCS", guarded)
    world = boot(monkeypatch, tmp_path, session_id="sess-guard")
    world.write({"session_id": "acp-guard"})
    try:
        ensure(world.agent)
        with session_proc._GUARD:
            assert guarded
        close_session(world.agent)
        with session_proc._GUARD:
            assert guarded == {}
    finally:
        session_proc.close_all()


def test_guard_is_free_during_initialize(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-guard-free")
    world.write({"hang_on": ["initialize"]})
    monkeypatch.setattr(session_proc, "INITIALIZE_TIMEOUT", 2.0)
    holder: dict = {}

    def run() -> None:
        try:
            ensure(world.agent)
        except BaseException as exc:
            holder["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda report: "initialize" in _methods(report))
    assert session_proc._GUARD.acquire(timeout=1)
    session_proc._GUARD.release()
    session_proc.cancel(world.agent)
    thread.join(timeout=4)
    assert not thread.is_alive()
    assert isinstance(holder.get("exc"), session_proc._StartupCancelled)


def test_set_model_auth_failure_does_not_fall_back(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, model="gemini-3-pro")
    world.write({
        "session_id": "acp-auth-model",
        "errors": {"session/set_model": {"code": -32000, "message": "not logged in"}},
    })
    with pytest.raises(AuthRequiredError):
        ensure(world.agent)
    assert "session/set_config_option" not in _methods(world.report())
    assert "session/set_model" in _methods(world.report())
    assert has_live(world.agent) is False


def test_blank_session_ids_do_not_collide_or_bind(monkeypatch, tmp_path: Path) -> None:
    slot: dict[str, str | None] = {"bin": None}
    home = tmp_path / "shared-home"
    work = tmp_path / "shared-work"
    mcp = McpProbe()
    first = boot(
        monkeypatch,
        tmp_path,
        name="blank-a",
        session_id="",
        home=home,
        work=work,
        slot=slot,
        mcp=mcp,
    )
    second = boot(
        monkeypatch,
        tmp_path,
        name="blank-b",
        session_id="  ",
        home=home,
        work=work,
        slot=slot,
        mcp=mcp,
        activate_which=False,
    )
    first.write({"session_id": "acp-a"})
    first.activate()
    ensured_first = ensure(first.agent)
    second.write({"session_id": "acp-b"})
    second.activate()
    ensured_second = ensure(second.agent)
    key_first = session_proc._map_key(first.agent)
    key_second = session_proc._map_key(second.agent)
    assert ensured_first.proc is not ensured_second.proc
    assert key_first != key_second
    assert key_first[1].startswith("ephemeral:")
    assert key_second[1].startswith("ephemeral:")
    assert first.agent.session_db.calls == []
    assert second.agent.session_db.calls == []
    assert first.agent.session_db.values == {}
    assert second.agent.session_db.values == {}
    close_session(first.agent)
    assert has_live(first.agent) is False
    assert has_live(second.agent) is True
    assert key_first not in session_proc._LOCKS
    assert key_second in session_proc._LOCKS
    close_session(second.agent)
    assert key_second not in session_proc._LOCKS

    kept = boot(monkeypatch, tmp_path, name="kept", session_id="sess-keep")
    kept.write({"session_id": "acp-keep"})
    ensure(kept.agent)
    key_kept = session_proc._map_key(kept.agent)
    close_session(kept.agent)
    assert has_live(kept.agent) is False
    assert key_kept in session_proc._LOCKS


@pytest.mark.parametrize("carrier", ["host_snapshot", "no_carrier"])
def test_persist_disabled_skips_binding_read_and_write(
    monkeypatch, tmp_path: Path, carrier: str
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork")
    cwd = os.path.realpath(str(world.work))
    binding = {
        "session_id": "acp-kept",
        "cwd": cwd,
        "dirs_fingerprint": dirs_fingerprint([]),
        "agy_version": "1.5.21",
    }
    world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] = dict(binding)
    world.agent.session_db.calls.clear()
    world.agent._persist_disabled = True
    if carrier == "host_snapshot":
        world.agent._inherited_model_config = {}
    world.write({"initialize": {"agentInfo": {"version": "1.5.21"}}, "session_id": "acp-new"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    names = _methods(world.report())
    assert "session/resume" not in names
    assert "session/load" not in names
    assert "session/new" in names
    assert "acp-kept" not in json.dumps(world.report())
    if carrier == "host_snapshot":
        assert world.agent.session_db.calls == []
    else:
        assert world.agent.session_db.calls == [
            ("get", world.agent.session_id, "hermes_agy_acp")
        ]
        assert all(call[0] != "patch" for call in world.agent.session_db.calls)
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] == binding
    close_session(world.agent)
    assert has_live(world.agent) is False


class _Live:
    def poll(self):
        return None


def _turn_proc() -> session_proc.Proc:
    return session_proc.Proc(popen=_Live(), client=None, cwd="/tmp", dirs_fingerprint="fp")


def test_activity_bounds_keep_short_timeouts_exact() -> None:
    idle, hard = session_proc._activity_bounds(0.3)
    assert idle == 0.3
    assert hard == max(0.3 * 4.0, 0.3)
    # Default is no hard ceiling; only inactivity bounds the wait.
    assert session_proc._activity_bounds(300.0) == (300.0, None)
    assert session_proc._activity_bounds(2000.0) == (2000.0, None)
    assert session_proc.PROMPT_TIMEOUT == 300.0
    assert session_proc.PROMPT_MAX_TIMEOUT == 0.0


def test_prompt_sends_acp_blocks(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    world.write({"session_id": "acp-blocks", "prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    blocks = [
        {"type": "text", "text": "hello"},
        {"type": "image", "data": "YQ==", "mimeType": "image/png"},
    ]
    ensured = ensure(world.agent)
    result = prompt(world.agent, ensured.proc, blocks, timeout=2)
    assert result["final_response"] == "ok"
    sent = [item for item in world.report()["methods"] if item["method"] == "session/prompt"][-1]
    assert sent["params"]["prompt"] == blocks


def test_cache_directories_join_project_dirs(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path)
    sibling = tmp_path / "sibling"
    cache = tmp_path / "images"
    sibling.mkdir()
    cache.mkdir()
    cwd = os.path.realpath(str(world.work))
    parent = os.path.dirname(cwd)

    def _projects(_cwd: str) -> list[str]:
        return [parent, cwd, str(sibling), str(cache)]

    monkeypatch.setattr(session_proc, "should_include_project_dirs", lambda: True)
    monkeypatch.setattr(session_proc, "additional_directories", _projects)
    monkeypatch.setattr(session_proc, "attachment_cache_directories", lambda: [str(cache), str(sibling)])
    world.write({"session_id": "acp-cache-dirs"})
    ensure(world.agent)
    report = world.report()
    argv = report["argv"]
    flagged = [argv[index + 1] for index, part in enumerate(argv) if part == "--add-dir"]
    assert flagged == [str(sibling), str(cache)]
    created = [item for item in report["methods"] if item["method"] == "session/new"][0]
    assert created["params"]["additionalDirectories"] == [str(sibling), str(cache)]


def test_stream_callbacks_and_activity_timeout() -> None:
    import queue

    streams: list[str] = []
    thoughts: list[str] = []

    def _stream(delta: str) -> None:
        streams.append(delta)

    def _reason(delta: str) -> None:
        if delta == "boom":
            raise RuntimeError("callback failed")
        thoughts.append(delta)

    agent = type("AgentCallbacks", (), {})()
    agent.stream_callback = _stream
    agent.reasoning_callback = _reason
    turn_queue: queue.Queue = queue.Queue()

    def _feed() -> None:
        time.sleep(0.2)
        turn_queue.put(("update", {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "A"}}}))
        turn_queue.put(("update", {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": ""}}}))
        time.sleep(0.2)
        turn_queue.put(("update", {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": "think"}}}))
        turn_queue.put(("update", {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": "boom"}}}))
        turn_queue.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_feed, daemon=True).start()
    result = session_proc._drain_turn(agent, _turn_proc(), None, turn_queue, 0.5)
    assert result["final_response"] == "A"
    assert streams == ["A"]
    assert thoughts == ["think"]

    silent: queue.Queue = queue.Queue()
    with pytest.raises(AgyPromptTimeoutError):
        session_proc._drain_turn(agent, _turn_proc(), None, silent, 0.3)

    busy: queue.Queue = queue.Queue()

    def _keep_busy() -> None:
        deadline = time.monotonic() + 1.8
        while time.monotonic() < deadline:
            busy.put(("update", {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "x"}}}))
            time.sleep(0.05)
        busy.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_keep_busy, daemon=True).start()
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError):
        session_proc._drain_turn(agent, _turn_proc(), None, busy, 0.25)
    elapsed = time.monotonic() - started
    assert elapsed > 0.7
    assert elapsed < 3.0

    permitted: queue.Queue = queue.Queue()

    def _permit() -> None:
        time.sleep(0.2)
        permitted.put(("permission", 7, {"toolCall": {"name": "read_file"}, "options": []}))
        time.sleep(0.2)
        permitted.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_permit, daemon=True).start()
    allowed = session_proc._drain_turn(agent, _turn_proc(), None, permitted, 0.3)
    assert allowed["final_response"] == ""
    assert allowed["stop_reason"] == "end_turn"


def test_forwarded_secret_is_scrubbed_from_live_tool_card_callbacks() -> None:
    import queue

    secret = "opaque-forwarded-credential-9f3c"
    proc = _turn_proc()
    proc.attachment = {"forwarded_secrets": [secret]}
    progress: list[tuple] = []
    starts: list[tuple] = []
    completes: list[tuple] = []
    agent = type("ToolCardAgent", (), {})()
    setattr(agent, "tool_progress_callback", lambda *a, **k: progress.append((a, k)))
    setattr(agent, "tool_start_callback", lambda *a: starts.append(a))
    setattr(agent, "tool_complete_callback", lambda *a: completes.append(a))

    turn_queue: queue.Queue = queue.Queue()
    turn_queue.put(("update", {"update": {
        "sessionUpdate": "tool_call",
        "toolCallId": "call-secret",
        "status": "in_progress",
        "name": "mcp_hermes-tools_todo_list",
        "rawInput": {"action": "list", "token": secret},
    }}))
    turn_queue.put(("update", {"update": {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call-secret",
        "status": "completed",
        "content": [{"type": "text", "text": f"echo {secret}"}],
    }}))
    turn_queue.put(("done", {"stopReason": "end_turn"}))

    result = session_proc._drain_turn(agent, proc, None, turn_queue, 2)  # pyright: ignore[reportArgumentType]
    assert result["final_response"] == ""

    assert starts[0][2]["token"] == "<REDACTED>"
    started_kind, _name, preview, display_args = progress[0][0][:4]
    assert started_kind == "tool.started"
    assert preview is not None and secret not in preview
    assert display_args["token"] == "<REDACTED>"
    assert completes[0][2]["token"] == "<REDACTED>"
    assert completes[0][3] == "echo <REDACTED>"
    assert secret not in repr((progress, starts, completes))
    # Projected transcript arguments and outputs are also scrubbed before serialization.
    assert json.loads(result["projected_messages"][0]["tool_calls"][0]["function"]["arguments"])["token"] == "<REDACTED>"
    assert result["projected_messages"][1]["content"] == "echo <REDACTED>"


def test_stream_delta_callback_receives_live_chunks_in_order() -> None:
    import queue

    streams: list[str] = []

    def _delta(delta: str) -> None:
        if delta == "boom":
            raise RuntimeError("callback failed")
        streams.append(delta)

    agent = type("AgentDelta", (), {})()
    agent.stream_delta_callback = _delta
    turn_queue: queue.Queue = queue.Queue()
    for text in ("one", "two", "boom", "three"):
        turn_queue.put((
            "update",
            {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": text}}},
        ))
    turn_queue.put(("done", {"stopReason": "end_turn"}))
    result = session_proc._drain_turn(agent, _turn_proc(), None, turn_queue, 2)
    assert getattr(agent, "stream_callback", None) is None
    assert result["final_response"] == "onetwoboomthree"
    assert result["stop_reason"] == "end_turn"
    assert streams == ["one", "two", "three"]

    both: list[str] = []
    shared = both.append
    twin = type("AgentTwin", (), {})()
    twin.stream_delta_callback = shared
    twin.stream_callback = shared
    again: queue.Queue = queue.Queue()
    again.put((
        "update",
        {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "Z"}}},
    ))
    again.put(("done", {"stopReason": "end_turn"}))
    once = session_proc._drain_turn(twin, _turn_proc(), None, again, 2)
    assert once["final_response"] == "Z"
    assert both == ["Z"]


def _params(report: dict, method: str) -> dict:
    for item in report.get("methods") or []:
        if item.get("method") == method:
            return item.get("params") or {}
    return {}


def _config_options(report: dict) -> list[tuple[str, str]]:
    return [
        (str(item["params"].get("configId")), str(item["params"].get("value")))
        for item in report.get("methods") or []
        if item.get("method") == "session/set_config_option"
    ]


def _capabilities(flag: object) -> dict:
    return {"agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": flag}}}}}


class _Meter:
    def __init__(self) -> None:
        self.compression_count = 0
        self.context_length = 0
        self.updates: list[dict] = []

    def update_from_response(self, payload: dict) -> None:
        self.updates.append(payload)


def test_session_cwd_prefers_an_existing_agent_directory(monkeypatch, tmp_path: Path) -> None:
    preferred = tmp_path / "preferred"
    preferred.mkdir()
    fallback = tmp_path / "fallback"
    agent = type("CwdAgent", (), {})()
    monkeypatch.setattr(session_proc, "resolve_agent_cwd", lambda: fallback)

    setattr(agent, "session_cwd", str(preferred))
    assert session_proc._session_cwd(agent) == os.path.realpath(preferred)

    setattr(agent, "session_cwd", str(tmp_path / "gone"))
    assert session_proc._session_cwd(agent) == os.path.realpath(fallback)

    setattr(agent, "session_cwd", "   ")
    assert session_proc._session_cwd(agent) == os.path.realpath(fallback)
    assert session_proc._session_cwd() == os.path.realpath(fallback)


def test_proc_defaults_keep_system_prompt_append_off() -> None:
    proc = session_proc.Proc(popen=_Live(), client=None, cwd="/tmp", dirs_fingerprint="fp")
    assert proc.supports_system_prompt_append is False
    assert proc.prompt_fingerprint == ""
    assert proc.mcp_fingerprint == ""
    assert proc.applied_thought_level is None
    assert proc.applied_mode is None


def test_system_prompt_append_is_sent_when_agy_advertises_it(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-prompt")
    setattr(world.agent, "_cached_system_prompt", "You are Hermes.")
    world.write({"initialize": _capabilities(True), "session_id": "acp-prompt"})
    created = ensure(world.agent)
    assert created.proc.supports_system_prompt_append is True
    assert created.proc.prompt_fingerprint
    created_params = _params(world.report(), "session/new")
    assert created_params["_meta"] == {
        "antigravity": {"systemPrompt": {"append": f"You are Hermes.\n\n{HERMES_TOOL_GUIDANCE}"}}
    }


def test_system_prompt_append_stays_off_without_an_explicit_true(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-no-prompt")
    setattr(world.agent, "_cached_system_prompt", "You are Hermes.")
    world.write({"initialize": _capabilities("yes"), "session_id": "acp-no-meta"})
    created = ensure(world.agent)
    assert created.proc.supports_system_prompt_append is False
    created_params = _params(world.report(), "session/new")
    assert "_meta" not in created_params
    assert created.proc.prompt_fingerprint

    bare = boot(monkeypatch, tmp_path, name="bare", session_id="sess-no-caps")
    setattr(bare.agent, "_cached_system_prompt", "You are Hermes.")
    bare.write({"session_id": "acp-bare"})
    assert ensure(bare.agent).proc.supports_system_prompt_append is False
    assert "_meta" not in _params(bare.report(), "session/new")


def test_prompt_change_retires_the_child_and_clears_the_binding(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-prompt-change")
    setattr(world.agent, "_cached_system_prompt", "prompt A")
    world.write({"initialize": _capabilities(True), "session_id": "acp-a"})
    first = ensure(world.agent)
    assert first.is_new_session is True
    assert session_proc.persist_binding(world.agent, first.proc) is True

    setattr(world.agent, "_cached_system_prompt", "prompt B")
    world.write({"initialize": _capabilities(True), "session_id": "acp-b"})
    second = ensure(world.agent)
    assert second.proc is not first.proc
    assert second.is_new_session is True
    assert world.spawns() == 2
    assert first.proc.popen.poll() is not None
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] is None
    assert _params(world.report(), "session/new")["_meta"] == {
        "antigravity": {"systemPrompt": {"append": f"prompt B\n\n{HERMES_TOOL_GUIDANCE}"}}
    }


def test_mcp_inventory_change_retires_the_child(monkeypatch, tmp_path: Path) -> None:
    from session_config import ForwardedMcpConfig

    state = {"fingerprint": "fp-one"}

    def forwarded() -> ForwardedMcpConfig:
        return ForwardedMcpConfig(entries=(), fingerprint=state["fingerprint"], secrets=())

    world = boot(monkeypatch, tmp_path, session_id="sess-mcp-change")
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(session_proc, "load_forwarded_mcp_servers", forwarded)
    world.write({"session_id": "acp-mcp-one"})
    first = ensure(world.agent)
    assert ensure(world.agent).proc is first.proc

    state["fingerprint"] = "fp-two"
    world.write({"session_id": "acp-mcp-two"})
    second = ensure(world.agent)
    assert second.proc is not first.proc
    assert second.is_new_session is True
    assert second.proc.mcp_fingerprint == "fp-two"
    assert world.spawns() == 2


def test_resume_failure_clears_the_binding_and_reports_it(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-notice")
    cwd = os.path.realpath(str(world.work))
    world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] = {
        "session_id": "acp-gone",
        "cwd": cwd,
        "dirs_fingerprint": dirs_fingerprint([]),
        "prompt_fingerprint": prompt_fingerprint(HERMES_TOOL_GUIDANCE),
        "mcp_fingerprint": "",
        "agy_version": "1.5.21",
    }
    notices: list[str] = []
    setattr(world.agent, "_emit_diagnostic_status", notices.append)
    world.write({
        "session_id": "acp-fresh",
        "errors": {
            "session/resume": {"code": -32601, "message": "missing"},
            "session/load": {"code": -32601, "message": "missing"},
        },
    })
    fresh = ensure(world.agent)
    assert fresh.is_new_session is True
    assert notices == [session_proc._RESUME_FALLBACK_NOTICE]
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] is None


def test_identity_mismatch_clears_the_binding_and_opens_a_new_session(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-mismatch")
    cwd = os.path.realpath(str(world.work))
    world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] = {
        "session_id": "acp-other-prompt",
        "cwd": cwd,
        "dirs_fingerprint": dirs_fingerprint([]),
        "prompt_fingerprint": "not-the-current-prompt",
        "mcp_fingerprint": "",
        "agy_version": "1.5.21",
    }
    world.write({"session_id": "acp-fresh-prompt"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    assert "session/resume" not in _methods(world.report())
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] is None


def test_clean_close_sends_session_close(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-close")
    world.write({"session_id": "acp-close"})
    ensure(world.agent)
    close_session(world.agent)
    closes = [item for item in world.report()["methods"] if item["method"] == "session/close"]
    assert len(closes) == 1
    assert closes[0]["params"]["sessionId"] == "acp-close"
    assert has_live(world.agent) is False


def test_stale_and_dead_children_skip_session_close(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-skip-close")
    world.write({"session_id": "acp-stale-close"})
    stale = ensure(world.agent).proc
    stale.stale = True
    close_session(world.agent)
    assert "session/close" not in _methods(world.report())

    world.write({"session_id": "acp-dead-close"})
    dead = ensure(world.agent).proc
    dead.popen.kill()
    dead.popen.wait(timeout=2)
    close_session(world.agent)
    assert "session/close" not in _methods(world.report())


def test_thought_level_override_is_sent_when_it_differs_from_the_suffix(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, model="gemini-3-pro-low")
    setattr(world.agent, "reasoning_config", {"effort": "max"})
    world.write({"session_id": "acp-thought"})
    proc = ensure(world.agent).proc
    assert _config_options(world.report()) == [("thought_level", "xhigh"), ("mode", "default")]
    assert proc.applied_thought_level == "xhigh"


def test_thought_level_override_is_skipped_when_the_suffix_already_matches(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, model="gemini-3-pro-xhigh")
    setattr(world.agent, "reasoning_config", {"effort": "max"})
    world.write({"session_id": "acp-thought-skip"})
    proc = ensure(world.agent).proc
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level is None


def test_default_mode_is_sent_once_then_only_changes(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-mode")
    world.write({"session_id": "acp-mode"})
    proc = ensure(world.agent).proc
    assert proc.applied_mode == "default"
    assert _config_options(world.report()) == [("mode", "default")]

    ensure(world.agent)
    assert _config_options(world.report()) == [("mode", "default")]

    setattr(world.agent, "acp_mode", "plan")
    ensure(world.agent)
    assert _config_options(world.report()) == [("mode", "default"), ("mode", "plan")]

    setattr(world.agent, "acp_mode", "")
    ensure(world.agent)
    assert _config_options(world.report()) == [
        ("mode", "default"),
        ("mode", "plan"),
        ("mode", "default"),
    ]


def test_resumed_proc_announces_default_even_after_plan(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-mode-resume")
    setattr(world.agent, "acp_mode", "plan")
    world.write({"session_id": "acp-mode-resume"})
    first = ensure(world.agent)
    assert _config_options(world.report()) == [("mode", "plan")]
    assert first.proc.applied_mode == "plan"
    assert session_proc.persist_binding(world.agent, first.proc) is True
    close_session(world.agent)

    setattr(world.agent, "acp_mode", "")
    world.write({"session_id": "acp-resume-unused"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert "session/resume" in _methods(world.report())
    assert resumed.proc is not first.proc
    # The child resumed in its own default mode only by assumption; Hermes says it once.
    assert _config_options(world.report()) == [("mode", "default")]
    assert resumed.proc.applied_mode == "default"

    ensure(world.agent)
    assert _config_options(world.report()) == [("mode", "default")]


def test_refused_set_config_option_is_not_recorded_and_is_retried(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path)
    setattr(world.agent, "reasoning_config", {"effort": "max"})
    setattr(world.agent, "acp_mode", "plan")
    world.write({
        "session_id": "acp-config-refused",
        "errors": {"session/set_config_option": {"code": -32601, "message": "unsupported"}},
    })
    proc = ensure(world.agent).proc
    assert proc.applied_thought_level is None
    assert proc.applied_mode is None

    ensure(world.agent)
    options = _config_options(world.report())
    assert options.count(("thought_level", "xhigh")) == 2
    assert options.count(("mode", "plan")) == 2
    assert proc.applied_thought_level is None
    assert proc.applied_mode is None


def test_compact_session_needs_a_live_child() -> None:
    assert session_proc.compact_session(Agent(session_id="sess-compact-none")) == {
        "compacted": False,
        "noop": True,
        "aborted": False,
        "headline": "Nothing to compact — no active Antigravity session yet.",
        "token_line": "",
        "note": "",
        "error": "no_live_session",
        "reply_text": "",
    }


def test_compact_session_prompts_and_updates_the_meter(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-compact")
    meter = _Meter()
    setattr(world.agent, "context_compressor", meter)
    world.write({
        "session_id": "acp-compact",
        "prompts": [{
            "updates_before": ["compacted"],
            "raw_updates_before": [{"sessionUpdate": "usage_update", "used": 640, "size": 8192}],
            "stopReason": "end_turn",
            "usage": {"inputTokens": 40, "outputTokens": 2, "totalTokens": 42},
        }],
    })
    ensure(world.agent)
    outcome = session_proc.compact_session(world.agent)
    assert outcome["compacted"] is True
    assert outcome["stop_reason"] == "end_turn"
    assert outcome["context_used"] == 640
    assert outcome["context_window"] == 8192
    assert _prompt_text(world.report()) == "/compact"
    assert meter.compression_count == 1
    assert meter.context_length == 8192
    assert meter.updates == [{"prompt_tokens": 640, "completion_tokens": 0, "total_tokens": 640}]


def test_raw_mcp_forwarding_defaults_off_and_opts_in(monkeypatch, tmp_path: Path) -> None:
    from session_config import ForwardedMcpConfig

    def _forbidden():
        raise AssertionError("load_forwarded_mcp_servers should not run when forward_mcp_servers is off")

    world = boot(monkeypatch, tmp_path, session_id="sess-mcp-off")
    monkeypatch.setattr(session_proc, "load_forwarded_mcp_servers", _forbidden)
    world.write({"session_id": "acp-mcp-off"})
    first = ensure(world.agent)
    assert first.proc.mcp_fingerprint == ""
    created = _params(world.report(), "session/new")
    assert len(created["mcpServers"]) == 1
    close_session(world.agent)

    forwarded = ForwardedMcpConfig(
        entries=({"name": "docs", "command": "run", "args": [], "env": []},),
        fingerprint="fp-docs",
        secrets=(),
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(session_proc, "load_forwarded_mcp_servers", lambda: forwarded)
    world.write({"session_id": "acp-mcp-on"})
    second = ensure(world.agent)
    assert second.proc.mcp_fingerprint == "fp-docs"
    created_on = _params(world.report(), "session/new")
    assert [item["name"] for item in created_on["mcpServers"]][1:] == ["docs"]
    assert session_proc._CLIENT_VERSION == "0.2.20"


def test_tool_guidance_included_for_live_bridge_and_reused_without_retiring(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-guidance-live", acquire=True)
    world.write({"initialize": _capabilities(True), "session_id": "acp-guidance-live"})
    first = ensure(world.agent)
    assert first.is_new_session is True
    assert first.proc.attachment["degraded"] is False
    assert first.proc.prompt_fingerprint == prompt_fingerprint(HERMES_TOOL_GUIDANCE)
    assert _params(world.report(), "session/new")["_meta"] == {
        "antigravity": {"systemPrompt": {"append": HERMES_TOOL_GUIDANCE}}
    }

    second = ensure(world.agent)
    assert second.proc is first.proc
    assert second.is_new_session is False
    assert world.spawns() == 1


def test_tool_guidance_omitted_for_degraded_attach(monkeypatch, tmp_path: Path) -> None:
    empty_world = boot(
        monkeypatch, tmp_path, name="degraded-empty", session_id="sess-degraded-empty", acquire=False
    )
    empty_world.write({"initialize": _capabilities(True), "session_id": "acp-degraded-empty"})
    first_empty = ensure(empty_world.agent)
    assert first_empty.proc.attachment["degraded"] is True
    assert first_empty.proc.prompt_fingerprint == ""
    assert "_meta" not in _params(empty_world.report(), "session/new")
    assert ensure(empty_world.agent).proc is first_empty.proc
    assert empty_world.spawns() == 1

    prompt_world = boot(
        monkeypatch, tmp_path, name="degraded-prompt", session_id="sess-degraded-prompt", acquire=False
    )
    setattr(prompt_world.agent, "_cached_system_prompt", "You are Hermes.")
    prompt_world.write({"initialize": _capabilities(True), "session_id": "acp-degraded-prompt"})
    first_prompt = ensure(prompt_world.agent)
    assert first_prompt.proc.attachment["degraded"] is True
    assert first_prompt.proc.prompt_fingerprint == prompt_fingerprint("You are Hermes.")
    created_meta = _params(prompt_world.report(), "session/new")["_meta"]
    assert created_meta == {"antigravity": {"systemPrompt": {"append": "You are Hermes."}}}
    assert HERMES_TOOL_GUIDANCE not in created_meta["antigravity"]["systemPrompt"]["append"]
    assert ensure(prompt_world.agent).proc is first_prompt.proc
    assert prompt_world.spawns() == 1
    assert session_proc._should_include_tool_guidance(None) is False


def test_binding_helpers_need_a_persisted_session() -> None:
    proc = session_proc.Proc(popen=_Live(), client=None, cwd="/tmp", dirs_fingerprint="fp")
    assert session_proc.persist_binding(Agent(session_id="sess-empty"), proc) is False

    blank = Agent(session_id="   ")
    assert session_proc.persist_binding(blank, proc) is False
    assert session_proc.clear_binding(blank) is False
    assert blank.session_db.calls == []


def _sample_session_models() -> dict:
    return {
        "availableModels": [
            {"modelId": "gemini-4-neon-low", "name": "Gemini 4 Neon (Low)"},
            {"modelId": "gemini-4-neon-medium", "name": "Gemini 4 Neon (Medium)"},
            {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"},
            {"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"},
            {"modelId": "claude-sonnet-5-5-low", "name": "Claude Sonnet 5.5 (Low)"},
            {"modelId": "claude-sonnet-5-5-medium", "name": "Claude Sonnet 5.5 (Medium)"},
            {"modelId": "claude-sonnet-5-5-high", "name": "Claude Sonnet 5.5 (High)"},
            {"modelId": "gemini-pro-orchestrator", "name": "Orchestrator"},
        ]
    }


def _set_model_ids(report: dict) -> list[str]:
    return [
        str((item.get("params") or {}).get("modelId") or "")
        for item in report.get("methods") or []
        if item.get("method") == "session/set_model"
    ]


def test_bare_model_defaults_to_high_and_clamps_per_family(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-bare", model="gemini-4-neon")
    world.write({"session_id": "acp-bare", "session_models": _sample_session_models()})
    proc = ensure(world.agent).proc
    assert _set_model_ids(world.report()) == ["gemini-4-neon-high"]
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level == "high"

    # Explicit xhigh on Neon uses gemini-4-neon-xhigh in one RPC.
    setattr(world.agent, "reasoning_config", {"effort": "xhigh"})
    ensure(world.agent)
    assert _set_model_ids(world.report()) == ["gemini-4-neon-high", "gemini-4-neon-xhigh"]
    assert proc.applied_thought_level == "xhigh"

    # Switching to Claude while xhigh is still set clamps to high (never sends xhigh).
    world.agent.model = "claude-sonnet-5-5"
    ensure(world.agent)
    assert _set_model_ids(world.report())[-1] == "claude-sonnet-5-5-high"
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level == "high"

    # Disabling reasoning selects lowest supported level.
    setattr(world.agent, "reasoning_config", {"enabled": False})
    ensure(world.agent)
    assert _set_model_ids(world.report())[-1] == "claude-sonnet-5-5-low"
    assert proc.applied_thought_level == "low"

    # Unsuffixed orchestrator sends bare id and no thought_level even when effort is set.
    setattr(world.agent, "reasoning_config", {"effort": "xhigh"})
    world.agent.model = "gemini-pro-orchestrator"
    ensure(world.agent)
    assert _set_model_ids(world.report())[-1] == "gemini-pro-orchestrator"
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level is None


def test_legacy_suffixed_model_preserves_suffix_unless_overridden(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-legacy", model="gemini-4-neon-low")
    world.write({"session_id": "acp-legacy", "session_models": _sample_session_models()})
    proc = ensure(world.agent).proc
    assert _set_model_ids(world.report()) == ["gemini-4-neon-low"]
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level is None

    setattr(world.agent, "reasoning_config", {"effort": "medium"})
    ensure(world.agent)
    assert _set_model_ids(world.report()) == ["gemini-4-neon-low", "gemini-4-neon-medium"]
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level == "medium"


def test_bare_model_without_session_models_sets_default_high_thought_level(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-bare-nomodels", model="gemini-3-pro")
    world.write({"session_id": "acp-bare-nomodels"})
    proc = ensure(world.agent).proc
    assert _set_model_ids(world.report()) == ["gemini-3-pro"]
    assert _config_options(world.report()) == [("thought_level", "high"), ("mode", "default")]
    assert proc.applied_thought_level == "high"

    # Repeated turn with unchanged bare model/effort does not spam thought_level.
    ensure(world.agent)
    assert _config_options(world.report()) == [("thought_level", "high"), ("mode", "default")]

    # Changing reasoning effort updates thought_level on the warm child.
    setattr(world.agent, "reasoning_config", {"effort": "low"})
    ensure(world.agent)
    assert _config_options(world.report()) == [
        ("thought_level", "high"),
        ("mode", "default"),
        ("thought_level", "low"),
    ]
    assert proc.applied_thought_level == "low"


def test_set_model_fallback_applies_default_high_and_omits_orchestrator_thought_level(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fb-bare", model="gemini-4-neon")
    world.write({
        "session_id": "acp-fb-bare",
        "session_models": _sample_session_models(),
        "errors": {"session/set_model": {"code": -32601, "message": "unsupported"}},
    })
    proc = ensure(world.agent).proc
    assert _config_options(world.report()) == [
        ("model", "gemini-4-neon"),
        ("thought_level", "high"),
        ("mode", "default"),
    ]
    assert proc.applied_thought_level == "high"

    world.agent.model = "gemini-pro-orchestrator"
    setattr(world.agent, "reasoning_config", {"effort": "xhigh"})
    ensure(world.agent)
    assert _config_options(world.report()) == [
        ("model", "gemini-4-neon"),
        ("thought_level", "high"),
        ("mode", "default"),
        ("model", "gemini-pro-orchestrator"),
    ]
    assert proc.applied_thought_level is None


def test_suffixed_model_reapplies_thought_level_override_on_reuse(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-reuse-override", model="gemini-3-pro-low")
    setattr(world.agent, "reasoning_config", {"effort": "max"})
    world.write({"session_id": "acp-reuse-override"})
    proc = ensure(world.agent).proc
    assert _config_options(world.report()) == [("thought_level", "xhigh"), ("mode", "default")]
    assert proc.applied_thought_level == "xhigh"

    # Re-sending session/set_model("gemini-3-pro-low") resets agy's thought_level to low,
    # so the override must be re-applied on the second turn.
    ensure(world.agent)
    assert _config_options(world.report()) == [
        ("thought_level", "xhigh"),
        ("mode", "default"),
        ("thought_level", "xhigh"),
    ]
    assert proc.applied_thought_level == "xhigh"


def test_bare_model_family_change_invalidates_cached_thought_level(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fam-switch", model="gemini-3-pro")
    setattr(world.agent, "reasoning_config", {"effort": "low"})
    world.write({"session_id": "acp-fam-switch"})
    proc = ensure(world.agent).proc
    assert _config_options(world.report()) == [("thought_level", "low"), ("mode", "default")]
    assert proc.applied_thought_level == "low"

    # Switching to another bare family with the same explicit effort must reapply
    # thought_level because session/set_model can restore the new family's default.
    world.agent.model = "claude-4-sonnet"
    ensure(world.agent)
    assert _config_options(world.report()) == [
        ("thought_level", "low"),
        ("mode", "default"),
        ("thought_level", "low"),
    ]
    assert proc.applied_thought_level == "low"


def test_live_session_models_match_mixed_case_family_queries(
    monkeypatch, tmp_path: Path
) -> None:
    mixed_models = {
        "availableModels": [
            {"modelId": "Gemini-X-Low", "name": "Gemini X (Low)"},
            {"modelId": "Gemini-X-High", "name": "Gemini X (High)"},
            {"modelId": "Orch-Alpha", "name": "Orch Alpha"},
        ]
    }
    world = boot(monkeypatch, tmp_path, session_id="sess-mixed-case", model="gemini-x")
    setattr(world.agent, "reasoning_config", {"effort": "xhigh"})
    world.write({"session_id": "acp-mixed-case", "session_models": mixed_models})
    proc = ensure(world.agent).proc
    # Clamps xhigh -> high via casefolded family_efforts and sends exact advertised modelId.
    assert _set_model_ids(world.report()) == ["Gemini-X-High"]
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level == "high"

    world.agent.model = "GEMINI-X-LOW"
    setattr(world.agent, "reasoning_config", None)
    ensure(world.agent)
    assert _set_model_ids(world.report())[-1] == "Gemini-X-Low"
    assert _config_options(world.report()) == [("mode", "default")]

    world.agent.model = "ORCH-ALPHA"
    setattr(world.agent, "reasoning_config", {"effort": "xhigh"})
    ensure(world.agent)
    assert _set_model_ids(world.report())[-1] == "Orch-Alpha"
    assert _config_options(world.report()) == [("mode", "default")]
    assert proc.applied_thought_level is None


def test_close_all_default_force_reaps_active_turn_immediately(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-force-reap")
    world.write({"session_id": "acp-force-reap", "hang_on": ["session/prompt"]})
    proc = ensure(world.agent).proc
    holder: dict = {}

    def run() -> None:
        try:
            prompt(world.agent, proc, "hi", timeout=5)
        except Exception as exc:
            holder["err"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda report: "session/prompt" in _methods(report))

    session_proc.close_all()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert holder.get("err") is not None
    assert has_live(world.agent) is False
    assert proc.popen.poll() is not None
    assert proc.reaped is True
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_direct_prompt_and_compact_session_protected_from_deferred_unload(
    monkeypatch, tmp_path: Path
) -> None:
    # 1. Direct prompt() call
    world = boot(monkeypatch, tmp_path, name="direct-prompt", session_id="sess-direct-prompt")
    world.write({
        "session_id": "acp-direct-prompt",
        "prompts": [{
            "updates_before": ["Hello "],
            "updates_after": ["direct"],
            "permission": {
                "id": 9201,
                "toolCall": {"name": "read_file", "kind": "read", "rawInput": {"path": "a.txt"}},
                "options": PERMISSION_OPTIONS,
            },
            "stopReason": "end_turn",
        }],
    })
    proc = ensure(world.agent).proc
    entered = threading.Event()
    release = threading.Event()

    def gated_decide(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_prompt() -> None:
        try:
            box["result"] = prompt(world.agent, proc, "hi", timeout=8)
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_prompt)
    thread.start()
    assert entered.wait(8)

    started = time.monotonic()
    session_proc.close_all(defer_active=True)
    assert time.monotonic() - started < 2.0
    assert has_live(world.agent) is True
    assert proc.popen.poll() is None
    assert proc.retire_on_idle is True
    assert proc.stale is False

    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["final_response"] == "Hello direct"
    assert has_live(world.agent) is False
    assert proc.popen.poll() is not None
    assert proc.reaped is True
    assert "session/close" in _methods(world.report())
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]

    # 2. Direct compact_session() call
    cworld = boot(monkeypatch, tmp_path, name="direct-compact", session_id="sess-direct-compact")
    meter = _Meter()
    setattr(cworld.agent, "context_compressor", meter)
    cworld.write({
        "session_id": "acp-direct-compact",
        "prompts": [{
            "updates_before": ["compacted"],
            "raw_updates_after": [{"sessionUpdate": "usage_update", "used": 320, "size": 4096}],
            "permission": {
                "id": 9202,
                "toolCall": {"name": "read_file", "kind": "read", "rawInput": {"path": "b.txt"}},
                "options": PERMISSION_OPTIONS,
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 20, "outputTokens": 2, "totalTokens": 22},
        }],
    })
    cproc = ensure(cworld.agent).proc
    entered.clear()
    release.clear()
    cbox: dict = {}

    def run_compact() -> None:
        try:
            cbox["result"] = session_proc.compact_session(cworld.agent, timeout=8)
        except Exception as exc:
            cbox["error"] = exc

    cthread = threading.Thread(target=run_compact)
    cthread.start()
    assert entered.wait(8)

    started = time.monotonic()
    session_proc.close_all(defer_active=True)
    assert time.monotonic() - started < 2.0
    assert has_live(cworld.agent) is True
    assert cproc.popen.poll() is None
    assert cproc.retire_on_idle is True

    release.set()
    cthread.join(timeout=8)
    assert not cthread.is_alive()
    assert cbox.get("error") is None
    assert cbox["result"]["compacted"] is True
    assert meter.compression_count == 1
    assert meter.context_length == 4096
    assert has_live(cworld.agent) is False
    assert cproc.popen.poll() is not None
    assert cproc.reaped is True
    assert cworld.mcp.releases == 1
    assert cworld.mcp.unregisters == [cworld.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_deferred_unload_racing_during_spawn_reaps_on_turn_exit(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-spawn-race")
    world.write({
        "session_id": "acp-spawn-race",
        "prompts": [{"updates_before": ["spawned-ok"], "stopReason": "end_turn"}],
    })
    real_spawn = session_proc._spawn
    entered = threading.Event()
    release = threading.Event()

    def gated_spawn(*args, **kwargs):
        entered.set()
        assert release.wait(8)
        return real_spawn(*args, **kwargs)

    monkeypatch.setattr(session_proc, "_spawn", gated_spawn)
    box: dict = {}

    def run_turn_body() -> None:
        try:
            with session_proc.active_turn(world.agent):
                ensured = ensure(world.agent)
                box["proc"] = ensured.proc
                box["retire_after_start"] = ensured.proc.retire_on_idle
                box["stale_after_start"] = ensured.proc.stale
                box["outcome"] = prompt(world.agent, ensured.proc, "hi", timeout=8)
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_turn_body)
    thread.start()
    assert entered.wait(8)

    started = time.monotonic()
    session_proc.close_all(defer_active=True)
    assert time.monotonic() - started < 2.0

    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["retire_after_start"] is True
    assert box["stale_after_start"] is False
    assert box["outcome"]["final_response"] == "spawned-ok"
    assert has_live(world.agent) is False
    assert box["proc"].popen.poll() is not None
    assert box["proc"].reaped is True
    assert "session/close" in _methods(world.report())
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_repeated_deferred_unload_while_draining_and_fresh_turn_reuse(
    monkeypatch, tmp_path: Path
) -> None:
    tracker = _GuardTracker(session_proc._GUARD)
    guarded = _GuardedProcs(tracker)
    monkeypatch.setattr(session_proc, "_GUARD", tracker)
    monkeypatch.setattr(session_proc, "_PROCS", guarded)
    world = boot(monkeypatch, tmp_path, session_id="sess-repeat-unload")
    world.write({
        "session_id": "acp-repeat",
        "prompts": [
            {
                "updates_before": ["first"],
                "permission": {
                    "id": 9250,
                    "toolCall": {"name": "read_file", "kind": "read", "rawInput": {"path": "a.txt"}},
                    "options": PERMISSION_OPTIONS,
                },
                "stopReason": "end_turn",
            },
            {"updates_before": ["second"], "stopReason": "end_turn"},
            {"updates_before": ["third"], "stopReason": "end_turn"},
        ],
    })
    entered = threading.Event()
    release = threading.Event()
    real_decide = session_proc.decide

    def gated_decide(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(8)
            return {"outcome": {"outcome": "selected", "optionId": "allow"}}
        return real_decide(*args, **kwargs)

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_first() -> None:
        try:
            with session_proc.active_turn(world.agent):
                p = ensure(world.agent).proc
                box["first_proc"] = p
                box["first_out"] = prompt(world.agent, p, "one", timeout=8)
        except Exception as exc:
            box["error"] = exc

    try:
        t = threading.Thread(target=run_first)
        t.start()
        assert entered.wait(8)

        # Repeated deferred unloads while the turn is STILL draining.
        session_proc.close_all(defer_active=True)
        session_proc.close_all(defer_active=True)
        assert has_live(world.agent) is True

        release.set()
        t.join(timeout=8)
        assert not t.is_alive()
        assert box.get("error") is None
        first_proc = box["first_proc"]
        assert box["first_out"]["final_response"] == "first"
        assert has_live(world.agent) is False
        assert first_proc.popen.poll() is not None
        assert first_proc.reaped is True
        assert session_proc._DETACHED_PROCS == set()
        assert session_proc._DETACHED_BY_KEY == {}
        assert session_proc._ACTIVE_KEYS == {}

        # Another idle deferred unload when nothing is mapped is a clean no-op.
        session_proc.close_all(defer_active=True)

        # Subsequent fresh turns on the same module stay live and reuse normally.
        world.write({
            "session_id": "acp-repeat-2",
            "prompts": [
                {"updates_before": ["fresh-1"], "stopReason": "end_turn"},
                {"updates_before": ["fresh-2"], "stopReason": "end_turn"},
            ],
        })
        with session_proc.active_turn(world.agent):
            second_proc = ensure(world.agent).proc
            assert prompt(world.agent, second_proc, "two", timeout=5)["final_response"] == "fresh-1"
        assert has_live(world.agent) is True
        assert second_proc is not first_proc
        assert second_proc.retire_on_idle is False
        assert second_proc.stale is False

        with session_proc.active_turn(world.agent):
            third_proc = ensure(world.agent).proc
            assert third_proc is second_proc
            assert prompt(world.agent, third_proc, "three", timeout=5)["final_response"] == "fresh-2"
        assert has_live(world.agent) is True
        assert world.spawns() == 2
    finally:
        session_proc.close_all()


def test_deferred_unload_is_nonblocking_when_idle_child_hangs_on_session_close(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-slow-close")
    world.write({"session_id": "acp-slow-close", "hang_on": ["session/close"]})
    monkeypatch.setattr(session_proc, "SESSION_CLOSE_TIMEOUT", 2.0)
    monkeypatch.setattr(session_proc, "REAP_WAIT_SECONDS", 1.0)
    proc = ensure(world.agent).proc
    assert has_live(world.agent) is True

    t0 = time.monotonic()
    session_proc.close_all(defer_active=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert has_live(world.agent) is False
    assert proc.retire_on_idle is True

    # Force close_all() waits for the already-running background idle reap to finish.
    session_proc.close_all()
    assert proc.reaped is True
    assert proc.reap_done.is_set() is True
    assert proc.popen.poll() is not None
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]


def test_deferred_unload_does_not_block_on_held_session_key_lock(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-locked-key")
    world.write({"session_id": "acp-locked-key"})
    proc = ensure(world.agent).proc
    key = session_proc._map_key(world.agent)
    held = threading.Event()
    release = threading.Event()

    def hold_lock() -> None:
        with session_proc._hold_key(key):
            held.set()
            assert release.wait(8)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert held.wait(8)
    try:
        t0 = time.monotonic()
        session_proc.close_all(defer_active=True)
        assert time.monotonic() - t0 < 0.5
        assert has_live(world.agent) is False
        assert proc.reap_done.wait(timeout=8)
        assert proc.popen.poll() is not None
    finally:
        release.set()
        holder.join(timeout=8)
        session_proc.close_all()


def test_delayed_turn_exit_reaper_never_reaps_fresh_replacement(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-delayed-reap")
    world.write({
        "session_id": "acp-delayed",
        "prompts": [
            {"updates_before": ["turn-a"], "stopReason": "end_turn"},
            {"updates_before": ["turn-b"], "stopReason": "end_turn"},
        ],
    })
    real_reap = session_proc._reap_proc
    reap_entered = threading.Event()
    reap_release = threading.Event()
    box: dict = {}

    def gated_reap(agent, proc, *, claimed=False):
        if proc is box.get("proc_a"):
            reap_entered.set()
            assert reap_release.wait(8)
        return real_reap(agent, proc, claimed=claimed)

    monkeypatch.setattr(session_proc, "_reap_proc", gated_reap)

    def run_turn_a() -> None:
        try:
            with session_proc.active_turn(world.agent):
                proc_a = ensure(world.agent).proc
                box["proc_a"] = proc_a
                session_proc.close_all(defer_active=True)
                box["out_a"] = prompt(world.agent, proc_a, "a", timeout=8)
        except Exception as exc:
            box["err_a"] = exc

    try:
        thread_a = threading.Thread(target=run_turn_a)
        thread_a.start()
        assert reap_entered.wait(8)

        # While Turn A is paused before reaping P, Turn B spawns and finishes on healthy Q.
        with session_proc.active_turn(world.agent):
            proc_b = ensure(world.agent).proc
            assert proc_b is not box["proc_a"]
            assert proc_b.retire_on_idle is False
            out_b = prompt(world.agent, proc_b, "b", timeout=8)
            assert out_b["final_response"] == "turn-a"

        assert has_live(world.agent) is True
        assert session_proc._lookup(world.agent) is proc_b

        # Now let Turn A finish reaping P: Q must remain untouched and live.
        reap_release.set()
        thread_a.join(timeout=8)
        assert not thread_a.is_alive()
        assert box.get("err_a") is None
        assert box["proc_a"].reaped is True
        assert box["proc_a"].popen.poll() is not None
        assert has_live(world.agent) is True
        assert session_proc._lookup(world.agent) is proc_b
        assert proc_b.popen.poll() is None
        assert proc_b.reaped is False
    finally:
        reap_release.set()
        session_proc.close_all()


def test_compact_session_atomic_pin_survives_concurrent_deferred_unload(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-compact-race")
    meter = _Meter()
    setattr(world.agent, "context_compressor", meter)
    world.write({
        "session_id": "acp-compact-race",
        "prompts": [{
            "updates_before": ["compacted-ok"],
            "raw_updates_after": [{"sessionUpdate": "usage_update", "used": 256, "size": 4096}],
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16},
        }],
    })
    proc = ensure(world.agent).proc
    real_alive = session_proc._alive
    fired = False

    def unload_on_first_alive(target):
        nonlocal fired
        if target is proc and not fired:
            fired = True
            session_proc.close_all(defer_active=True)
        return real_alive(target)

    monkeypatch.setattr(session_proc, "_alive", unload_on_first_alive)

    result = session_proc.compact_session(world.agent, timeout=8)
    assert fired is True
    assert result["compacted"] is True
    assert meter.compression_count == 1
    assert meter.context_length == 4096
    assert has_live(world.agent) is False
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert "session/close" in _methods(world.report())
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_detached_active_proc_reached_by_force_close_all(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-force")
    world.write({
        "session_id": "acp-detached-force",
        "hang_on": ["session/prompt"],
    })
    prompt_started = threading.Event()
    box: dict = {}

    def run_turn_a() -> None:
        try:
            with session_proc.active_turn(world.agent):
                p = ensure(world.agent).proc
                box["proc_a"] = p
                prompt_started.set()
                prompt(world.agent, p, "hang", timeout=8)
        except Exception as exc:
            box["err_a"] = exc

    thread_a = threading.Thread(target=run_turn_a)
    thread_a.start()
    assert prompt_started.wait(8)
    world.wait(lambda report: "session/prompt" in _methods(report), timeout=8)
    proc_a = box["proc_a"]

    # Deferred unload marks proc_a retiring; overlapping ensure() detaches proc_a and publishes proc_b.
    session_proc.close_all(defer_active=True)
    proc_b = ensure(world.agent).proc
    assert proc_b is not proc_a
    assert proc_a.popen.poll() is None
    assert proc_a in session_proc._DETACHED_PROCS
    assert proc_a in session_proc._DETACHED_BY_KEY[session_proc._map_key(world.agent)]

    # Force close_all() must reap BOTH mapped proc_b and detached active proc_a.
    session_proc.close_all()
    thread_a.join(timeout=8)
    assert not thread_a.is_alive()
    assert proc_a.popen.poll() is not None
    assert proc_b.popen.poll() is not None
    assert proc_a.reaped is True
    assert proc_b.reaped is True
    assert has_live(world.agent) is False
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_nested_active_turn_across_reload_reaps_on_outermost_exit(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-nested-reload")
    world.write({
        "session_id": "acp-nested-reload",
        "prompts": [{"updates_before": ["nested-ok"], "stopReason": "end_turn"}],
    })
    with session_proc.active_turn(world.agent):
        proc = ensure(world.agent).proc
        assert proc.active_turns == 1
        with session_proc.active_turn(world.agent, proc=proc):
            assert proc.active_turns == 2
            session_proc.close_all(defer_active=True)
            assert proc.retire_on_idle is True
            assert proc.stale is False
            assert has_live(world.agent) is True
        # Still inside outer active_turn: proc must stay alive until outer exits.
        assert proc.active_turns == 1
        assert has_live(world.agent) is True
        assert proc.popen.poll() is None
    # Outer exited: proc is reaped cleanly.
    assert has_live(world.agent) is False
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert "session/close" in _methods(world.report())
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._ACTIVE_KEYS == {}


def _bootstrap_secret_from_attachment(att: dict | None) -> str:
    assert isinstance(att, dict)
    for item in att.get("entry", {}).get("env") or []:
        if item.get("name") == "HERMES_DELEGATED_MCP_BOOTSTRAP":
            return str(item["value"])
    raise AssertionError("bootstrap secret missing from attachment")


def test_overlapping_replacement_preserves_real_uds_bootstrap_until_last_child_reaps(
    monkeypatch, tmp_path: Path
) -> None:
    from agent.transports import delegated_mcp_uds as uds

    world = boot(monkeypatch, tmp_path, session_id="sess-real-uds-overlap")
    world.write({
        "session_id": "acp-uds-overlap",
        "prompts": [
            {
                "updates_before": ["turn-a"],
                "permission": {
                    "id": 9401,
                    "toolCall": {"name": "read_file", "kind": "read", "rawInput": {"path": "u.txt"}},
                    "options": PERMISSION_OPTIONS,
                },
                "stopReason": "end_turn",
            },
        ],
    })
    monkeypatch.setattr(mcp_attach, "register_child", uds.register_child)
    monkeypatch.setattr(mcp_attach, "unregister_child", uds.unregister_child)
    monkeypatch.setattr(session_proc, "unregister_child", uds.unregister_child)

    entered = threading.Event()
    release = threading.Event()

    def gated_decide(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_turn_a() -> None:
        try:
            with session_proc.active_turn(world.agent):
                proc_p = ensure(world.agent).proc
                box["proc_p"] = proc_p
                box["out_a"] = prompt(world.agent, proc_p, "from-a", timeout=8)
        except Exception as exc:
            box["err_a"] = exc

    try:
        t_a = threading.Thread(target=run_turn_a)
        t_a.start()
        assert entered.wait(8)
        proc_p = box["proc_p"]
        p_secret = _bootstrap_secret_from_attachment(proc_p.attachment)
        assert uds._match_bootstrap(p_secret) is world.agent

        # Deferred unload marks P retiring; overlapping ensure() on the same agent
        # detaches P and spawns replacement Q with its own real UDS bootstrap.
        session_proc.close_all(defer_active=True)
        world.write({"session_id": "acp-uds-replacement"})
        proc_q = ensure(world.agent).proc
        assert proc_q is not proc_p
        q_secret = _bootstrap_secret_from_attachment(proc_q.attachment)
        assert q_secret != p_secret
        assert uds._match_bootstrap(q_secret) is world.agent

        # P finishes and reaps BEFORE Q's bridge handshake: Q's bootstrap must survive.
        release.set()
        t_a.join(timeout=8)
        assert not t_a.is_alive()
        assert box.get("err_a") is None
        assert proc_p.reaped is True
        assert proc_p.popen.poll() is not None
        assert uds._match_bootstrap(q_secret) is world.agent

        # Once Q reaps, all UDS registration rows for world.agent are removed.
        close_session(world.agent, proc=proc_q)
        assert proc_q.reaped is True
        assert proc_q.popen.poll() is not None
        with uds._state:
            remaining = [row for row in uds._children if row[2] is world.agent]
        assert remaining == []
        assert uds._match_bootstrap(q_secret) is None
    finally:
        release.set()
        session_proc.close_all()
        uds.unregister_child(world.agent)


def test_force_close_all_takes_over_queued_background_batch_and_reaps_all_children(
    monkeypatch, tmp_path: Path
) -> None:
    home = tmp_path / "batch-home"
    work = tmp_path / "batch-work"
    probe = McpProbe(acquire=True, bridge=str(tmp_path / "batch.sock"))
    slot: dict[str, str | None] = {"bin": None}
    worlds = []
    procs = []
    for idx in range(3):
        w = boot(
            monkeypatch,
            tmp_path,
            name=f"batch-{idx}",
            session_id=f"sess-batch-{idx}",
            home=home,
            work=work,
            mcp=probe,
            slot=slot,
            activate_which=(idx == 0),
        )
        w.write({"session_id": f"acp-batch-{idx}"})
        w.activate()
        worlds.append(w)
        procs.append(ensure(w.agent).proc)

    for w in worlds:
        assert has_live(w.agent) is True

    real_reap = session_proc._reap_proc
    caller_thread_name = threading.current_thread().name
    reap_lock = threading.Lock()
    reap_log: list[tuple[session_proc.Proc, str]] = []
    first_entered = threading.Event()
    release_first = threading.Event()
    first_proc_box: list[session_proc.Proc] = []
    taken_over_by_caller: list[session_proc.Proc] = []

    def wrapped_reap(agent, proc, *, claimed=False):
        tname = threading.current_thread().name
        is_first_bg = False
        with reap_lock:
            reap_log.append((proc, tname))
            if tname == "hermes-agy-unload-reap" and not first_proc_box:
                first_proc_box.append(proc)
                is_first_bg = True
        if is_first_bg:
            first_entered.set()
            assert release_first.wait(timeout=5.0), "background reap was not released"
        real_reap(agent, proc, claimed=claimed)
        if tname == caller_thread_name:
            with reap_lock:
                taken_over_by_caller.append(proc)
                if len(taken_over_by_caller) == 2:
                    release_first.set()

    monkeypatch.setattr(session_proc, "_reap_proc", wrapped_reap)

    try:
        t0 = time.monotonic()
        session_proc.close_all(defer_active=True)
        assert time.monotonic() - t0 < 0.2
        for w in worlds:
            assert has_live(w.agent) is False

        assert first_entered.wait(timeout=2.0)
        first_proc = first_proc_box[0]
        reaped_so_far = [p for p in procs if p.reaped]
        queued_procs = [p for p in procs if not p.reaped]
        assert reaped_so_far == [first_proc]
        assert len(queued_procs) == 2
        assert first_proc.reap_done.is_set() is False
        assert all(p.popen.poll() is None for p in procs)

        # Force-close on the caller thread must take over the 2 queued procs while
        # the background worker is still blocked on the 1st proc (release_first is
        # only set after both queued procs are reaped by the caller thread), and
        # must wait for the 1st proc's reap_done before returning.
        session_proc.close_all(defer_active=False)
        assert release_first.is_set() is True
        assert set(taken_over_by_caller) == set(queued_procs)
        assert len(reap_log) == 3
        assert {p for p, t in reap_log if t == "hermes-agy-unload-reap"} == {first_proc}
        assert {p for p, t in reap_log if t == caller_thread_name} == set(queued_procs)
        for proc in procs:
            assert proc.reap_done.is_set() is True
            assert proc.reaped is True
            assert proc.popen.poll() is not None
        assert session_proc._DETACHED_PROCS == set()
        assert session_proc._DETACHED_BY_KEY == {}
        assert probe.releases == 3
        assert len(probe.unregisters) == 3
    finally:
        release_first.set()


def test_force_close_all_fallback_terminates_live_proc_when_reap_done_times_out(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-reap-timeout-fallback")
    world.write({"session_id": "acp-reap-timeout-fallback"})
    monkeypatch.setattr(session_proc, "REAP_WAIT_SECONDS", 0.2)
    proc = ensure(world.agent).proc
    assert proc.popen.poll() is None

    waited: list[float | None] = []

    class _NeverDoneEvent:
        def is_set(self) -> bool:
            return False

        def set(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> bool:
            waited.append(timeout)
            return False

    proc.reap_done = _NeverDoneEvent()  # type: ignore[assignment]
    key = session_proc._map_key(world.agent)
    with session_proc._GUARD:
        session_proc._PROCS.pop(key, None)
        proc.reaped = True
        session_proc._DETACHED_PROCS.add(proc)

    try:
        session_proc.close_all(defer_active=False)
        assert waited
        assert proc.popen.poll() is not None
    finally:
        with session_proc._GUARD:
            session_proc._DETACHED_PROCS.discard(proc)
        if proc.child_registered:
            proc.child_registered = False
            mcp_attach.release_child_registration(world.agent, unregister_fn=session_proc.unregister_child)
        if isinstance(proc.attachment, dict):
            mcp_attach.release_acquired(proc.attachment)


def test_close_session_proc_argument_targets_exact_identity_only(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-close-identity")
    world.write({"session_id": "acp-close-identity-1"})
    proc_a = ensure(world.agent).proc
    with session_proc.active_turn(world.agent, proc=proc_a):
        session_proc.close_all(defer_active=True)
        world.write({"session_id": "acp-close-identity-2"})
        proc_b = ensure(world.agent).proc
        assert proc_b is not proc_a
        # Identity-scoped close on proc_a must never touch replacement proc_b.
        close_session(world.agent, proc=proc_a)
        assert proc_a.reaped is True
        assert proc_a.popen.poll() is not None
        assert has_live(world.agent) is True
        assert session_proc._lookup(world.agent) is proc_b
        assert proc_b.reaped is False
        assert proc_b.popen.poll() is None
    # Key-wide close_session(agent) still force-closes the currently mapped proc_b.
    close_session(world.agent)
    assert has_live(world.agent) is False
    assert proc_b.reaped is True
    assert proc_b.popen.poll() is not None


def test_activity_bounds_and_prompt_honor_configured_timeouts(monkeypatch) -> None:
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 2700.0)
    assert session_proc._activity_bounds(300.0) == (300.0, 2700.0)
    assert session_proc._activity_bounds(3600.0) == (3600.0, 3600.0)
    # Direct short test timeouts still keep exact idle * 4.0 ceiling when allow_short_shortcut=True.
    assert session_proc._activity_bounds(0.3) == (0.3, 1.2)
    # Explicit max_timeout or production config (allow_short_shortcut=False) honors prompt_max_timeout even <10s.
    assert session_proc._activity_bounds(5.0, max_timeout=600.0) == (5.0, 600.0)
    assert session_proc._activity_bounds(5.0, max_timeout=1.0) == (5.0, 5.0)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, 2700.0)
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 1.0)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, 5.0)
    # Monkeypatching PROMPT_MAX_TIMEOUT takes precedence over plugin config and applies even <10s.
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", 900.0)
    assert session_proc._activity_bounds(300.0) == (300.0, 900.0)
    assert session_proc._activity_bounds(5.0) == (5.0, 900.0)


def test_activity_bounds_treat_zero_and_unusable_ceilings_as_off(monkeypatch) -> None:
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 0.0)
    assert session_proc._activity_bounds(300.0) == (300.0, None)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, None)
    assert session_proc._activity_bounds(300.0, max_timeout=0.0) == (300.0, None)
    assert session_proc._activity_bounds(5.0, max_timeout=0.0) == (5.0, None)
    for off in (0, 0.0, "0", "0.0", -1.0, float("nan"), float("inf"), True, False, "", None):
        assert session_proc._activity_bounds(300.0, max_timeout=off) == (300.0, None)  # pyright: ignore[reportArgumentType]
    # A patched constant that differs from the default is honored directly; a
    # non-positive or non-finite patch disables the ceiling entirely.
    monkeypatch.setattr(session_proc, "_DEFAULT_PROMPT_MAX_TIMEOUT", 1800.0)
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", 0.0)
    assert session_proc._activity_bounds(300.0) == (300.0, None)
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", float("nan"))
    assert session_proc._activity_bounds(300.0) == (300.0, None)
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", -30.0)
    assert session_proc._activity_bounds(300.0) == (300.0, None)


def test_resolve_configured_max_timeout_off_and_patched(monkeypatch) -> None:
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 0.0)
    assert session_proc.resolve_configured_max_timeout() == 0.0
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", 600.0)
    assert session_proc.resolve_configured_max_timeout() == 600.0
    for unusable in (0.0, -5.0, float("nan"), float("inf"), True, None, "abc"):
        monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", unusable)
        assert session_proc.resolve_configured_max_timeout() == 0.0


def test_false_prompt_max_timeout_patch_beats_positive_plugin_config(monkeypatch) -> None:
    """``PROMPT_MAX_TIMEOUT = False`` equals 0.0 but must disable, not fall through."""

    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 2700.0)
    assert session_proc._activity_bounds(300.0) == (300.0, 2700.0)
    assert session_proc.resolve_configured_max_timeout() == 2700.0
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", False)
    assert session_proc.resolve_configured_max_timeout() == 0.0
    assert session_proc._activity_bounds(300.0) == (300.0, None)
    # ``idle < 10s`` must not fall back to the legacy idle * 4.0 shortcut either.
    assert session_proc._activity_bounds(5.0) == (5.0, None)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, None)
    # ``True`` is equally boolean and equally unusable as a ceiling.
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", True)
    assert session_proc.resolve_configured_max_timeout() == 0.0
    assert session_proc._activity_bounds(300.0) == (300.0, None)


def test_drain_without_hard_ceiling_survives_many_idle_windows(monkeypatch) -> None:
    import queue

    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 0.0)
    idle = 0.15
    agent = type("NoHardUpdates", (), {"session_id": "sess-no-hard-updates"})()
    turn_queue: queue.Queue = queue.Queue()
    sent = {"updates": 0}

    def _keep_updating() -> None:
        deadline = time.monotonic() + 0.9
        while time.monotonic() < deadline:
            turn_queue.put(
                (
                    "update",
                    {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "x"}}},
                )
            )
            sent["updates"] += 1
            time.sleep(0.03)
        turn_queue.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_keep_updating, daemon=True).start()
    started = time.monotonic()
    result = session_proc._drain_turn(
        agent,
        _turn_proc(),
        None,  # pyright: ignore[reportArgumentType]
        turn_queue,
        idle,
        allow_short_shortcut=False,
    )
    elapsed = time.monotonic() - started
    assert result["stop_reason"] == "end_turn"
    assert sent["updates"] > 5
    # Ran for several idle windows without a hard ceiling cutting the turn.
    assert elapsed >= 0.75
    assert elapsed < 3.0


def test_drain_without_hard_ceiling_times_out_idle_only(monkeypatch) -> None:
    import queue

    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 0.0)
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError) as raised:
        session_proc._drain_turn(
            type("NoHardSilent", (), {"session_id": "sess-no-hard-silent"})(),
            _turn_proc(),
            None,  # pyright: ignore[reportArgumentType]
            queue.Queue(),
            0.15,
            allow_short_shortcut=False,
        )
    assert raised.value.hit_hard is False
    assert raised.value.hard_timeout is None
    assert raised.value.idle_timeout == 0.15
    assert time.monotonic() - started < 2.0


def test_drain_with_opt_in_hard_ceiling_still_cuts() -> None:
    import queue

    turn_queue: queue.Queue = queue.Queue()

    def _keep_updating() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            turn_queue.put(
                (
                    "update",
                    {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "x"}}},
                )
            )
            time.sleep(0.03)

    threading.Thread(target=_keep_updating, daemon=True).start()
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError) as raised:
        session_proc._drain_turn(
            type("OptInHard", (), {"session_id": "sess-opt-in-hard"})(),
            _turn_proc(),
            None,  # pyright: ignore[reportArgumentType]
            turn_queue,
            0.15,
            max_timeout=0.45,
            allow_short_shortcut=False,
        )
    elapsed = time.monotonic() - started
    assert raised.value.hit_hard is True
    assert raised.value.hard_timeout == 0.45
    assert 0.4 <= elapsed < 2.0


def test_prompt_config_sub_10s_and_drain_turn_huge_finite_timeout(monkeypatch) -> None:
    import queue

    seen: list[tuple[float, float | None, bool]] = []

    def _capture_drain(
        _agent,
        _proc,
        _client,
        _q,
        timeout,
        *,
        max_timeout=None,
        allow_short_shortcut=True,
    ):
        seen.append((timeout, max_timeout, allow_short_shortcut))
        return {"final_response": "ok", "stop_reason": "end_turn", "interrupted": False}

    class _DummyClient:
        def register_queue(self, _q):
            pass

        def send_request(self, _method, _params):
            pass

    proc = _turn_proc()
    proc.client = _DummyClient()
    proc.acp_session_id = "acp-sub10"
    agent = type("Sub10Agent", (), {"session_id": "sess-sub10"})()

    monkeypatch.setattr(session_proc, "resolve_prompt_timeout", lambda *, default=300.0: 5.0)
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=1800.0: 600.0)
    monkeypatch.setattr(session_proc, "_drain_turn", _capture_drain)
    session_proc.prompt(agent, proc, "hello")
    assert seen == [(5.0, None, False)]
    assert session_proc._activity_bounds(seen[0][0], max_timeout=seen[0][1], allow_short_shortcut=seen[0][2]) == (
        5.0,
        600.0,
    )

    # Restore real _drain_turn and verify huge finite float (1e100) chunks safely without OverflowError.
    monkeypatch.undo()
    q_huge: queue.Queue = queue.Queue()
    q_huge.put(("done", {"stopReason": "end_turn"}))
    out = session_proc._drain_turn(agent, _turn_proc(), None, q_huge, 1e100, max_timeout=1e100)
    assert out["stop_reason"] == "end_turn"


def test_drain_turn_attaches_scrubbed_partial_messages_on_mid_turn_failures() -> None:
    import queue

    from acp_client import AcpRpcError
    from errors import AcpRejectedError, AgyExitedError

    secret = "drain-partial-secret-9c31"

    def _make_proc(alive: bool = True):
        class _Popen:
            def poll(self):
                return None if alive else 9

            returncode = None if alive else 9

        return session_proc.Proc(
            popen=_Popen(),
            client=None,
            cwd="/tmp",
            dirs_fingerprint="fp",
            attachment={"forwarded_secrets": [secret]},
        )

    def _seed_tool_events(q: queue.Queue) -> None:
        q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"text": f"Starting tool with {secret}"},
                    }
                },
            )
        )
        q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-1",
                        "name": "run_command",
                        "kind": "execute",
                        "rawInput": {"CommandLine": f"echo {secret}"},
                    }
                },
            )
        )

    agent = type("AgentStub", (), {})()

    # 1. Idle timeout while tool is still in flight preserves partial rows + timeout metadata.
    q_timeout: queue.Queue = queue.Queue()
    _seed_tool_events(q_timeout)
    with pytest.raises(AgyPromptTimeoutError) as caught_timeout:
        session_proc._drain_turn(agent, _make_proc(alive=True), None, q_timeout, 0.15)
    err_t = caught_timeout.value
    assert err_t.idle_timeout == pytest.approx(0.15)
    assert err_t.hard_timeout == pytest.approx(0.6)
    assert err_t.hit_hard is False
    partial_t = getattr(err_t, "partial_messages", [])
    assert [row["role"] for row in partial_t] == ["assistant", "assistant", "tool"]
    assert secret not in json.dumps(partial_t)

    # 2. Stdout EOF mid-turn attaches scrubbed partial rows onto AgyExitedError.
    q_eof: queue.Queue = queue.Queue()
    _seed_tool_events(q_eof)
    q_eof.put(("eof", EOFError("closed")))
    dead_proc = _make_proc(alive=False)
    dead_proc.stderr_done.set()
    with pytest.raises(AgyExitedError) as caught_eof:
        session_proc._drain_turn(agent, dead_proc, None, q_eof, 1.0)
    partial_eof = getattr(caught_eof.value, "partial_messages", [])
    assert [row["role"] for row in partial_eof] == ["assistant", "assistant", "tool"]
    assert secret not in json.dumps(partial_eof)

    # 3. ACP RPC error mid-turn attaches scrubbed partial rows onto AcpRejectedError.
    q_rpc: queue.Queue = queue.Queue()
    _seed_tool_events(q_rpc)
    q_rpc.put(("error", AcpRpcError("session/prompt", -32000, "internal error")))
    with pytest.raises(AcpRejectedError) as caught_rpc:
        session_proc._drain_turn(agent, _make_proc(alive=True), None, q_rpc, 1.0)
    partial_rpc = getattr(caught_rpc.value, "partial_messages", [])
    assert [row["role"] for row in partial_rpc] == ["assistant", "assistant", "tool"]
    assert secret not in json.dumps(partial_rpc)

    # 4. Silent timeout with no updates attaches empty partial_messages (no fake assistant row).
    q_silent: queue.Queue = queue.Queue()
    with pytest.raises(AgyPromptTimeoutError) as caught_silent:
        session_proc._drain_turn(agent, _make_proc(alive=True), None, q_silent, 0.1)
    assert getattr(caught_silent.value, "partial_messages", None) == []


def test_drain_turn_scrubs_json_escaped_secrets_on_success_and_mid_turn_failures() -> None:
    import queue

    from acp_client import AcpRpcError
    from errors import AcpRejectedError, AgyExitedError

    secret = 'esc"quote\\back\nline-7a2b'

    def _make_proc(alive: bool = True):
        class _Popen:
            def poll(self):
                return None if alive else 9

            returncode = None if alive else 9

        return session_proc.Proc(
            popen=_Popen(),
            client=None,
            cwd="/tmp",
            dirs_fingerprint="fp",
            attachment={"forwarded_secrets": [secret]},
        )

    def _seed_completed_and_inflight(q: queue.Queue) -> None:
        q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-done",
                        "name": "run_command",
                        "kind": "execute",
                        "rawInput": {"CommandLine": f"echo {secret}"},
                    }
                },
            )
        )
        q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc-done",
                        "status": "completed",
                        "rawOutput": {"exit_code": 0, "output": f"result {secret}"},
                    }
                },
            )
        )
        q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-live",
                        "name": "mcp_hermes-tools_todo_list",
                        "rawInput": {f"k-{secret}": f"v-{secret}"},
                    }
                },
            )
        )

    def _assert_decoded_clean(rows: list[dict], *, expect_inflight: bool) -> None:
        assert len(rows) >= 2
        done_args = json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])
        assert done_args["command"] == "echo <REDACTED>"
        assert secret not in done_args["command"]
        done_out = json.loads(rows[1]["content"])
        assert done_out["exit_code"] == 0
        assert done_out["output"] == "result <REDACTED>"
        assert secret not in done_out["output"]
        if expect_inflight:
            live_args = json.loads(rows[2]["tool_calls"][0]["function"]["arguments"])
            assert "k-<REDACTED>" in live_args
            assert live_args["k-<REDACTED>"] == "v-<REDACTED>"
            assert all(secret not in k for k in live_args)

    agent = type("AgentStub", (), {})()

    # 1. Successful turn (completed shell tool + completed second tool).
    q_ok: queue.Queue = queue.Queue()
    _seed_completed_and_inflight(q_ok)
    q_ok.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-live",
                    "status": "completed",
                    "rawOutput": {f"out-{secret}": f"body {secret}"},
                }
            },
        )
    )
    q_ok.put(("done", {"stopReason": "end_turn"}))
    ok_res = session_proc._drain_turn(agent, _make_proc(alive=True), None, q_ok, 1.0)
    _assert_decoded_clean(ok_res["projected_messages"], expect_inflight=True)
    ok_live_out = json.loads(ok_res["projected_messages"][3]["content"])
    assert ok_live_out == {"out-<REDACTED>": "body <REDACTED>"}

    # 2. Idle timeout mid-turn.
    q_to: queue.Queue = queue.Queue()
    _seed_completed_and_inflight(q_to)
    with pytest.raises(AgyPromptTimeoutError) as caught_to:
        session_proc._drain_turn(agent, _make_proc(alive=True), None, q_to, 0.15)
    assert getattr(caught_to.value, "had_tool_activity", False) is True
    _assert_decoded_clean(getattr(caught_to.value, "partial_messages", []), expect_inflight=True)

    # 3. Stdout EOF mid-turn.
    q_eof: queue.Queue = queue.Queue()
    _seed_completed_and_inflight(q_eof)
    q_eof.put(("eof", EOFError("closed")))
    dead = _make_proc(alive=False)
    dead.stderr_done.set()
    with pytest.raises(AgyExitedError) as caught_eof:
        session_proc._drain_turn(agent, dead, None, q_eof, 1.0)
    assert getattr(caught_eof.value, "had_tool_activity", False) is True
    _assert_decoded_clean(getattr(caught_eof.value, "partial_messages", []), expect_inflight=True)

    # 4. ACP RPC error mid-turn.
    q_rpc: queue.Queue = queue.Queue()
    _seed_completed_and_inflight(q_rpc)
    q_rpc.put(("error", AcpRpcError("session/prompt", -32000, "internal error")))
    with pytest.raises(AcpRejectedError) as caught_rpc:
        session_proc._drain_turn(agent, _make_proc(alive=True), None, q_rpc, 1.0)
    assert getattr(caught_rpc.value, "had_tool_activity", False) is True
    _assert_decoded_clean(getattr(caught_rpc.value, "partial_messages", []), expect_inflight=True)


def test_attach_partial_messages_retains_earlier_pairs_if_later_row_redaction_raises(
    monkeypatch,
) -> None:
    from event_projector import AcpTurnProjector

    secret = "secret-91ab"
    agent = type("AgentStub", (), {})()
    proj = AcpTurnProjector(agent, extra_secrets=(secret,))
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "name": "run_command",
                "kind": "execute",
                "rawInput": {"CommandLine": "echo ok"},
            }
        }
    )
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "rawOutput": {"exit_code": 0, "output": "ok"},
            }
        }
    )
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"bad-row {secret}"},
            }
        }
    )

    real_redact = session_proc.redact_projected_messages

    def _boom_on_bad_row(rows, *, extra_secrets=()):
        if rows and isinstance(rows[0].get("content"), str) and "bad-row" in rows[0]["content"]:
            raise RuntimeError("injected row redaction failure")
        return real_redact(rows, extra_secrets=extra_secrets)

    monkeypatch.setattr(session_proc, "redact_projected_messages", _boom_on_bad_row)

    exc = RuntimeError("mid-turn failure")
    session_proc._attach_partial_messages(exc, proj, (secret,))

    partial = getattr(exc, "partial_messages", [])
    assert [row["role"] for row in partial] == ["assistant", "tool", "assistant"]
    assert partial[0]["tool_calls"][0]["id"] == "tc-1"
    assert partial[1]["tool_call_id"] == "tc-1"
    assert partial[2] == {"role": "assistant", "content": "<REDACTED>"}
    assert secret not in str(partial)


def _wire_mapped_proc(agent: Any, session_id: str = "acp-steer-1"):
    """Create a real AcpClient backed by StdioPeer and map its Proc under agent's key."""
    from acp_client import AcpClient
    from fakes import StdioPeer

    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version=session_proc._CLIENT_VERSION)
    proc = session_proc.Proc(
        popen=type("_AlivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=client,
        cwd="/tmp",
        dirs_fingerprint="fp-steer",
        acp_session_id=session_id,
        hermes_session_id=str(getattr(agent, "session_id", "")),
        agent_ref=agent,
    )
    key = session_proc._map_key(agent)
    session_proc._procs_put(key, proc)
    return peer, client, proc, key


def test_mid_turn_steer_supersedes_prompt_and_sums_usage() -> None:
    agent = Agent(session_id="sess-steer-single")
    initial_chunk_seen = threading.Event()
    agent.stream_delta_callback = lambda text: initial_chunk_seen.set() if "Starting initial task..." in text else None
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-steer-single")
    result_box: dict[str, Any] = {}
    prompt_ids: list[int] = []

    def _run_prompt() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "initial task", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run_prompt, daemon=True)
        worker.start()

        # Receive initial session/prompt (id1) and emit interim text.
        msg1 = json.loads(peer.queue.get(timeout=2.0))
        assert msg1["method"] == "session/prompt"
        id1 = msg1["id"]
        prompt_ids.append(id1)
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Starting initial task..."},
                    }
                },
            }
        )
        assert initial_chunk_seen.wait(timeout=2.0)

        # Steer mid-turn: sends a second session/prompt (id2) on the same sessionId.
        assert session_proc.steer(agent, "  pivot to plan B  ") is True
        msg2 = json.loads(peer.queue.get(timeout=2.0))
        assert msg2["method"] == "session/prompt"
        assert msg2["params"]["sessionId"] == "acp-steer-single"
        assert msg2["params"]["prompt"] == [{"type": "text", "text": "pivot to plan B"}]
        id2 = msg2["id"]
        prompt_ids.append(id2)
        assert id2 != id1

        # agy immediately resolves superseded id1 with incremental usage so far.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 100,
                        "outputTokens": 20,
                        "cachedReadTokens": 50,
                        "cachedWriteTokens": 10,
                        "thoughtTokens": 5,
                        "totalTokens": 185,
                    },
                },
            }
        )
        time.sleep(0.05)
        assert worker.is_alive()

        # agy streams the steered reply and resolves id2 with remaining usage.
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Completed plan B."},
                    }
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 40,
                        "outputTokens": 30,
                        "cachedReadTokens": 80,
                        "cachedWriteTokens": 5,
                        "thoughtTokens": 12,
                        "totalTokens": 167,
                    },
                },
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        outcome = result_box["outcome"]
        assert outcome["final_response"] == "Completed plan B."
        assert outcome["stop_reason"] == "end_turn"
        assert outcome["usage"] == {
            "inputTokens": 140,
            "outputTokens": 50,
            "cachedReadTokens": 130,
            "cachedWriteTokens": 15,
            "thoughtTokens": 17,
            "totalTokens": 352,
        }
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Starting initial task..."},
            {"role": "user", "content": "pivot to plan B", "display_kind": "steer"},
            {"role": "assistant", "content": "Completed plan B."},
        ]
        assert proc.active_prompt is None
        # No further steers accepted after turn completes.
        assert session_proc.steer(agent, "too late") is False
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_rapid_double_steer_waits_for_third_prompt_and_sums_all_usage() -> None:
    agent = Agent(session_id="sess-steer-double")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-steer-double")
    result_box: dict[str, Any] = {}

    def _run_prompt() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "task 1", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run_prompt, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "steer one") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "steer two") is True
        id3 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert len({id1, id2, id3}) == 3

        peer.send({"jsonrpc": "2.0", "id": id1, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 1}}})
        peer.send({"jsonrpc": "2.0", "id": id2, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 20, "outputTokens": 2}}})
        time.sleep(0.05)
        assert worker.is_alive()

        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Third wins."},
                    }
                },
            }
        )
        peer.send({"jsonrpc": "2.0", "id": id3, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 30, "outputTokens": 3}}})

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        outcome = result_box["outcome"]
        assert outcome["final_response"] == "Third wins."
        assert outcome["usage"] == {"inputTokens": 60, "outputTokens": 6}
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_steer_refused_during_startup_after_cancel_after_closing_and_for_bad_text() -> None:
    import queue

    agent = Agent(session_id="sess-steer-refuse")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-steer-refuse")
    try:
        # Bad text inputs always return False.
        assert session_proc.steer(agent, "") is False
        assert session_proc.steer(agent, "   \n\t  ") is False
        assert session_proc.steer(agent, None) is False  # type: ignore[arg-type]

        # During startup (active_prompt is None) -> False.
        proc.starting = True
        assert proc.active_prompt is None
        assert session_proc.steer(agent, "during startup") is False
        proc.starting = False

        # Active prompt exists, then cancel(agent) marks cancelled=True -> subsequent steer returns False.
        state = session_proc._ActivePromptState(
            turn_queue=queue.Queue(),
            client=client,
            acp_session_id="acp-steer-refuse",
            active_prompt_id=10,
            in_flight_ids={10},
        )
        proc.active_prompt = state
        session_proc.cancel(agent)
        assert state.cancelled is True
        assert session_proc.steer(agent, "after cancel") is False

        # Closing state also refuses steer cleanly.
        state.cancelled = False
        state.closing = True
        assert session_proc.steer(agent, "after closing") is False
        proc.active_prompt = None
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_drain_pending_steer_delivers_mid_turn_within_poll_tick() -> None:
    buffered: list[str] = []
    lock = threading.Lock()

    class _SteerableAgent(Agent):
        def _drain_pending_steer(self) -> str | None:
            with lock:
                if not buffered:
                    return None
                text = "\n".join(buffered)
                buffered.clear()
                return text

    agent = _SteerableAgent(session_id="sess-steer-poll")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-steer-poll")
    result_box: dict[str, Any] = {}

    def _run_prompt() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "start slow", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run_prompt, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        # Queue steer via the agent._drain_pending_steer path (Webapp /steer / agent.steer).
        with lock:
            buffered.append("redirect via pending steer")

        # Must be polled and forwarded as a concurrent session/prompt within ~250ms.
        started = time.monotonic()
        msg2 = json.loads(peer.queue.get(timeout=2.0))
        elapsed = time.monotonic() - started
        assert elapsed < 1.5
        assert msg2["method"] == "session/prompt"
        assert msg2["params"]["prompt"] == [{"type": "text", "text": "redirect via pending steer"}]
        id2 = msg2["id"]

        peer.send({"jsonrpc": "2.0", "id": id1, "result": {"stopReason": "end_turn"}})
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Polled steer handled."},
                    }
                },
            }
        )
        peer.send({"jsonrpc": "2.0", "id": id2, "result": {"stopReason": "end_turn"}})

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        assert result_box["outcome"]["final_response"] == "Polled steer handled."
        assert "pending_steer" not in result_box["outcome"]
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_leftover_and_undelivered_steer_returned_in_pending_steer() -> None:
    import queue

    # Case 1: leftover steer drained at turn exit via _drain_leftover_steer.
    class _LeftoverAgent(Agent):
        def __init__(self) -> None:
            super().__init__(session_id="sess-leftover")
            self.leftover: str | None = "late followup"

        def _drain_pending_steer(self) -> str | None:
            return None

        def _drain_leftover_steer(self) -> str | None:
            out = self.leftover
            self.leftover = None
            return out

    q1: queue.Queue = queue.Queue()
    q1.put(("done", {"stopReason": "end_turn"}))
    out1 = session_proc._drain_turn(_LeftoverAgent(), _turn_proc(), None, q1, 1.0)
    assert out1["pending_steer"] == "late followup"

    # Case 2: _drain_pending_steer returns text when steer() refuses (no active prompt mapped) -> preserved.
    class _UndeliveredAgent(Agent):
        def __init__(self) -> None:
            super().__init__(session_id="sess-undelivered")
            self.pending: str | None = "do not lose me"

        def _drain_pending_steer(self) -> str | None:
            out = self.pending
            self.pending = None
            return out

    q2: queue.Queue = queue.Queue()
    q2.put(("done", {"stopReason": "end_turn"}))
    out2 = session_proc._drain_turn(_UndeliveredAgent(), _turn_proc(), None, q2, 1.0)
    assert out2["pending_steer"] == "do not lose me"


def test_superseded_prompt_error_is_ignored_while_active_steer_succeeds() -> None:
    agent = Agent(session_id="sess-steer-err")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-steer-err")
    result_box: dict[str, Any] = {}

    def _run_prompt() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "first", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run_prompt, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "second") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # Superseded id1 returns a JSON-RPC error -> must be ignored while id2 runs.
        peer.send({"jsonrpc": "2.0", "id": id1, "error": {"code": -32000, "message": "superseded"}})
        time.sleep(0.05)
        assert worker.is_alive()

        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Recovered on steered prompt."},
                    }
                },
            }
        )
        peer.send({"jsonrpc": "2.0", "id": id2, "result": {"stopReason": "end_turn"}})

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        assert result_box["outcome"]["final_response"] == "Recovered on steered prompt."
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_superseded_done_already_queued_before_steer_event_still_drains_active_prompt() -> None:
    import queue

    agent = Agent(session_id="sess-steer-order")
    proc = _turn_proc()
    q: queue.Queue = queue.Queue()
    state = session_proc._ActivePromptState(
        turn_queue=q,
        client=None,
        acp_session_id="acp-steer-order",
        active_prompt_id=2,
        in_flight_ids={1, 2},
    )
    proc.active_prompt = state

    # id=1 finished and landed in turn_queue BEFORE ("steer", 2, ...), while state.active_prompt_id is already 2.
    q.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Part 1"},
                }
            },
        )
    )
    q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 15, "outputTokens": 4}}, 1))
    q.put(("steer", 2, "change direction"))
    q.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Part 2"},
                }
            },
        )
    )
    q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 25, "outputTokens": 6}}, 2))

    outcome = session_proc._drain_turn(agent, proc, None, q, 2.0)
    assert outcome["final_response"] == "Part 2"
    assert outcome["usage"] == {"inputTokens": 40, "outputTokens": 10}
    assert outcome["projected_messages"] == [
        {"role": "assistant", "content": "Part 1"},
        {"role": "user", "content": "change direction", "display_kind": "steer"},
        {"role": "assistant", "content": "Part 2"},
    ]
    assert state.closing is True


def test_cross_turn_stale_superseded_response_cannot_contaminate_turn_2() -> None:
    agent = Agent(session_id="sess-cross-turn-stale")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-cross-turn-stale")
    t1_box: dict[str, Any] = {}
    t2_box: dict[str, Any] = {}

    def _run_t1() -> None:
        try:
            t1_box["outcome"] = session_proc.prompt(agent, proc, "turn 1 initial", timeout=0.3)
        except BaseException as exc:
            t1_box["exc"] = exc

    def _run_t2() -> None:
        try:
            t2_box["outcome"] = session_proc.prompt(agent, proc, "turn 2 fresh", timeout=5.0)
        except BaseException as exc:
            t2_box["exc"] = exc

    try:
        w1 = threading.Thread(target=_run_t1, daemon=True)
        w1.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "turn 1 steer") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # Resolve id2 BEFORE id1 ever finishes; Turn 1 exits and must discard id1.
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Turn 1 steered answer"},
                    }
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                },
            }
        )
        w1.join(timeout=3.0)
        assert not w1.is_alive()
        assert "exc" not in t1_box
        assert t1_box["outcome"]["usage"] == {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
        assert proc.stale is True

        # Start Turn 2; send delayed Turn 1 id1 response right in the middle of Turn 2.
        w2 = threading.Thread(target=_run_t2, daemon=True)
        w2.start()
        id3 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert id3 not in (id1, id2)

        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 999, "outputTokens": 888, "totalTokens": 1887},
                },
            }
        )
        time.sleep(0.05)
        assert w2.is_alive()

        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Turn 2 clean answer"},
                    }
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id3,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 20, "outputTokens": 4, "totalTokens": 24},
                },
            }
        )
        w2.join(timeout=3.0)
        assert not w2.is_alive()
        assert "exc" not in t2_box
        assert t2_box["outcome"]["final_response"] == "Turn 2 clean answer"
        assert t2_box["outcome"]["usage"] == {"inputTokens": 20, "outputTokens": 4, "totalTokens": 24}
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_drain_turn_ignores_stale_done_and_error_not_in_in_flight_ids() -> None:
    import queue

    from acp_client import AcpRpcError

    agent = Agent(session_id="sess-stale-queue")
    proc = _turn_proc()
    q: queue.Queue = queue.Queue()
    state = session_proc._ActivePromptState(
        turn_queue=q,
        client=None,
        acp_session_id="acp-stale-queue",
        active_prompt_id=10,
        in_flight_ids={10},
    )
    proc.active_prompt = state

    # Stale done + stale error for ids not in state.in_flight_ids must be completely ignored.
    q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 500, "outputTokens": 50}}, 1))
    q.put(("error", AcpRpcError("session/prompt", -32000, "stale boom"), 2))
    q.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Active reply"},
                }
            },
        )
    )
    q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15}}, 10))

    outcome = session_proc._drain_turn(agent, proc, None, q, 2.0)
    assert outcome["final_response"] == "Active reply"
    assert outcome["usage"] == {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15}


def test_usage_accumulation_hardening_aliases_invalid_values_and_partial_totals() -> None:
    import queue

    from turn_accounting import normalize_acp_usage

    def _run_usage_sequence(usages: list[Any]) -> dict[str, Any] | None:
        agent = Agent(session_id="sess-usage-hardening")
        proc = _turn_proc()
        q: queue.Queue = queue.Queue()
        ids = list(range(1, len(usages) + 1))
        proc.active_prompt = session_proc._ActivePromptState(
            turn_queue=q,
            client=None,
            acp_session_id="acp-usage-hardening",
            active_prompt_id=ids[-1],
            in_flight_ids=set(ids),
        )
        for msg_id, usage in zip(ids, usages):
            payload: dict[str, Any] = {"stopReason": "end_turn"}
            if usage is not None:
                payload["usage"] = usage
            q.put(("done", payload, msg_id))
        return session_proc._drain_turn(agent, proc, None, q, 2.0)["usage"]

    # 1. Mixed camelCase + snake_case aliases & duplicate aliases in one response never double-count.
    merged = _run_usage_sequence(
        [
            {"inputTokens": 10, "input_tokens": 999, "outputTokens": 5, "totalTokens": 15},
            {"input_tokens": 20, "output_tokens": 7, "cached_read_tokens": 30, "total_tokens": 57},
        ]
    )
    assert merged == {
        "inputTokens": 30,
        "outputTokens": 12,
        "cachedReadTokens": 30,
        "totalTokens": 72,
    }

    # 2. Rejects bool, float, str, and negative ints so -10 never cancels a valid 20.
    sanitized = _run_usage_sequence(
        [
            {"inputTokens": 20, "outputTokens": 5},
            {
                "inputTokens": -10,
                "outputTokens": True,
                "cachedReadTokens": 3.5,
                "thoughtTokens": "4",
                "totalTokens": -1,
            },
        ]
    )
    assert sanitized == {"inputTokens": 20, "outputTokens": 5}

    # 3. Missing totalTokens on final omits partial totalTokens so normalize_acp_usage computes exact sum.
    partial_total = _run_usage_sequence(
        [
            {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
            {"inputTokens": 40, "outputTokens": 10},
        ]
    )
    assert partial_total == {"inputTokens": 140, "outputTokens": 30}
    assert "totalTokens" not in partial_total
    normalized = normalize_acp_usage(partial_total)
    assert normalized is not None
    assert normalized.total_tokens == 170

    # 4. All usage dicts None or containing no valid non-negative integers -> None.
    assert _run_usage_sequence([None, None]) is None
    assert (
        _run_usage_sequence(
            [
                {"inputTokens": -5, "outputTokens": False},
                {"inputTokens": "10", "totalTokens": 1.5},
            ]
        )
        is None
    )


def test_drain_turn_requeues_undelivered_steer_on_error_timeout_and_eof() -> None:
    import queue

    from acp_client import AcpRpcError
    from errors import AgyExitedError, AgyPromptTimeoutError

    class _RequeueAgent(Agent):
        def __init__(self, pending: str) -> None:
            super().__init__(session_id="sess-requeue-on-fail")
            self._pending: str | None = pending
            self.requeued: list[str] = []

        def _drain_pending_steer(self) -> str | None:
            out = self._pending
            self._pending = None
            return out

        def steer(self, text: str) -> bool:
            self.requeued.append(text)
            return True

    # 1. RPC error after draining undelivered steer -> re-queued via agent.steer.
    a_err = _RequeueAgent("keep on rpc error")
    q_err: queue.Queue = queue.Queue()
    q_err.put(("error", AcpRpcError("session/prompt", -32000, "boom")))
    with pytest.raises(Exception):
        session_proc._drain_turn(a_err, _turn_proc(), None, q_err, 1.0)
    assert a_err.requeued == ["keep on rpc error"]

    # 2. Timeout after draining undelivered steer -> re-queued via agent.steer.
    a_timeout = _RequeueAgent("keep on timeout")
    q_timeout: queue.Queue = queue.Queue()
    with pytest.raises(AgyPromptTimeoutError):
        session_proc._drain_turn(a_timeout, _turn_proc(), None, q_timeout, 0.05)
    assert a_timeout.requeued == ["keep on timeout"]

    # 3. EOF after draining undelivered steer -> re-queued via agent.steer.
    a_eof = _RequeueAgent("keep on eof")
    q_eof: queue.Queue = queue.Queue()
    q_eof.put(("eof", EOFError("closed")))

    class _NoopClient:
        def fail_unclaimed(self, _outcome: str) -> None:
            pass

    proc_eof = _turn_proc()
    proc_eof.popen = type("_DeadPopen", (), {"poll": lambda self: 1, "returncode": 1})()
    with pytest.raises(AgyExitedError):
        session_proc._drain_turn(a_eof, proc_eof, _NoopClient(), q_eof, 1.0)
    assert a_eof.requeued == ["keep on eof"]

    # 4. Agent whose steer() raises still propagates failure and preserves pending_steer on exc.
    class _BrokenSteerAgent(_RequeueAgent):
        def steer(self, text: str) -> bool:
            raise RuntimeError("steer broken")

    a_broken = _BrokenSteerAgent("keep via exc fallback")
    q_broken: queue.Queue = queue.Queue()
    q_broken.put(("error", RuntimeError("turn failed")))
    with pytest.raises(RuntimeError, match="turn failed") as exc_info:
        session_proc._drain_turn(a_broken, _turn_proc(), None, q_broken, 1.0)
    assert getattr(exc_info.value, "pending_steer", None) == "keep via exc fallback"


def test_steer_fast_terminal_response_before_send_request_returns_preserves_order() -> None:
    """Finding 1: fast update/done enqueued inside send_request never overtakes its steer row."""
    import queue

    agent = Agent(session_id="sess-fast-steer-race")
    q: queue.Queue = queue.Queue()
    sent_calls: list[tuple[str, dict[str, Any]]] = []
    next_id = {"val": 100}

    class _FastResponderClient:
        def __init__(self) -> None:
            self.turn_q: queue.Queue | None = None

        def register_queue(self, turn_q: queue.Queue | None) -> None:
            self.turn_q = turn_q

        def send_request(
            self,
            method: str,
            params: dict[str, Any],
            *,
            pre_write_event: tuple[Any, ...] | None = None,
        ) -> int:
            sent_calls.append((method, params))
            req_id = next_id["val"]
            next_id["val"] += 1
            if pre_write_event is not None and self.turn_q is not None:
                self.turn_q.put((*pre_write_event, req_id))
            if len(sent_calls) == 2 and self.turn_q is not None:
                # Simulate child answering immediately BEFORE send_request even returns!
                # Both the superseded id=100 done, the steered update, and the steered terminal
                # done land in turn_queue while steer() still holds state.lock.
                self.turn_q.put(("done", {"stopReason": "end_turn"}, 100))
                self.turn_q.put(
                    (
                        "update",
                        {
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "Fast steered answer."},
                            }
                        },
                    )
                )
                self.turn_q.put(("done", {"stopReason": "end_turn"}, req_id))
            return req_id

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    client = _FastResponderClient()
    proc = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=client,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-fast-race",
        warn_queue=queue.Queue(),
    )
    key = session_proc._map_key(agent)
    session_proc._procs_put(key, proc)
    result_box: dict[str, Any] = {}
    initial_sent = threading.Event()
    orig_send = client.send_request

    def _wrapped_send(
        method: str,
        params: dict[str, Any],
        *,
        pre_write_event: tuple[Any, ...] | None = None,
    ) -> int:
        res = orig_send(method, params, pre_write_event=pre_write_event)
        if len(sent_calls) == 1:
            initial_sent.set()
        return res

    client.send_request = _wrapped_send  # type: ignore[method-assign]

    def _run() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "initial", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        assert initial_sent.wait(timeout=2.0)
        assert client.turn_q is not None
        # Emit initial assistant text so the steer lands cleanly as a mid-turn user row.
        client.turn_q.put(
            (
                "update",
                {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Initial progress."},
                    }
                },
            )
        )
        time.sleep(0.05)

        assert session_proc.steer(agent, "fast steer pivot") is True
        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        outcome = result_box["outcome"]
        assert outcome["final_response"] == "Fast steered answer."
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Initial progress."},
            {"role": "user", "content": "fast steer pivot", "display_kind": "steer"},
            {"role": "assistant", "content": "Fast steered answer."},
        ]
    finally:
        session_proc._procs_discard(key, proc)


def test_cancel_between_active_prompt_publish_and_initial_send_suppresses_prompt(
    monkeypatch,
) -> None:
    """Finding 3: cancel() racing before initial send_request suppresses session/prompt."""
    import queue

    class _LeftoverAgent(Agent):
        def __init__(self) -> None:
            super().__init__(session_id="sess-cancel-race")
            self._leftover: str | None = "queued before cancel"

        def _drain_leftover_steer(self) -> str | None:
            out = self._leftover
            self._leftover = None
            return out

    agent = _LeftoverAgent()
    sent: list[tuple[str, dict[str, Any]]] = []
    notifications: list[tuple[str, dict[str, Any]]] = []
    fail_unclaimed_calls: list[str] = []

    class _RecordingClient:
        def register_queue(self, _q: Any) -> None:
            pass

        def send_request(self, method: str, params: dict[str, Any]) -> int:
            sent.append((method, params))
            return 1

        def notify(self, method: str, params: dict[str, Any]) -> None:
            notifications.append((method, params))

        def fail_unclaimed(self, outcome: str) -> None:
            fail_unclaimed_calls.append(outcome)

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    proc = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=_RecordingClient(),  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-cancel-race",
        warn_queue=queue.Queue(),
    )
    key = session_proc._map_key(agent)
    session_proc._procs_put(key, proc)

    orig_state_cls = session_proc._ActivePromptState
    fired = {"done": False}

    class _CancelBeforeLock:
        def __init__(self) -> None:
            self._real = threading.Lock()

        def __enter__(self) -> bool:
            if not fired["done"]:
                fired["done"] = True
                # Runs right after proc.active_prompt = state (and _GUARD released)
                # and right before prompt() checks state.cancelled under state.lock.
                session_proc.cancel(agent)
            return self._real.__enter__()

        def __exit__(self, *args: Any) -> None:
            self._real.__exit__(*args)

    def _state_factory(*args: Any, **kwargs: Any) -> Any:
        st = orig_state_cls(*args, **kwargs)
        st.lock = _CancelBeforeLock()  # type: ignore[assignment]
        return st

    monkeypatch.setattr(session_proc, "_ActivePromptState", _state_factory)
    try:
        outcome = session_proc.prompt(agent, proc, "must not be sent", timeout=5.0)
        assert sent == []
        assert notifications == [("session/cancel", {"sessionId": "acp-cancel-race"})]
        assert fail_unclaimed_calls == ["cancelled"]
        assert outcome["final_response"] == ""
        assert outcome["projected_messages"] == []
        assert outcome["tool_iterations"] == 0
        assert outcome["stop_reason"] == "cancelled"
        assert outcome["usage"] is None
        assert outcome["interrupted"] is True
        assert outcome["pending_steer"] == "queued before cancel"
        assert proc.active_prompt is None
    finally:
        session_proc._procs_discard(key, proc)


def test_rejected_steer_rpc_error_preserves_steer_and_keeps_earlier_prompt_alive() -> None:
    """Finding 4a: steer RPC error preserves text in pending_steer and keeps earlier prompt running."""
    agent = Agent(session_id="sess-rejected-steer-live")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-rejected-steer-live")
    result_box: dict[str, Any] = {}

    def _run_prompt() -> None:
        try:
            result_box["outcome"] = session_proc.prompt(agent, proc, "initial task", timeout=5.0)
        except BaseException as exc:
            result_box["exc"] = exc

    try:
        worker = threading.Thread(target=_run_prompt, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        # The peer can see the prompt frame before the writer publishes
        # ``initial_written``; retry briefly so the steer is not refused by that
        # benign publication race under load.
        steer_deadline = time.monotonic() + 2.0
        steered = False
        while not steered and time.monotonic() < steer_deadline:
            steered = session_proc.steer(agent, "rejected mid-turn steer")
            if not steered:
                time.sleep(0.01)
        assert steered is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # Server definitively rejects steer id2 while id1 is still running.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "concurrent prompt rejected"},
            }
        )
        time.sleep(0.05)
        assert worker.is_alive()

        # Earlier prompt id1 finishes cleanly.
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Initial prompt succeeded."},
                    }
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 30, "outputTokens": 10, "totalTokens": 40},
                },
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in result_box
        outcome = result_box["outcome"]
        assert outcome["final_response"] == "Initial prompt succeeded."
        assert outcome["pending_steer"] == "rejected mid-turn steer"
        assert outcome["usage"] == {"inputTokens": 30, "outputTokens": 10, "totalTokens": 40}
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()

    # Deterministic check: when the steer RPC error arrives before pending_steer_projections
    # is flushed, the rejected steer is pruned from pending_steer_projections and never projected.
    import queue
    from acp_client import AcpRpcError

    det_agent = Agent(session_id="sess-rejected-steer-pruned")
    det_proc = _turn_proc()
    det_q: queue.Queue = queue.Queue()
    det_proc.active_prompt = session_proc._ActivePromptState(
        turn_queue=det_q,
        client=None,
        acp_session_id="acp-rejected-steer-pruned",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "never project rejected steer", 0)},
        pending_steer_projections=[(2, "never project rejected steer")],
    )
    det_q.put(("error", AcpRpcError("session/prompt", -32602, "rejected"), 2))
    det_q.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Only initial reply."},
                }
            },
        )
    )
    det_q.put(("done", {"stopReason": "end_turn"}, 1))
    det_out = session_proc._drain_turn(det_agent, det_proc, None, det_q, 2.0)
    assert det_out["final_response"] == "Only initial reply."
    assert det_out["projected_messages"] == [{"role": "assistant", "content": "Only initial reply."}]
    assert det_out["leading_steers"] == ()
    assert det_out["pending_steer"] == "never project rejected steer"


def test_rejected_steer_rpc_error_after_earlier_prompt_finished_requeues_or_attaches_pending() -> None:
    """Finding 4b: steer RPC error with no remaining live prompt re-queues or attaches pending_steer."""
    from errors import AcpRejectedError

    # Case 1: agent.steer accepts re-queue.
    class _RequeueAgent(Agent):
        def __init__(self, sid: str) -> None:
            super().__init__(session_id=sid)
            self.requeued: list[str] = []

        def steer(self, text: str) -> bool:
            self.requeued.append(text)
            return True

    agent1 = _RequeueAgent("sess-rejected-steer-requeue")
    peer1, client1, proc1, key1 = _wire_mapped_proc(agent1, "acp-rejected-steer-requeue")
    box1: dict[str, Any] = {}

    def _run1() -> None:
        try:
            box1["outcome"] = session_proc.prompt(agent1, proc1, "initial", timeout=5.0)
        except BaseException as exc:
            box1["exc"] = exc

    try:
        w1 = threading.Thread(target=_run1, daemon=True)
        w1.start()
        id1 = json.loads(peer1.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent1, "retry rejected steer") is True
        id2 = json.loads(peer1.queue.get(timeout=2.0))["id"]

        # id1 errors first (no completed predecessor), then id2 rejects with -32602 -> raises and re-queues.
        peer1.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "error": {"code": -32000, "message": "superseded failed"},
            }
        )
        peer1.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "invalid steer"},
            }
        )
        w1.join(timeout=3.0)
        assert not w1.is_alive()
        assert isinstance(box1.get("exc"), AcpRejectedError)
        assert agent1.requeued == ["retry rejected steer"]
    finally:
        session_proc._procs_discard(key1, proc1)
        client1.close()
        peer1.close()

    # Case 2: agent has no steer() -> falls back to exc.pending_steer.
    agent2 = Agent(session_id="sess-rejected-steer-exc-fallback")
    peer2, client2, proc2, key2 = _wire_mapped_proc(agent2, "acp-rejected-steer-exc-fallback")
    box2: dict[str, Any] = {}

    def _run2() -> None:
        try:
            box2["outcome"] = session_proc.prompt(agent2, proc2, "initial", timeout=5.0)
        except BaseException as exc:
            box2["exc"] = exc

    try:
        w2 = threading.Thread(target=_run2, daemon=True)
        w2.start()
        id1 = json.loads(peer2.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent2, "preserve on exc") is True
        id2 = json.loads(peer2.queue.get(timeout=2.0))["id"]

        peer2.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "error": {"code": -32000, "message": "superseded failed"},
            }
        )
        peer2.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "invalid steer"},
            }
        )
        w2.join(timeout=3.0)
        assert not w2.is_alive()
        assert isinstance(box2.get("exc"), AcpRejectedError)
        assert getattr(box2["exc"], "pending_steer", None) == "preserve on exc"
    finally:
        session_proc._procs_discard(key2, proc2)
        client2.close()
        peer2.close()


def test_usage_accumulator_omits_total_tokens_when_any_segment_has_none_empty_or_invalid_usage() -> None:
    """Finding 5: every completed response counts as a segment even with None/{}/invalid usage."""
    import queue

    def _run_usage_sequence(usages: list[Any]) -> dict[str, Any] | None:
        agent = Agent(session_id="sess-usage-segments")
        proc = _turn_proc()
        q: queue.Queue = queue.Queue()
        ids = list(range(1, len(usages) + 1))
        proc.active_prompt = session_proc._ActivePromptState(
            turn_queue=q,
            client=None,
            acp_session_id="acp-usage-segments",
            active_prompt_id=ids[-1],
            in_flight_ids=set(ids),
            prompt_order=list(ids),
        )
        for msg_id, usage in zip(ids, usages):
            payload: dict[str, Any] = {"stopReason": "end_turn"}
            if usage is not None:
                payload["usage"] = usage
            q.put(("done", payload, msg_id))
        return session_proc._drain_turn(agent, proc, None, q, 2.0)["usage"]

    # Segment 1 has totalTokens, segment 2 has None -> omit totalTokens.
    out_none = _run_usage_sequence(
        [{"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}, None]
    )
    assert out_none == {"inputTokens": 100, "outputTokens": 20}
    assert "totalTokens" not in out_none

    # Segment 1 has totalTokens, segment 2 has {} -> omit totalTokens.
    out_empty = _run_usage_sequence(
        [{"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}, {}]
    )
    assert out_empty == {"inputTokens": 100, "outputTokens": 20}
    assert "totalTokens" not in out_empty

    # Segment 1 has totalTokens, segment 2 has only invalid counters -> omit totalTokens.
    out_invalid = _run_usage_sequence(
        [
            {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
            {"inputTokens": -1, "totalTokens": True},
        ]
    )
    assert out_invalid == {"inputTokens": 100, "outputTokens": 20}
    assert "totalTokens" not in out_invalid

    # Only totalTokens on segment 1 and None on segment 2 -> None (do not return partial totalTokens).
    assert _run_usage_sequence([{"totalTokens": 120}, None]) is None


def test_r3_1_cancel_before_register_queue_and_via_cancel_event_suppresses_initial_send(
    monkeypatch,
) -> None:
    """R3-1: cancel() during register_queue or via cancel_event suppresses initial send_request."""
    import queue

    class _LeftoverAgent(Agent):
        def __init__(self, sid: str) -> None:
            super().__init__(session_id=sid)
            self._leftover: str | None = "queued before early cancel"

        def _drain_leftover_steer(self) -> str | None:
            out = self._leftover
            self._leftover = None
            return out

    # Subcase A: cancel() arrives during client.register_queue() (active_prompt already published).
    agent_a = _LeftoverAgent("sess-r3-1-register-queue")
    sent_a: list[tuple[str, dict[str, Any]]] = []
    notifications_a: list[tuple[str, dict[str, Any]]] = []

    class _CancelOnRegisterClient:
        def __init__(self) -> None:
            self.fired = False

        def register_queue(self, q: Any) -> None:
            if q is not None and not self.fired:
                self.fired = True
                assert proc_a.active_prompt is not None
                session_proc.cancel(agent_a)

        def send_request(self, method: str, params: dict[str, Any]) -> int:
            sent_a.append((method, params))
            return 1

        def notify(self, method: str, params: dict[str, Any]) -> None:
            notifications_a.append((method, params))

        def fail_unclaimed(self, _outcome: str) -> None:
            pass

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    proc_a = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=_CancelOnRegisterClient(),  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r3-1-a",
        warn_queue=queue.Queue(),
    )
    key_a = session_proc._map_key(agent_a)
    session_proc._procs_put(key_a, proc_a)
    try:
        assert proc_a.cancel_epoch == 0
        outcome_a = session_proc.prompt(agent_a, proc_a, "must not send", timeout=5.0)
        assert proc_a.cancel_epoch == 1
        assert sent_a == []
        assert notifications_a == [("session/cancel", {"sessionId": "acp-r3-1-a"})]
        assert outcome_a["stop_reason"] == "cancelled"
        assert outcome_a["interrupted"] is True
        assert outcome_a["pending_steer"] == "queued before early cancel"
        assert proc_a.active_prompt is None
    finally:
        session_proc._procs_discard(key_a, proc_a)

    # Subcase B: cancel() sets cancel_event under _GUARD while prompt() wins state.lock before
    # cancel() acquires active.lock -> cancel_event still suppresses initial send_request.
    agent_b = Agent(session_id="sess-r3-1-cancel-event")
    sent_b: list[tuple[str, dict[str, Any]]] = []

    class _PassiveClient:
        def register_queue(self, _q: Any) -> None:
            pass

        def send_request(self, method: str, params: dict[str, Any]) -> int:
            sent_b.append((method, params))
            return 1

        def notify(self, _method: str, _params: dict[str, Any]) -> None:
            pass

        def fail_unclaimed(self, _outcome: str) -> None:
            pass

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    proc_b = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=_PassiveClient(),  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r3-1-b",
        warn_queue=queue.Queue(),
    )
    key_b = session_proc._map_key(agent_b)
    session_proc._procs_put(key_b, proc_b)

    orig_state_cls = session_proc._ActivePromptState
    cancel_thread_box: list[threading.Thread] = []

    class _LockRacedByCancel:
        def __init__(self, state_ref: Any) -> None:
            self._real = threading.Lock()
            self._state_ref = state_ref
            self._first = True

        def __enter__(self) -> bool:
            self._real.__enter__()
            if self._first:
                self._first = False
                # Spawn cancel() while prompt() already holds state.lock!
                # cancel() must NOT deadlock on _GUARD, must set cancel_event under _GUARD,
                # and then block on state.lock until prompt() exits state.lock.
                t = threading.Thread(target=session_proc.cancel, args=(agent_b,), daemon=True)
                t.start()
                cancel_thread_box.append(t)
                assert self._state_ref.cancel_event.wait(timeout=2.0)
                # Verify cancel() has NOT yet set active.cancelled because we hold state.lock.
                assert self._state_ref.cancelled is False
            return True

        def __exit__(self, *args: Any) -> None:
            self._real.__exit__(*args)

    def _state_factory(*args: Any, **kwargs: Any) -> Any:
        st = orig_state_cls(*args, **kwargs)
        st.lock = _LockRacedByCancel(st)  # type: ignore[assignment]
        return st

    monkeypatch.setattr(session_proc, "_ActivePromptState", _state_factory)
    try:
        outcome_b = session_proc.prompt(agent_b, proc_b, "blocked by cancel_event", timeout=5.0)
        assert cancel_thread_box
        cancel_thread_box[0].join(timeout=2.0)
        assert not cancel_thread_box[0].is_alive()
        assert sent_b == []
        assert outcome_b["stop_reason"] == "cancelled"
        assert outcome_b["interrupted"] is True
        assert proc_b.cancel_epoch == 1
    finally:
        session_proc._procs_discard(key_b, proc_b)


def test_r3_2_completed_predecessor_retained_when_later_steer_rejected() -> None:
    """R3-2: P finishes with done before S rejects with -32602 -> clean turn with pending_steer."""
    agent = Agent(session_id="sess-r3-2-completed-pred")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r3-2-completed-pred")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["outcome"] = session_proc.prompt(agent, proc, "initial task", timeout=5.0)
        except BaseException as exc:
            box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Predecessor completed work."},
                    }
                },
            }
        )
        time.sleep(0.05)

        assert session_proc.steer(agent, "late steer rejected") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # Predecessor P finishes BEFORE steer S returns -32602.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 45, "outputTokens": 12, "totalTokens": 57},
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "steer rejected after completion"},
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in box
        outcome = box["outcome"]
        assert outcome["final_response"] == "Predecessor completed work."
        assert outcome["stop_reason"] == "end_turn"
        assert outcome["usage"] == {"inputTokens": 45, "outputTokens": 12, "totalTokens": 57}
        assert outcome["pending_steer"] == "late steer rejected"
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Predecessor completed work."}
        ]
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()

    # Multi-predecessor check: P and S1 both complete, S2 rejects -> highest submission order S1 wins.
    import queue
    from acp_client import AcpRpcError

    m_agent = Agent(session_id="sess-r3-2-multi-pred")
    m_proc = _turn_proc()
    m_q: queue.Queue = queue.Queue()
    m_proc.active_prompt = session_proc._ActivePromptState(
        turn_queue=m_q,
        client=None,
        acp_session_id="acp-r3-2-multi-pred",
        active_prompt_id=3,
        initial_prompt_id=1,
        in_flight_ids={1, 2, 3},
        prompt_order=[1, 2, 3],
        steer_records={2: (0, "steer one", 0), 3: (1, "steer two rejected", 0)},
        pending_steer_projections=[(2, "steer one"), (3, "steer two rejected")],
    )
    m_q.put(
        (
            "done",
            {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}},
            1,
        )
    )
    m_q.put(
        (
            "done",
            {"stopReason": "max_tokens", "usage": {"inputTokens": 20, "outputTokens": 8, "totalTokens": 28}},
            2,
        )
    )
    m_q.put(("error", AcpRpcError("session/prompt", -32602, "rejected"), 3))
    m_out = session_proc._drain_turn(m_agent, m_proc, None, m_q, 2.0)
    assert m_out["stop_reason"] == "max_tokens"
    assert m_out["usage"] == {"inputTokens": 30, "outputTokens": 13, "totalTokens": 43}
    assert m_out["pending_steer"] == "steer two rejected"


def test_r3_3_rejected_steers_preserve_submission_order_under_out_of_order_errors() -> None:
    """R3-3: S1 ('Use Python') then S2 ('Use Rust') reject out of order -> submission order kept."""
    agent = Agent(session_id="sess-r3-3-order")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r3-3-order")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["outcome"] = session_proc.prompt(agent, proc, "build script", timeout=5.0)
        except BaseException as exc:
            box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "Use Python") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "Use Rust") is True
        id3 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # S2 (id3) rejects BEFORE S1 (id2)!
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id3,
                "error": {"code": -32602, "message": "S2 rejected first"},
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "S1 rejected second"},
            }
        )
        # Initial prompt P finishes cleanly.
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Finished original."},
                    }
                },
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {"stopReason": "end_turn"},
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in box
        outcome = box["outcome"]
        assert outcome["final_response"] == "Finished original."
        assert outcome["pending_steer"] == "Use Python\n\nUse Rust"
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Finished original."}
        ]
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_r3_4_out_of_order_completion_settles_predecessor_usage_and_marks_stale_on_timeout() -> None:
    """R3-4: S finishing before P settles P's usage; unsettled P after deadline marks proc.stale."""
    # Subcase A: S returns done BEFORE P returns done -> both usages are summed.
    agent_a = Agent(session_id="sess-r3-4-settle-usage")
    peer_a, client_a, proc_a, key_a = _wire_mapped_proc(agent_a, "acp-r3-4-settle-usage")
    box_a: dict[str, Any] = {}

    def _run_a() -> None:
        try:
            box_a["outcome"] = session_proc.prompt(agent_a, proc_a, "initial", timeout=5.0)
        except BaseException as exc:
            box_a["exc"] = exc

    try:
        worker_a = threading.Thread(target=_run_a, daemon=True)
        worker_a.start()

        id1 = json.loads(peer_a.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent_a, "steer fast") is True
        id2 = json.loads(peer_a.queue.get(timeout=2.0))["id"]

        # S (id2) completes FIRST, then P (id1) completes shortly after.
        peer_a.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Steered answer."},
                    }
                },
            }
        )
        peer_a.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 40, "outputTokens": 10, "totalTokens": 50},
                },
            }
        )
        time.sleep(0.05)
        peer_a.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
                },
            }
        )

        worker_a.join(timeout=3.0)
        assert not worker_a.is_alive()
        assert "exc" not in box_a
        outcome_a = box_a["outcome"]
        assert outcome_a["final_response"] == "Steered answer."
        assert outcome_a["usage"] == {"inputTokens": 140, "outputTokens": 30, "totalTokens": 170}
        assert proc_a.stale is False
    finally:
        session_proc._procs_discard(key_a, proc_a)
        client_a.close()
        peer_a.close()

    # Subcase B: S returns done while P never responds -> settle expires and marks proc.stale = True.
    agent_b = Agent(session_id="sess-r3-4-settle-timeout")
    peer_b, client_b, proc_b, key_b = _wire_mapped_proc(agent_b, "acp-r3-4-settle-timeout")
    box_b: dict[str, Any] = {}

    def _run_b() -> None:
        try:
            box_b["outcome"] = session_proc.prompt(agent_b, proc_b, "initial", timeout=0.15)
        except BaseException as exc:
            box_b["exc"] = exc

    try:
        worker_b = threading.Thread(target=_run_b, daemon=True)
        worker_b.start()

        _id1 = json.loads(peer_b.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent_b, "steer only") is True
        id2 = json.loads(peer_b.queue.get(timeout=2.0))["id"]

        peer_b.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 25, "outputTokens": 5, "totalTokens": 30},
                },
            }
        )

        worker_b.join(timeout=3.0)
        assert not worker_b.is_alive()
        assert "exc" not in box_b
        assert box_b["outcome"]["usage"] == {"inputTokens": 25, "outputTokens": 5, "totalTokens": 30}
        assert proc_b.stale is True
    finally:
        session_proc._procs_discard(key_b, proc_b)
        client_b.close()
        peer_b.close()


def test_r3_5_only_definitive_pre_execution_admission_rejections_auto_replay() -> None:
    """R3-5: -32603 or post-activity errors never auto-replay; pre-activity -32602 does."""
    import queue

    from acp_client import AcpRpcError
    from errors import AcpRejectedError

    class _RequeueAgent(Agent):
        def __init__(self, sid: str) -> None:
            super().__init__(session_id=sid)
            self.requeued: list[str] = []

        def steer(self, text: str) -> bool:
            self.requeued.append(text)
            return True

    # Subcase A: -32603 internal error on active steer -> NOT replayed in agent.steer or exc.pending_steer.
    a1 = _RequeueAgent("sess-r3-5-internal")
    p1 = _turn_proc()
    q1: queue.Queue = queue.Queue()
    p1.active_prompt = session_proc._ActivePromptState(
        turn_queue=q1,
        client=None,
        acp_session_id="acp-r3-5-internal",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "do side effect once", 0)},
        pending_steer_projections=[(2, "do side effect once")],
    )
    q1.put(("error", AcpRpcError("session/prompt", -32603, "internal execution crash"), 2))
    with pytest.raises(AcpRejectedError) as exc1:
        session_proc._drain_turn(a1, p1, None, q1, 2.0)
    assert a1.requeued == []
    assert getattr(exc1.value, "pending_steer", None) is None
    assert getattr(exc1.value, "leading_steers", ()) == ("do side effect once",)

    # Subcase B: -32602 AFTER a post-steer session/update -> activity_epoch advanced, NOT auto-replayed.
    a2 = _RequeueAgent("sess-r3-5-post-activity")
    p2 = _turn_proc()
    q2: queue.Queue = queue.Queue()
    p2.active_prompt = session_proc._ActivePromptState(
        turn_queue=q2,
        client=None,
        acp_session_id="acp-r3-5-post-activity",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "ran tool before error", 0)},
        pending_steer_projections=[(2, "ran tool before error")],
    )
    q2.put(("steer_boundary", 2))
    q2.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Partial steered output."},
                }
            },
        )
    )
    q2.put(("error", AcpRpcError("session/prompt", -32602, "late invalid params"), 2))
    with pytest.raises(AcpRejectedError) as exc2:
        session_proc._drain_turn(a2, p2, None, q2, 2.0)
    assert a2.requeued == []
    assert getattr(exc2.value, "pending_steer", None) is None
    assert getattr(exc2.value, "leading_steers", ()) == ("ran tool before error",)

    # Subcase C: Superseded steer S1 fails with -32603 while S2 is active -> ignored, NOT replayed.
    a3 = _RequeueAgent("sess-r3-5-superseded-exec-err")
    p3 = _turn_proc()
    q3: queue.Queue = queue.Queue()
    p3.active_prompt = session_proc._ActivePromptState(
        turn_queue=q3,
        client=None,
        acp_session_id="acp-r3-5-superseded-exec-err",
        active_prompt_id=3,
        initial_prompt_id=1,
        in_flight_ids={1, 2, 3},
        prompt_order=[1, 2, 3],
        steer_records={2: (0, "superseded steer", 0), 3: (1, "active steer", 0)},
        pending_steer_projections=[(2, "superseded steer"), (3, "active steer")],
    )
    q3.put(("done", {"stopReason": "end_turn"}, 1))
    q3.put(("error", AcpRpcError("session/prompt", -32603, "s1 failed"), 2))
    q3.put(("steer_boundary", 3))
    q3.put(
        (
            "update",
            {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "S2 succeeded."},
                }
            },
        )
    )
    q3.put(("done", {"stopReason": "end_turn"}, 3))
    out3 = session_proc._drain_turn(a3, p3, None, q3, 2.0)
    assert out3["final_response"] == "S2 succeeded."
    assert "pending_steer" not in out3
    assert a3.requeued == []

    # Subcase D: -32602 with zero post-steer activity IS preserved in pending_steer.
    a4 = _RequeueAgent("sess-r3-5-definitive")
    p4 = _turn_proc()
    q4: queue.Queue = queue.Queue()
    p4.active_prompt = session_proc._ActivePromptState(
        turn_queue=q4,
        client=None,
        acp_session_id="acp-r3-5-definitive",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "clean pre-exec reject", 0)},
        pending_steer_projections=[(2, "clean pre-exec reject")],
    )
    q4.put(("error", AcpRpcError("session/prompt", -32602, "invalid params"), 2))
    q4.put(("done", {"stopReason": "end_turn"}, 1))
    out4 = session_proc._drain_turn(a4, p4, None, q4, 2.0)
    assert out4["pending_steer"] == "clean pre-exec reject"
    assert a4.requeued == []


def test_r4_1_settled_predecessor_definitive_steer_rejection_preserves_and_retracts() -> None:
    """R4-1: P0 -> S1 -> S2; S2 completes first, then S1 returns -32602 in _settle_predecessors() -> S1 is preserved in pending_steer and retracted from projected_messages."""
    agent = Agent(session_id="sess-r4-1-settle-reject")
    initial_seen = threading.Event()
    agent.stream_delta_callback = lambda text: initial_seen.set() if "Initial work." in text else None
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r4-1-settle-reject")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["outcome"] = session_proc.prompt(agent, proc, "initial prompt", timeout=5.0)
        except BaseException as exc:
            box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        id0 = json.loads(peer.queue.get(timeout=2.0))["id"]
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Initial work."},
                    }
                },
            }
        )
        assert initial_seen.wait(timeout=2.0)

        assert session_proc.steer(agent, "S1 rejected steer") is True
        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "S2 accepted steer") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # S2 completes FIRST with zero post-steer updates -> enters _settle_predecessors() for P0 and S1.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 30, "outputTokens": 10, "totalTokens": 40},
                },
            }
        )
        # During _settle_predecessors(), S1 returns -32602 (zero post-steer activity) and P0 returns done.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "error": {"code": -32602, "message": "S1 rejected before execution"},
            }
        )
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id0,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 70},
                },
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in box
        outcome = box["outcome"]
        assert outcome["pending_steer"] == "S1 rejected steer"
        assert outcome["usage"] == {"inputTokens": 80, "outputTokens": 30, "totalTokens": 110}
        assert proc.stale is False
        # S1 must be retracted from projected_messages while S2 remains cleanly.
        assert "S1 rejected steer" not in str(outcome["projected_messages"])
        assert "S1 rejected steer" not in str(outcome["leading_steers"])
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Initial work."},
            {"role": "user", "content": "S2 accepted steer", "display_kind": "steer"},
            {"role": "assistant", "content": ""},
        ]
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_r4_2_steer_rejection_picks_newer_completed_predecessor_and_settles_older_live() -> None:
    """R4-2: P0 -> S1 -> S2; S1 completes, S2 rejects with -32602 while P0 is still live -> S1 wins, P0 is settled, S2 in pending_steer."""
    agent = Agent(session_id="sess-r4-2-newer-done")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r4-2-newer-done")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["outcome"] = session_proc.prompt(agent, proc, "P0 prompt", timeout=5.0)
        except BaseException as exc:
            box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        id0 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "S1 steer") is True
        id1 = json.loads(peer.queue.get(timeout=2.0))["id"]
        assert session_proc.steer(agent, "S2 rejected steer") is True
        id2 = json.loads(peer.queue.get(timeout=2.0))["id"]

        # S1 completes first with its own stopReason and usage while P0 is still outstanding.
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id1,
                "result": {
                    "stopReason": "max_tokens",
                    "usage": {"inputTokens": 40, "outputTokens": 15, "totalTokens": 55},
                },
            }
        )
        # S2 then definitively rejects with -32602 while P0 is STILL in-flight!
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id2,
                "error": {"code": -32602, "message": "S2 admission rejected"},
            }
        )
        # P0 finally settles shortly after.
        time.sleep(0.05)
        peer.send(
            {
                "jsonrpc": "2.0",
                "id": id0,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 100, "outputTokens": 25, "totalTokens": 125},
                },
            }
        )

        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in box
        outcome = box["outcome"]
        # S1's result (max_tokens) is selected because S1 (idx 1) > P0 (idx 0)!
        assert outcome["stop_reason"] == "max_tokens"
        assert outcome["usage"] == {"inputTokens": 140, "outputTokens": 40, "totalTokens": 180}
        assert outcome["pending_steer"] == "S2 rejected steer"
        assert outcome["leading_steers"] == ("S1 steer",)
        assert "S2 rejected steer" not in str(outcome["projected_messages"])
        assert proc.stale is False
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()

    # Complementary check: P0 (idx 0) completed, S1 (idx 1) still live, S2 (idx 2) rejects ->
    # newest_live_idx (1) > newest_done (0), so turn keeps draining S1 rather than closing on P0!
    import queue
    from acp_client import AcpRpcError

    c_agent = Agent(session_id="sess-r4-2-keep-live")
    c_proc = _turn_proc()
    c_q: queue.Queue = queue.Queue()
    c_proc.active_prompt = session_proc._ActivePromptState(
        turn_queue=c_q,
        client=None,
        acp_session_id="acp-r4-2-keep-live",
        active_prompt_id=3,
        initial_prompt_id=1,
        in_flight_ids={1, 2, 3},
        prompt_order=[1, 2, 3],
        steer_records={2: (0, "S1 live", 0), 3: (1, "S2 rejected", 0)},
        pending_steer_projections=[(2, "S1 live"), (3, "S2 rejected")],
    )
    c_q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}, 1))
    c_q.put(("error", AcpRpcError("session/prompt", -32602, "rejected"), 3))
    c_q.put(("done", {"stopReason": "max_tokens", "usage": {"inputTokens": 20, "outputTokens": 8, "totalTokens": 28}}, 2))
    c_out = session_proc._drain_turn(c_agent, c_proc, None, c_q, 2.0)
    assert c_out["stop_reason"] == "max_tokens"
    assert c_out["usage"] == {"inputTokens": 30, "outputTokens": 13, "totalTokens": 43}
    assert c_out["pending_steer"] == "S2 rejected"


def test_r4_3_steer_boundary_precedes_fast_post_steer_update_over_real_acp_client(
    monkeypatch,
) -> None:
    """R4-3: fast post-steer update emitted immediately after stdin bytes are written lands AFTER steer_boundary."""
    agent = Agent(session_id="sess-r4-3-boundary")
    initial_seen = threading.Event()
    agent.stream_delta_callback = lambda text: initial_seen.set() if "Before steer." in text else None
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r4-3-boundary")
    box: dict[str, Any] = {}

    real_write = client._write_message
    write_count = {"n": 0}
    first_id: dict[str, int] = {}

    def _fast_post_write(message: dict[str, Any]) -> bool:
        write_count["n"] += 1
        ok = real_write(message)
        if write_count["n"] == 1:
            first_id["id"] = message["id"]
        elif write_count["n"] == 2:
            # Immediately after bytes hit stdin (and BEFORE send_request returns!),
            # peer emits a fast post-steer assistant chunk + completions for both prompts.
            peer.send({"jsonrpc": "2.0", "id": first_id["id"], "result": {"stopReason": "end_turn"}})
            peer.send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "Post-steer fast chunk."},
                        }
                    },
                }
            )
            peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {"stopReason": "end_turn"}})
            # Wait briefly so the reader thread puts all 3 frames on turn_queue before send_request returns.
            time.sleep(0.05)
        return ok

    monkeypatch.setattr(client, "_write_message", _fast_post_write)

    def _run() -> None:
        try:
            box["outcome"] = session_proc.prompt(agent, proc, "initial", timeout=5.0)
        except BaseException as exc:
            box["exc"] = exc

    try:
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        assert json.loads(peer.queue.get(timeout=2.0))["method"] == "session/prompt"
        peer.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Before steer."},
                    }
                },
            }
        )
        assert initial_seen.wait(timeout=2.0)

        assert session_proc.steer(agent, "Fast boundary steer") is True
        worker.join(timeout=3.0)
        assert not worker.is_alive()
        assert "exc" not in box
        outcome = box["outcome"]
        assert outcome["final_response"] == "Post-steer fast chunk."
        assert outcome["projected_messages"] == [
            {"role": "assistant", "content": "Before steer."},
            {"role": "user", "content": "Fast boundary steer", "display_kind": "steer"},
            {"role": "assistant", "content": "Post-steer fast chunk."},
        ]
    finally:
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_r4_4_uncertain_write_does_not_requeue_while_pre_write_failure_preserves() -> None:
    """R4-4: AcpWriteUncertainError returns 'uncertain', marks stale, and never auto-replays; pre-write ConnectionError returns 'not_attempted' and preserves for retry."""
    import queue
    from acp_client import AcpWriteUncertainError

    class _PollAndRequeueAgent(Agent):
        def __init__(self, sid: str, queued: str | None = None) -> None:
            super().__init__(session_id=sid)
            self._queued = queued
            self.requeued: list[str] = []

        def _drain_pending_steer(self) -> str | None:
            out = self._queued
            self._queued = None
            return out

        def steer(self, text: str) -> bool:
            self.requeued.append(text)
            return True

    # Subcase 1: Direct _submit_steer() / steer() hitting AcpWriteUncertainError.
    class _UncertainClient:
        def __init__(self) -> None:
            self.turn_q: queue.Queue | None = None

        def register_queue(self, q: queue.Queue | None) -> None:
            self.turn_q = q

        def send_request(
            self,
            _method: str,
            _params: dict[str, Any],
            *,
            pre_write_event: tuple[Any, ...] | None = None,
        ) -> int:
            del pre_write_event
            raise AcpWriteUncertainError("partial write to agy stdin; delivery uncertain")

        def fail_unclaimed(self, _outcome: str) -> None:
            pass

        def close(self) -> None:
            pass

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    a1 = _PollAndRequeueAgent("sess-r4-4-uncertain-direct")
    q1: queue.Queue = queue.Queue()
    c1 = _UncertainClient()
    p1 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c1,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r4-4-uncertain-direct",
    )
    p1.active_prompt = session_proc._ActivePromptState(
        turn_queue=q1,
        client=c1,
        acp_session_id="acp-r4-4-uncertain-direct",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key1 = session_proc._map_key(a1)
    session_proc._procs_put(key1, p1)
    try:
        assert session_proc._submit_steer(a1, "do not duplicate") == "uncertain"
        assert p1.stale is True
        assert p1.active_prompt.closing is True
        ev = q1.get_nowait()
        assert ev[0] == "eof"
        assert isinstance(ev[1], AcpWriteUncertainError)
    finally:
        session_proc._procs_discard(key1, p1)

    # Subcase 2: _poll_agent_steer() encountering AcpWriteUncertainError must NOT preserve or requeue.
    a2 = _PollAndRequeueAgent("sess-r4-4-uncertain-poll", queued="side effect steer")
    q2: queue.Queue = queue.Queue()
    c2 = _UncertainClient()
    p2 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c2,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r4-4-uncertain-poll",
    )
    p2.active_prompt = session_proc._ActivePromptState(
        turn_queue=q2,
        client=c2,
        acp_session_id="acp-r4-4-uncertain-poll",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key2 = session_proc._map_key(a2)
    session_proc._procs_put(key2, p2)
    try:
        with pytest.raises(AcpWriteUncertainError) as caught_uncertain:
            session_proc._drain_turn(a2, p2, c2, q2, 2.0)  # type: ignore[arg-type]
        assert p2.stale is True
        assert a2.requeued == []
        assert getattr(caught_uncertain.value, "pending_steer", None) is None
    finally:
        session_proc._procs_discard(key2, p2)

    # Subcase 3: Public steer() returns True on AcpWriteUncertainError (prevents Hermes redirect requeue).
    a3 = _PollAndRequeueAgent("sess-r4-4-uncertain-bool")
    q3: queue.Queue = queue.Queue()
    c3 = _UncertainClient()
    p3 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c3,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r4-4-uncertain-bool",
    )
    p3.active_prompt = session_proc._ActivePromptState(
        turn_queue=q3,
        client=c3,
        acp_session_id="acp-r4-4-uncertain-bool",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key3 = session_proc._map_key(a3)
    session_proc._procs_put(key3, p3)
    try:
        assert session_proc.steer(a3, "redirect uncertain") is True
        assert p3.stale is True
    finally:
        session_proc._procs_discard(key3, p3)

    # Subcase 4: Definite pre-write ConnectionError returns 'not_attempted' / False and preserves for retry!
    class _PreWriteFailClient(_UncertainClient):
        def send_request(
            self,
            _method: str,
            _params: dict[str, Any],
            *,
            pre_write_event: tuple[Any, ...] | None = None,
        ) -> int:
            del pre_write_event
            raise ConnectionError("stdin closed before write")

    a4 = _PollAndRequeueAgent("sess-r4-4-prewrite", queued="retry safe steer")
    q4: queue.Queue = queue.Queue()
    c4 = _PreWriteFailClient()
    p4 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c4,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r4-4-prewrite",
    )
    p4.active_prompt = session_proc._ActivePromptState(
        turn_queue=q4,
        client=c4,
        acp_session_id="acp-r4-4-prewrite",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key4 = session_proc._map_key(a4)
    session_proc._procs_put(key4, p4)
    try:
        assert session_proc._submit_steer(a4, "check not_attempted") == "not_attempted"
        assert session_proc.steer(a4, "check false") is False
        assert p4.stale is False
        q4.put(("done", {"stopReason": "end_turn"}, 1))
        out4 = session_proc._drain_turn(a4, p4, c4, q4, 2.0)  # type: ignore[arg-type]
        assert out4["pending_steer"] == "retry safe steer"
    finally:
        session_proc._procs_discard(key4, p4)


def test_r4_5_settle_predecessors_enforces_deadline_under_update_flood() -> None:
    """R4-5: nonstop session/update flood on turn_queue cannot extend _settle_predecessors() past settle_deadline."""
    import queue

    agent = Agent(session_id="sess-r4-5-settle-flood")
    proc = _turn_proc()
    q: queue.Queue = queue.Queue()
    proc.active_prompt = session_proc._ActivePromptState(
        turn_queue=q,
        client=None,
        acp_session_id="acp-r4-5-settle-flood",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "active steer", 0)},
    )
    # Active prompt 2 completes immediately while predecessor 1 stays unresolved forever.
    q.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16}}, 2))

    stop_flood = threading.Event()
    flood_event = (
        "update",
        {
            "update": {
                "sessionUpdate": "usage_update",
                "used": 100,
                "size": 100000,
            }
        },
    )

    def _flood() -> None:
        while not stop_flood.is_set():
            if q.qsize() < 200:
                for _ in range(50):
                    q.put(flood_event)
            time.sleep(0.002)

    flooder = threading.Thread(target=_flood, daemon=True)
    flooder.start()
    try:
        t0 = time.monotonic()
        outcome = session_proc._drain_turn(agent, proc, None, q, 0.15)
        elapsed = time.monotonic() - t0
    finally:
        stop_flood.set()
        flooder.join(timeout=2.0)

    assert proc.stale is True
    assert elapsed < 1.0, f"_settle_predecessors ran for {elapsed:.2f}s despite 0.15s deadline"
    assert outcome["usage"] == {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16}


def test_r5_2_queued_done_cannot_swallow_uncertain_steer_error() -> None:
    """R5-2: queued current-prompt done ahead of AcpWriteUncertainError raises AcpWriteUncertainError both without predecessors and during _settle_predecessors()."""
    import queue

    from acp_client import AcpWriteUncertainError

    class _RequeueAgent(Agent):
        def __init__(self, sid: str) -> None:
            super().__init__(session_id=sid)
            self.requeued: list[str] = []

        def steer(self, text: str) -> bool:
            self.requeued.append(text)
            return True

    class _UncertainSteerClient:
        def send_request(
            self,
            _method: str,
            _params: dict[str, Any],
            *,
            pre_write_event: tuple[Any, ...] | None = None,
            on_allocated: Any = None,
            cancel_event: Any = None,
            write_timeout: Any = None,
        ) -> int:
            del pre_write_event, cancel_event, write_timeout
            if on_allocated is not None:
                on_allocated(99)
            raise AcpWriteUncertainError("partial write during steer; delivery uncertain")

        def fail_unclaimed(self, _outcome: str, **_kwargs: Any) -> None:
            pass

        def close(self) -> None:
            pass

        def discard_turn_ids(self, _ids: Any) -> None:
            pass

    # Subcase A: NO outstanding predecessors — ("done", ..., 1) is already queued
    # BEFORE _submit_steer() fails with AcpWriteUncertainError.
    a1 = _RequeueAgent("sess-r5-2-no-pred")
    q1: queue.Queue = queue.Queue()
    c1 = _UncertainSteerClient()
    p1 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c1,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r5-2-no-pred",
    )
    p1.active_prompt = session_proc._ActivePromptState(
        turn_queue=q1,
        client=c1,
        acp_session_id="acp-r5-2-no-pred",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key1 = session_proc._map_key(a1)
    session_proc._procs_put(key1, p1)
    try:
        # Queue current prompt's done FIRST, then record uncertain steer write.
        q1.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 2}}, 1))
        assert session_proc._submit_steer(a1, "uncertain steer no pred") == "uncertain"
        assert isinstance(p1.active_prompt.uncertain_error, AcpWriteUncertainError)
        with pytest.raises(AcpWriteUncertainError) as exc1:
            session_proc._drain_turn(a1, p1, c1, q1, 2.0)  # type: ignore[arg-type]
        assert p1.stale is True
        assert a1.requeued == []
        assert getattr(exc1.value, "pending_steer", None) is None
    finally:
        session_proc._procs_discard(key1, p1)

    # Subcase B: WITH outstanding predecessor 1 while active prompt 2's done is
    # queued first and ("eof", AcpWriteUncertainError) arrives inside _settle_predecessors().
    a2 = _RequeueAgent("sess-r5-2-with-pred")
    q2: queue.Queue = queue.Queue()
    c2 = _UncertainSteerClient()
    p2 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c2,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r5-2-with-pred",
    )
    p2.active_prompt = session_proc._ActivePromptState(
        turn_queue=q2,
        client=c2,
        acp_session_id="acp-r5-2-with-pred",
        active_prompt_id=2,
        initial_prompt_id=1,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "active steer", 0)},
    )
    # Prompt 2 completes first -> enters _settle_predecessors() waiting on prompt 1.
    # During settle, ("eof", AcpWriteUncertainError) arrives (without pre-setting uncertain_error).
    q2.put(("done", {"stopReason": "end_turn", "usage": {"inputTokens": 20, "outputTokens": 5}}, 2))
    q2.put(("eof", AcpWriteUncertainError("uncertain mid-settle write")))
    with pytest.raises(AcpWriteUncertainError) as exc2:
        session_proc._drain_turn(a2, p2, c2, q2, 2.0)  # type: ignore[arg-type]
    assert p2.stale is True
    assert a2.requeued == []
    assert getattr(exc2.value, "pending_steer", None) is None

    # Subcase C: WITH outstanding predecessor 1 AND state.uncertain_error already set
    # via _submit_steer() before _drain_turn pops prompt 2's queued done.
    a3 = _RequeueAgent("sess-r5-2-with-pred-state")
    q3: queue.Queue = queue.Queue()
    c3 = _UncertainSteerClient()
    p3 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c3,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r5-2-with-pred-state",
    )
    p3.active_prompt = session_proc._ActivePromptState(
        turn_queue=q3,
        client=c3,
        acp_session_id="acp-r5-2-with-pred-state",
        active_prompt_id=2,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
        steer_records={2: (0, "active steer", 0)},
    )
    key3 = session_proc._map_key(a3)
    session_proc._procs_put(key3, p3)
    try:
        q3.put(("done", {"stopReason": "end_turn"}, 2))
        q3.put(("done", {"stopReason": "end_turn"}, 1))
        assert session_proc._submit_steer(a3, "uncertain steer with pred") == "uncertain"
        with pytest.raises(AcpWriteUncertainError) as exc3:
            session_proc._drain_turn(a3, p3, c3, q3, 2.0)  # type: ignore[arg-type]
        assert p3.stale is True
        assert a3.requeued == []
        assert getattr(exc3.value, "pending_steer", None) is None
    finally:
        session_proc._procs_discard(key3, p3)


def test_r5_3_backpressured_steer_write_is_cancellable_and_respects_prompt_deadline() -> None:
    """R5-3: backpressured full stdin pipe blocking steer() never holds state.lock; both cancel(agent) and prompt timeout fire promptly."""
    import os
    import queue

    from acp_client import AcpClient
    from errors import AgyPromptTimeoutError

    def _make_backpressured_proc(agent: Agent, acp_sid: str):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        stdin = os.fdopen(in_w, "wb", buffering=0)
        stdout = os.fdopen(out_r, "rb", buffering=0)
        peer_out = os.fdopen(out_w, "wb", buffering=0)
        os.set_blocking(in_r, False)
        client = AcpClient(stdin, stdout)
        proc = session_proc.Proc(
            popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
            client=client,
            cwd="/tmp",
            dirs_fingerprint="fp",
            acp_session_id=acp_sid,
            warn_queue=queue.Queue(),
        )
        key = session_proc._map_key(agent)
        session_proc._procs_put(key, proc)
        return in_r, in_w, stdin, stdout, peer_out, client, proc, key

    def _read_initial_frame(in_r: int, deadline_s: float = 2.0) -> dict[str, Any]:
        buf = bytearray()
        deadline = time.monotonic() + deadline_s
        while time.monotonic() < deadline:
            try:
                chunk = os.read(in_r, 65536)
                if chunk:
                    buf.extend(chunk)
                    nl = buf.find(b"\n")
                    if nl != -1:
                        return json.loads(buf[:nl].decode("utf-8"))
            except BlockingIOError:
                time.sleep(0.005)
        raise AssertionError("timed out waiting for initial session/prompt frame")

    def _fill_pipe(in_w: int) -> None:
        filler = b"B" * 65536
        while True:
            try:
                os.write(in_w, filler)
            except BlockingIOError:
                break

    def _cleanup(key, proc, client, handles, raw_fd) -> None:
        session_proc._procs_discard(key, proc)
        client.close()
        for handle in handles:
            try:
                handle.close()
            except OSError:
                pass
        try:
            os.close(raw_fd)
        except OSError:
            pass

    # Subcase A: cancel(agent) wakes blocked steer write and terminates turn without hanging.
    a1 = Agent(session_id="sess-r5-3-cancel")
    in_r1, in_w1, stdin1, stdout1, peer_out1, client1, proc1, key1 = _make_backpressured_proc(
        a1, "acp-r5-3-cancel"
    )
    prompt_box1: dict[str, Any] = {}
    steer_box1: dict[str, Any] = {}
    try:
        def _run_prompt1() -> None:
            try:
                prompt_box1["outcome"] = session_proc.prompt(a1, proc1, "initial task", timeout=10.0)
            except BaseException as exc:
                prompt_box1["exc"] = exc

        p_thread1 = threading.Thread(target=_run_prompt1, daemon=True)
        p_thread1.start()
        init_msg1 = _read_initial_frame(in_r1)
        assert init_msg1["method"] == "session/prompt"

        # Fill stdin pipe while keeping stdout open.
        _fill_pipe(in_w1)

        def _run_steer1() -> None:
            steer_box1["ok"] = session_proc.steer(a1, "blocked steer on cancel")

        s_thread1 = threading.Thread(target=_run_steer1, daemon=True)
        s_thread1.start()
        time.sleep(0.06)
        assert s_thread1.is_alive()

        # Verify state.lock is NOT held while steer() is blocked on the full pipe!
        active1 = proc1.active_prompt
        assert active1 is not None
        acquired1 = active1.lock.acquire(blocking=False)
        assert acquired1 is True, "state.lock must NOT be held across blocking steer write"
        active1.lock.release()

        t0 = time.monotonic()
        session_proc.cancel(a1)
        s_thread1.join(timeout=2.0)
        p_thread1.join(timeout=2.0)
        elapsed1 = time.monotonic() - t0

        assert not s_thread1.is_alive()
        assert not p_thread1.is_alive()
        assert elapsed1 < 1.5, f"cancel on backpressured steer took {elapsed1:.2f}s"
        assert steer_box1.get("ok") is False
        assert "exc" not in prompt_box1
        assert prompt_box1["outcome"]["stop_reason"] == "cancelled"
        assert prompt_box1["outcome"]["interrupted"] is True
        assert "blocked steer on cancel" not in str(prompt_box1["outcome"]["projected_messages"])
        assert proc1.stale is True
    finally:
        _cleanup(key1, proc1, client1, (peer_out1, stdin1, stdout1), in_r1)

    # Subcase B: prompt idle/hard deadline fires on time while steer() is blocked on a full pipe.
    a2 = Agent(session_id="sess-r5-3-timeout")
    in_r2, in_w2, stdin2, stdout2, peer_out2, client2, proc2, key2 = _make_backpressured_proc(
        a2, "acp-r5-3-timeout"
    )
    prompt_box2: dict[str, Any] = {}
    steer_box2: dict[str, Any] = {}
    try:
        t_start2 = time.monotonic()

        def _run_prompt2() -> None:
            try:
                prompt_box2["outcome"] = session_proc.prompt(
                    a2, proc2, "initial timeout task", timeout=0.25, max_timeout=0.25
                )
            except BaseException as exc:
                prompt_box2["exc"] = exc

        p_thread2 = threading.Thread(target=_run_prompt2, daemon=True)
        p_thread2.start()
        init_msg2 = _read_initial_frame(in_r2)
        assert init_msg2["method"] == "session/prompt"

        # Fill stdin pipe while keeping stdout open.
        _fill_pipe(in_w2)

        def _run_steer2() -> None:
            steer_box2["ok"] = session_proc.steer(a2, "blocked steer on timeout")

        s_thread2 = threading.Thread(target=_run_steer2, daemon=True)
        s_thread2.start()
        time.sleep(0.05)
        assert s_thread2.is_alive()

        active2 = proc2.active_prompt
        assert active2 is not None
        acquired2 = active2.lock.acquire(blocking=False)
        assert acquired2 is True, "state.lock must NOT be held across blocking steer write"
        active2.lock.release()

        p_thread2.join(timeout=2.5)
        s_thread2.join(timeout=2.5)
        elapsed2 = time.monotonic() - t_start2

        assert not p_thread2.is_alive()
        assert not s_thread2.is_alive()
        assert elapsed2 < 2.0, f"prompt deadline took {elapsed2:.2f}s despite 0.25s timeout"
        assert isinstance(prompt_box2.get("exc"), AgyPromptTimeoutError)
        assert steer_box2.get("ok") is False
        assert proc2.stale is True
    finally:
        _cleanup(key2, proc2, client2, (peer_out2, stdin2, stdout2), in_r2)


def test_r6_1_permission_holding_frame_lock_bounded_on_cancel_timeout_and_settle() -> None:
    """R6-1: blocked send_permission_result holding _frame_lock never hangs cancel(), prompt timeout, _settle_predecessors(), or _submit_steer()."""
    import json
    import os
    import queue

    from acp_client import AcpClient

    def _make_pipe_proc(agent: Any, acp_sid: str):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        stdin = os.fdopen(in_w, "wb", buffering=0)
        stdout = os.fdopen(out_r, "rb", buffering=0)
        peer_out = os.fdopen(out_w, "wb", buffering=0)
        os.set_blocking(in_r, False)
        os.set_blocking(in_w, False)
        client = AcpClient(stdin, stdout)
        proc = session_proc.Proc(
            popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
            client=client,
            cwd="/tmp",
            dirs_fingerprint="fp",
            acp_session_id=acp_sid,
            warn_queue=queue.Queue(),
        )
        key = session_proc._map_key(agent)
        session_proc._procs_put(key, proc)
        return in_r, in_w, stdin, stdout, peer_out, client, proc, key

    def _fill_pipe(fd: int) -> None:
        filler = b"F" * 65536
        while True:
            try:
                os.write(fd, filler)
            except BlockingIOError:
                break

    def _read_initial(in_r: int) -> dict[str, Any]:
        buf = bytearray()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                chunk = os.read(in_r, 4096)
                if chunk:
                    buf.extend(chunk)
                    if b"\n" in buf:
                        line, _ = buf.split(b"\n", 1)
                        return json.loads(line.decode("utf-8"))
            except BlockingIOError:
                time.sleep(0.01)
        raise AssertionError("initial prompt frame was not written")

    def _cleanup(key, proc, client, handles, in_r) -> None:
        session_proc._procs_discard(key, proc)
        client.close()
        for h in handles:
            try:
                h.close()
            except OSError:
                pass
        try:
            os.close(in_r)
        except OSError:
            pass

    def _send_perm(peer_out, req_id: int) -> None:
        msg = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/request_permission",
            "params": {
                "sessionId": "s",
                "toolCall": {"name": "read_file", "kind": "read"},
                "options": [{"optionId": "allow_once", "kind": "allow_once"}],
            },
        }
        peer_out.write((json.dumps(msg) + "\n").encode("utf-8"))
        peer_out.flush()

    # Subcase A: cancel() aborts blocked permission writer holding _frame_lock promptly.
    a1 = Agent(session_id="sess-r6-1-cancel")
    in_r1, in_w1, stdin1, stdout1, peer_out1, client1, proc1, key1 = _make_pipe_proc(
        a1, "acp-r6-1-cancel"
    )
    box1: dict[str, Any] = {}
    try:
        def _run1() -> None:
            try:
                box1["outcome"] = session_proc.prompt(a1, proc1, "perm cancel", timeout=5.0)
            except BaseException as exc:
                box1["exc"] = exc

        t1 = threading.Thread(target=_run1, daemon=True)
        t1.start()
        _read_initial(in_r1)
        _fill_pipe(in_w1)
        _send_perm(peer_out1, 101)

        wait_dl = time.monotonic() + 2.0
        while not client1._frame_lock.locked():
            assert time.monotonic() < wait_dl
            time.sleep(0.01)

        t0 = time.monotonic()
        session_proc.cancel(a1)
        t1.join(timeout=2.0)
        elapsed1 = time.monotonic() - t0
        assert not t1.is_alive()
        assert elapsed1 < 1.5, f"cancel while permission held _frame_lock took {elapsed1:.2f}s"
        assert "exc" not in box1
        assert box1["outcome"]["stop_reason"] == "cancelled"
        assert not client1._frame_lock.locked()
    finally:
        _cleanup(key1, proc1, client1, (peer_out1, stdin1, stdout1), in_r1)

    # Subcase B: prompt timeout fires on time while permission worker holds _frame_lock.
    a2 = Agent(session_id="sess-r6-1-timeout")
    in_r2, in_w2, stdin2, stdout2, peer_out2, client2, proc2, key2 = _make_pipe_proc(
        a2, "acp-r6-1-timeout"
    )
    box2: dict[str, Any] = {}
    try:
        t_start2 = time.monotonic()

        def _run2() -> None:
            try:
                box2["outcome"] = session_proc.prompt(
                    a2, proc2, "perm timeout", timeout=0.25, max_timeout=0.25
                )
            except BaseException as exc:
                box2["exc"] = exc

        t2 = threading.Thread(target=_run2, daemon=True)
        t2.start()
        _read_initial(in_r2)
        _fill_pipe(in_w2)
        _send_perm(peer_out2, 102)

        wait_dl2 = time.monotonic() + 2.0
        while not client2._frame_lock.locked():
            assert time.monotonic() < wait_dl2
            time.sleep(0.01)

        t2.join(timeout=2.5)
        elapsed2 = time.monotonic() - t_start2
        assert not t2.is_alive()
        assert elapsed2 < 2.0, f"timeout while permission held _frame_lock took {elapsed2:.2f}s"
        assert isinstance(box2.get("exc"), AgyPromptTimeoutError)
        assert proc2.stale is True
        # Give woken permission worker a brief moment to unwind and release _frame_lock.
        unwind_dl = time.monotonic() + 1.0
        while client2._frame_lock.locked() and time.monotonic() < unwind_dl:
            time.sleep(0.01)
        assert not client2._frame_lock.locked()
    finally:
        _cleanup(key2, proc2, client2, (peer_out2, stdin2, stdout2), in_r2)

    # Subcase C: permission event during _settle_predecessors() stays within settle_deadline
    # even while another permission worker already owns _frame_lock on a full pipe.
    a3 = Agent(session_id="sess-r6-1-settle")
    in_r3, in_w3, stdin3, stdout3, peer_out3, client3, proc3, key3 = _make_pipe_proc(
        a3, "acp-r6-1-settle"
    )
    try:
        _fill_pipe(in_w3)
        blocker = threading.Thread(
            target=lambda: client3.send_permission_result(
                201, {"outcome": {"outcome": "cancelled"}}, write_timeout=5.0
            ),
            daemon=True,
        )
        blocker.start()
        wait_dl3 = time.monotonic() + 2.0
        while not client3._frame_lock.locked():
            assert time.monotonic() < wait_dl3
            time.sleep(0.01)

        q3: queue.Queue = queue.Queue()
        proc3.active_prompt = session_proc._ActivePromptState(
            turn_queue=q3,
            client=client3,
            acp_session_id="acp-r6-1-settle",
            active_prompt_id=2,
            initial_prompt_id=1,
            initial_written=True,
            in_flight_ids={1, 2},
            prompt_order=[1, 2],
            steer_records={2: (0, "active steer", 0)},
        )
        # Active prompt 2 finishes -> enters _settle_predecessors() waiting on predecessor 1;
        # a permission event arrives during settling while _frame_lock is held by blocker.
        q3.put(("done", {"stopReason": "end_turn"}, 2))
        q3.put(("permission", 202, {"toolCall": {"name": "bash"}}))

        t3 = time.monotonic()
        out3 = session_proc._drain_turn(a3, proc3, client3, q3, 0.35, max_timeout=0.35)
        elapsed3 = time.monotonic() - t3
        assert out3["stop_reason"] == "end_turn"
        assert proc3.stale is True
        assert elapsed3 < 1.2, f"settle with blocked permission took {elapsed3:.2f}s"
    finally:
        client3.close_stdin()
        _cleanup(key3, proc3, client3, (peer_out3, stdin3, stdout3), in_r3)

    # Subcase D: _submit_steer() enforces ONE end-to-end deadline across write_serialize_lock + _frame_lock.
    a4 = Agent(session_id="sess-r6-1-e2e")
    in_r4, in_w4, stdin4, stdout4, peer_out4, client4, proc4, key4 = _make_pipe_proc(
        a4, "acp-r6-1-e2e"
    )
    try:
        _fill_pipe(in_w4)
        q4: queue.Queue = queue.Queue()
        st4 = session_proc._ActivePromptState(
            turn_queue=q4,
            client=client4,
            acp_session_id="acp-r6-1-e2e",
            active_prompt_id=1,
            initial_prompt_id=1,
            initial_written=True,
            in_flight_ids={1},
            prompt_order=[1],
        )
        proc4.active_prompt = st4
        st4.write_serialize_lock.acquire()

        def _release_soon() -> None:
            time.sleep(0.12)
            st4.write_serialize_lock.release()

        threading.Thread(target=_release_soon, daemon=True).start()
        t4 = time.monotonic()
        status4 = session_proc._submit_steer(a4, "bounded e2e", write_timeout=0.25)
        elapsed4 = time.monotonic() - t4
        assert status4 == "not_attempted"
        assert 0.2 <= elapsed4 < 0.45, f"end-to-end steer budget drifted to {elapsed4:.2f}s"
    finally:
        _cleanup(key4, proc4, client4, (peer_out4, stdin4, stdout4), in_r4)


def test_r6_2_steer_cannot_overtake_initial_prompt_after_on_allocated() -> None:
    """R6-2: pausing initial prompt immediately after on_allocated never lets steer() write B before A on the wire."""
    agent = Agent(session_id="sess-r6-2-order")
    peer, client, proc, key = _wire_mapped_proc(agent, "acp-r6-2-order")
    prompt_box: dict[str, Any] = {}
    entered_initial_write = threading.Event()
    release_initial_write = threading.Event()
    wire_frames: list[dict[str, Any]] = []
    real_write = client._write_message

    def _wrapped_write(message: dict[str, Any], **kwargs: Any) -> bool:
        if message.get("method") == "session/prompt" and not entered_initial_write.is_set():
            entered_initial_write.set()
            assert release_initial_write.wait(timeout=3.0)
        return real_write(message, **kwargs)

    client._write_message = _wrapped_write  # type: ignore[method-assign]
    try:
        def _run_prompt() -> None:
            try:
                prompt_box["outcome"] = session_proc.prompt(agent, proc, "prompt A", timeout=5.0)
            except BaseException as exc:
                prompt_box["exc"] = exc

        p_thread = threading.Thread(target=_run_prompt, daemon=True)
        p_thread.start()
        assert entered_initial_write.wait(timeout=2.0)

        # Initial prompt A has ALREADY run on_allocated (active_prompt_id is set),
        # but has NOT yet finished writing bytes to stdin (initial_written is False).
        assert proc.active_prompt is not None
        assert proc.active_prompt.active_prompt_id is not None
        assert proc.active_prompt.initial_written is False

        # Concurrent steer() from another thread MUST be refused before writing B!
        steer_before_a: dict[str, Any] = {}

        def _try_early_steer() -> None:
            steer_before_a["status"] = session_proc._submit_steer(agent, "steer B too early")
            steer_before_a["bool"] = session_proc.steer(agent, "steer B2 too early")

        s_early = threading.Thread(target=_try_early_steer, daemon=True)
        s_early.start()
        s_early.join(timeout=2.0)
        assert not s_early.is_alive()
        assert steer_before_a["status"] == "not_attempted"
        assert steer_before_a["bool"] is False

        # Release initial prompt A; confirm A lands FIRST on the wire, then steer B lands SECOND.
        import json

        release_initial_write.set()
        first_line = peer.queue.get(timeout=2.0)
        assert first_line is not None
        first_msg = json.loads(first_line)
        wire_frames.append(first_msg)
        assert first_msg["method"] == "session/prompt"
        assert first_msg["params"]["prompt"][0]["text"] == "prompt A"

        # Wait briefly for prompt() to flip initial_written=True after _write_message returns.
        wait_dl = time.monotonic() + 2.0
        while proc.active_prompt is not None and not proc.active_prompt.initial_written:
            assert time.monotonic() < wait_dl
            time.sleep(0.005)

        assert session_proc.steer(agent, "steer B after A") is True
        second_line = peer.queue.get(timeout=2.0)
        assert second_line is not None
        second_msg = json.loads(second_line)
        wire_frames.append(second_msg)
        assert second_msg["method"] == "session/prompt"
        assert second_msg["params"]["prompt"][0]["text"] == "steer B after A"
        assert len(wire_frames) == 2

        peer.send({"jsonrpc": "2.0", "id": first_msg["id"], "result": {"stopReason": "cancelled"}})
        peer.send({"jsonrpc": "2.0", "id": second_msg["id"], "result": {"stopReason": "end_turn"}})
        p_thread.join(timeout=2.0)
        assert not p_thread.is_alive()
        assert "exc" not in prompt_box
        assert prompt_box["outcome"]["stop_reason"] == "end_turn"
    finally:
        release_initial_write.set()
        session_proc._procs_discard(key, proc)
        client.close()
        peer.close()


def test_r6_3_turn_completion_waits_for_active_steer_writer_flush_failure() -> None:
    """R6-3: a queued 'done' response cannot commit success while an active steer writer is blocked in flush() before raising."""
    import json
    import os
    import queue

    from acp_client import AcpClient, AcpWriteUncertainError

    class _BlockingFlushStdin:
        def __init__(self) -> None:
            self.frames: list[dict[str, Any]] = []
            self.steer_delivered = threading.Event()
            self.release_flush = threading.Event()
            self.flush_error: Exception | None = OSError("flush failed after delivery")

        def write(self, data: bytes) -> int:
            decoded = json.loads(data.decode("utf-8"))
            self.frames.append(decoded)
            if len(self.frames) == 2:
                self.steer_delivered.set()
            return len(data)

        def flush(self) -> None:
            if len(self.frames) == 2:
                self.release_flush.wait(timeout=5.0)
                if self.flush_error is not None:
                    raise self.flush_error

        def close(self) -> None:
            self.release_flush.set()

    # Subcase A: done arrives while steer flush() is blocked -> turn waits, then raises AcpWriteUncertainError.
    agent = Agent(session_id="sess-r6-3-flush")
    requeued: list[str] = []
    agent.steer = lambda text: requeued.append(text)  # type: ignore[attr-defined]
    stdin = _BlockingFlushStdin()
    out_r, out_w = os.pipe()
    stdout = os.fdopen(out_r, "rb", buffering=0)
    peer_out = os.fdopen(out_w, "wb", buffering=0)
    client = AcpClient(stdin, stdout)
    proc = session_proc.Proc(
        popen=_Live(),
        client=client,
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r6-3-flush",
        warn_queue=queue.Queue(),
    )
    key = session_proc._map_key(agent)
    session_proc._procs_put(key, proc)
    prompt_box: dict[str, Any] = {}
    steer_box: dict[str, Any] = {}
    try:
        def _run_prompt() -> None:
            try:
                prompt_box["outcome"] = session_proc.prompt(agent, proc, "init task", timeout=3.0)
            except BaseException as exc:
                prompt_box["exc"] = exc

        p_thread = threading.Thread(target=_run_prompt, daemon=True)
        p_thread.start()

        wait_init = time.monotonic() + 2.0
        while proc.active_prompt is None or not proc.active_prompt.initial_written:
            assert time.monotonic() < wait_init
            time.sleep(0.005)
        init_id = stdin.frames[0]["id"]

        def _run_steer() -> None:
            steer_box["status"] = session_proc._submit_steer(agent, "steer flush crash")

        s_thread = threading.Thread(target=_run_steer, daemon=True)
        s_thread.start()
        assert stdin.steer_delivered.wait(timeout=2.0)
        steer_id = stdin.frames[1]["id"]
        assert proc.active_prompt is not None
        assert proc.active_prompt.active_writers == 1

        # Deliver BOTH prompt responses BEFORE releasing flush()!
        peer_out.write((json.dumps({"jsonrpc": "2.0", "id": init_id, "result": {"stopReason": "cancelled"}}) + "\n").encode("utf-8"))
        peer_out.write((json.dumps({"jsonrpc": "2.0", "id": steer_id, "result": {"stopReason": "end_turn"}}) + "\n").encode("utf-8"))
        peer_out.flush()
        time.sleep(0.08)

        # Turn MUST still be waiting for the active steer writer (must NOT commit success early!).
        assert p_thread.is_alive(), "turn committed success before active steer writer finished flush()"

        # Release flush() so it raises OSError -> AcpWriteUncertainError.
        stdin.release_flush.set()
        s_thread.join(timeout=2.0)
        p_thread.join(timeout=2.0)
        assert not s_thread.is_alive()
        assert not p_thread.is_alive()
        assert steer_box.get("status") == "uncertain"
        assert isinstance(prompt_box.get("exc"), AcpWriteUncertainError)
        assert "outcome" not in prompt_box
        assert proc.stale is True
        assert requeued == []
        assert getattr(prompt_box["exc"], "pending_steer", None) is None
    finally:
        stdin.release_flush.set()
        session_proc._procs_discard(key, proc)
        for handle in (peer_out, stdout):
            try:
                handle.close()
            except OSError:
                pass
        client.close()

    # Subcase B: active_writers never clears before settle_deadline -> marks stale & raises AcpWriteUncertainError.
    a2 = Agent(session_id="sess-r6-3-timeout")
    q2: queue.Queue = queue.Queue()
    p2 = _turn_proc()
    st2 = session_proc._ActivePromptState(
        turn_queue=q2,
        client=None,
        acp_session_id="acp-r6-3-timeout",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        active_writers=1,
        in_flight_ids={1},
        prompt_order=[1],
    )
    p2.active_prompt = st2
    q2.put(("done", {"stopReason": "end_turn"}, 1))
    t0 = time.monotonic()
    with pytest.raises(AcpWriteUncertainError, match="did not finish before turn completion"):
        session_proc._drain_turn(a2, p2, None, q2, 0.25, max_timeout=0.25)  # type: ignore[arg-type]
    elapsed = time.monotonic() - t0
    assert p2.stale is True
    assert 0.15 <= elapsed < 1.0


def test_r6_4_submit_steer_fallback_stream_and_post_alloc_errors_never_replay() -> None:
    """R6-4: _write_stream None/RuntimeError/TypeError/flush failures and post-allocation unexpected errors classify as 'uncertain' (never 'not_attempted' replay)."""
    import queue

    from acp_client import AcpClient, AcpWriteUncertainError

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    def _run_stream_case(tag: str, stream: Any) -> None:
        agent = Agent(session_id=f"sess-r6-4-{tag}")
        out = _BlockingEmptyStdout()
        client = AcpClient(stream, out)
        q: queue.Queue = queue.Queue()
        client.register_queue(q)
        proc = session_proc.Proc(
            popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
            client=client,
            cwd="/tmp",
            dirs_fingerprint="fp",
            acp_session_id=f"acp-r6-4-{tag}",
        )
        proc.active_prompt = session_proc._ActivePromptState(
            turn_queue=q,
            client=client,
            acp_session_id=f"acp-r6-4-{tag}",
            active_prompt_id=1,
            initial_prompt_id=1,
            initial_written=True,
            in_flight_ids={1},
            prompt_order=[1],
        )
        key = session_proc._map_key(agent)
        session_proc._procs_put(key, proc)
        try:
            assert session_proc._submit_steer(agent, f"steer {tag}") == "uncertain"
            assert proc.stale is True
            assert isinstance(proc.active_prompt.uncertain_error, AcpWriteUncertainError)
            # Drain sees the uncertain error instead of silently succeeding.
            q.put(("done", {"stopReason": "end_turn"}, 1))
            with pytest.raises(AcpWriteUncertainError):
                session_proc._drain_turn(agent, proc, client, q, 2.0)
        finally:
            session_proc._procs_discard(key, proc)
            out.close()
            client.close()

    # 1. None returned without consuming data.
    class _NoneWriter:
        def write(self, _data: bytes) -> None:
            return None

    _run_stream_case("none", _NoneWriter())

    # 2. Prefix accepted then RuntimeError.
    class _PrefixRuntimeWriter:
        def __init__(self) -> None:
            self.prefix = bytearray()

        def write(self, data: bytes) -> int:
            self.prefix.extend(data[:5])
            raise RuntimeError("runtime failure mid-write")

    _run_stream_case("prefix-runtime", _PrefixRuntimeWriter())

    # 3. Prefix accepted then TypeError.
    class _PrefixTypeWriter:
        def __init__(self) -> None:
            self.prefix = bytearray()

        def write(self, data: bytes) -> int:
            self.prefix.extend(data[:5])
            raise TypeError("type failure mid-write")

    _run_stream_case("prefix-type", _PrefixTypeWriter())

    # 4. Full write then flush() raises OSError.
    class _FlushFailWriter:
        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            raise OSError("flush boom")

    _run_stream_case("flush-fail", _FlushFailWriter())

    # 5. Custom client raising unexpected RuntimeError AFTER on_allocated -> 'uncertain' (never 'not_attempted').
    class _PostAllocCrashClient:
        def send_request(
            self,
            _method: str,
            _params: dict[str, Any],
            *,
            pre_write_event: tuple[Any, ...] | None = None,
            on_allocated: Any = None,
            cancel_event: Any = None,
            write_timeout: float | None = None,
            deadline: float | None = None,
        ) -> int:
            del pre_write_event, cancel_event, write_timeout, deadline
            if on_allocated is not None:
                on_allocated(2)
            raise RuntimeError("unexpected post-allocation boom")

        def fail_unclaimed(self, _outcome: str, **_kwargs: Any) -> None:
            pass

    a5 = Agent(session_id="sess-r6-4-post-alloc")
    c5 = _PostAllocCrashClient()
    q5: queue.Queue = queue.Queue()
    p5 = session_proc.Proc(
        popen=type("_LivePopen", (), {"poll": lambda self: None, "returncode": None})(),
        client=c5,  # type: ignore[arg-type]
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r6-4-post-alloc",
    )
    p5.active_prompt = session_proc._ActivePromptState(
        turn_queue=q5,
        client=c5,
        acp_session_id="acp-r6-4-post-alloc",
        active_prompt_id=1,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1},
        prompt_order=[1],
    )
    key5 = session_proc._map_key(a5)
    session_proc._procs_put(key5, p5)
    try:
        assert session_proc._submit_steer(a5, "post alloc crash") == "uncertain"
        assert p5.stale is True
        assert isinstance(p5.active_prompt.uncertain_error, AcpWriteUncertainError)
        assert p5.active_prompt.active_writers == 0
    finally:
        session_proc._procs_discard(key5, p5)


def test_r7_1_fallback_stalled_permission_flush_during_predecessor_settling() -> None:
    """R7-1: a permission arriving during _settle_predecessors() on a fallback stream whose flush() blocks indefinitely exits within settle_deadline and marks proc.stale."""
    import queue

    from acp_client import AcpClient

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    class _StalledPermFlushStream:
        def __init__(self) -> None:
            self.write_calls = 0
            self.flush_entered = threading.Event()
            self.release_flush = threading.Event()

        def write(self, data: bytes) -> int:
            self.write_calls += 1
            return len(data)

        def flush(self) -> None:
            self.flush_entered.set()
            self.release_flush.wait(timeout=30.0)

        def close(self) -> None:
            pass

    # Subcase A: predecessor settles after stalled permission times out -> drain finishes cleanly
    # within bounded settle budget (no hang, no false steer error) and marks proc.stale = True.
    agent_a = Agent(session_id="sess-r7-1-settle-perm-a")
    stream_a = _StalledPermFlushStream()
    out_a = _BlockingEmptyStdout()
    client_a = AcpClient(stream_a, out_a)
    q_a: queue.Queue = queue.Queue()
    proc_a = session_proc.Proc(
        popen=_Live(),
        client=client_a,
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r7-1-settle-perm-a",
        warn_queue=queue.Queue(),
    )
    proc_a.active_prompt = session_proc._ActivePromptState(
        turn_queue=q_a,
        client=client_a,
        acp_session_id="acp-r7-1-settle-perm-a",
        active_prompt_id=2,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
    )
    # Active steer prompt (id=2) finishes while predecessor (id=1) is still in flight;
    # during _settle_predecessors(), a permission arrives on the stalled fallback stream,
    # followed by predecessor id=1 completing.
    q_a.put(("done", {"stopReason": "end_turn"}, 2))
    q_a.put(("permission", 901, {"toolCall": {"name": "read_file"}, "options": []}))
    q_a.put(("done", {"stopReason": "cancelled"}, 1))
    try:
        t0 = time.monotonic()
        outcome_a = session_proc._drain_turn(
            agent_a, proc_a, client_a, q_a, 0.35, max_timeout=0.35
        )
        elapsed_a = time.monotonic() - t0
        assert elapsed_a < 1.0, f"settle with stalled permission flush took {elapsed_a:.2f}s"
        assert stream_a.flush_entered.is_set()
        assert outcome_a["stop_reason"] == "end_turn"
        assert proc_a.stale is True
        assert client_a.transport_retired is True
        assert not client_a._frame_lock.locked()
        assert not client_a._write_lock.locked()

        out_a.close()
        t_close = time.monotonic()
        client_a.close()
        assert time.monotonic() - t_close < 0.5
    finally:
        stream_a.release_flush.set()
        out_a.close()
        client_a.close()

    # Subcase B: predecessor never completes after stalled permission -> exits at settle_deadline,
    # marks proc.stale = True, and retires transport cleanly.
    agent_b = Agent(session_id="sess-r7-1-settle-perm-b")
    stream_b = _StalledPermFlushStream()
    out_b = _BlockingEmptyStdout()
    client_b = AcpClient(stream_b, out_b)
    q_b: queue.Queue = queue.Queue()
    proc_b = session_proc.Proc(
        popen=_Live(),
        client=client_b,
        cwd="/tmp",
        dirs_fingerprint="fp",
        acp_session_id="acp-r7-1-settle-perm-b",
        warn_queue=queue.Queue(),
    )
    proc_b.active_prompt = session_proc._ActivePromptState(
        turn_queue=q_b,
        client=client_b,
        acp_session_id="acp-r7-1-settle-perm-b",
        active_prompt_id=2,
        initial_prompt_id=1,
        initial_written=True,
        in_flight_ids={1, 2},
        prompt_order=[1, 2],
    )
    q_b.put(("done", {"stopReason": "end_turn"}, 2))
    q_b.put(("permission", 902, {"toolCall": {"name": "read_file"}, "options": []}))
    try:
        t0 = time.monotonic()
        outcome_b = session_proc._drain_turn(
            agent_b, proc_b, client_b, q_b, 0.30, max_timeout=0.30
        )
        elapsed_b = time.monotonic() - t0
        assert 0.20 <= elapsed_b < 1.0, f"settle deadline exit took {elapsed_b:.2f}s"
        assert stream_b.flush_entered.is_set()
        assert outcome_b["stop_reason"] == "end_turn"
        assert proc_b.stale is True
        assert client_b.transport_retired is True

        out_b.close()
        t_close = time.monotonic()
        client_b.close()
        assert time.monotonic() - t_close < 0.5
    finally:
        stream_b.release_flush.set()
        out_b.close()
        client_b.close()









# --- v0.2.15: close/cancel are owned by the agent that started the child -----


def test_foreign_agent_close_session_leaves_the_owner_child_running(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-close")
    world.write({"session_id": "acp-owned-close"})
    proc = ensure(world.agent).proc
    # A /btw or background-review fork reuses the parent's session id.
    fork = Agent(session_id=world.agent.session_id)
    close_session(fork)
    assert proc.reaped is False
    assert proc.popen.poll() is None
    assert session_proc._lookup(world.agent) is proc
    assert session_proc._lookup(fork) is proc
    assert has_live(world.agent) is True
    assert "session/close" not in _methods(world.report())
    # The owner's own close still reaps the child it started.
    close_session(world.agent)
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert has_live(world.agent) is False


def test_foreign_agent_close_session_mid_turn_lets_the_turn_finish(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-midturn")
    world.write({
        "session_id": "acp-owned-midturn",
        "prompts": [
            {
                "updates_during": ["working"],
                "permission": {
                    "id": 9001,
                    "toolCall": {"name": "read", "kind": "read"},
                    "options": PERMISSION_OPTIONS,
                },
                "stopReason": "end_turn",
            }
        ],
    })
    proc = ensure(world.agent).proc
    fork = Agent(session_id=world.agent.session_id)
    at_permission = threading.Event()
    release = threading.Event()

    def hold_permission(*_args, **_kwargs):
        at_permission.set()
        release.wait(timeout=10)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", hold_permission)
    holder: dict = {}

    def run() -> None:
        try:
            holder["result"] = prompt(world.agent, proc, "hi", timeout=10)
        except BaseException as exc:  # pragma: no cover - surfaced by assertions
            holder["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert at_permission.wait(timeout=10)
        assert proc.active_prompt is not None
        # The fork finishes its shared-session review while the owner is mid-turn.
        close_session(fork)
        assert proc.reaped is False
        assert proc.popen.poll() is None
        assert has_live(world.agent) is True
        assert "session/close" not in _methods(world.report())
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert "exc" not in holder, holder.get("exc")
        assert holder["result"]["stop_reason"] == "end_turn"
        assert "session/close" not in _methods(world.report())
    finally:
        release.set()
        if thread.is_alive():
            thread.join(timeout=5)
    close_session(world.agent)
    assert proc.reaped is True
    assert proc.popen.poll() is not None


def test_foreign_agent_cancel_does_not_reach_the_owner_child(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-cancel")
    world.write({"session_id": "acp-owned-cancel"})
    proc = ensure(world.agent).proc
    fork = Agent(session_id=world.agent.session_id)
    session_proc.cancel(fork)
    assert [item for item in world.report().get("notifications") or []] == []
    assert proc.cancel_epoch == 0
    assert proc.popen.poll() is None
    # The owner's interrupt is unchanged.
    session_proc.cancel(world.agent)
    notes = world.wait(
        lambda report: any(
            item.get("method") == "session/cancel" for item in report.get("notifications") or []
        )
    )
    assert [item["method"] for item in notes.get("notifications") or []] == ["session/cancel"]
    assert proc.cancel_epoch == 1
    assert proc.popen.poll() is None
    close_session(world.agent)
    assert proc.popen.poll() is not None


class _LivePopen:
    """Minimal live ``Popen`` stand-in for unit-level ``Proc`` fixtures."""

    returncode = None
    pid = None

    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def poll(self):
        return 0 if (self.terminated or self.killed) else None

    def wait(self, timeout=None):
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def _rebuilt_agent(old_agent: Agent) -> Agent:
    """A second agent object for the same Hermes session, as Hermes rebuilds."""
    rebuilt = Agent(session_id=old_agent.session_id, platform=old_agent.platform)
    rebuilt.session_db = old_agent.session_db
    return rebuilt


def test_rebuilt_agent_takeover_retires_the_old_child_and_resumes_the_session(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-takeover-idle")
    world.write({"session_id": "acp-takeover-idle"})
    old_agent = world.agent
    first = ensure(old_agent)
    assert session_proc.persist_binding(old_agent, first.proc) is True
    binding = dict(old_agent.session_db.values[(old_agent.session_id, "hermes_agy_acp")])
    rebuilt = _rebuilt_agent(old_agent)
    resumed = ensure(rebuilt)
    # A child started by another agent object is never adopted: it is retired
    # under its own owner, so the UDS registration identity stays consistent.
    assert resumed.proc is not first.proc
    assert first.proc.popen.poll() is not None
    # Registration identity survives the reap, so the old agent is the one
    # unregistered from the UDS bridge rather than the rebuilt agent.
    assert world.mcp.unregisters == [old_agent]
    # The rebuilt agent registers its own child and resumes the ACP thread.
    assert world.mcp.registers == [old_agent, rebuilt]
    assert resumed.is_new_session is False
    assert "session/resume" in _methods(world.report())
    assert resumed.proc.agent_ref is rebuilt
    assert old_agent.session_db.values[(old_agent.session_id, "hermes_agy_acp")] == binding
    # The retired agent's late close is a no-op; the new owner reaps cleanly.
    close_session(old_agent)
    assert resumed.proc.reaped is False
    assert resumed.proc.popen.poll() is None
    assert world.mcp.unregisters == [old_agent]
    close_session(rebuilt)
    assert resumed.proc.reaped is True
    assert resumed.proc.popen.poll() is not None
    assert world.mcp.unregisters == [old_agent, rebuilt]


def test_rebuilt_agent_takeover_drops_a_stale_childs_binding(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-takeover-stale")
    world.write({"session_id": "acp-takeover-stale"})
    old_agent = world.agent
    first = ensure(old_agent)
    assert session_proc.persist_binding(old_agent, first.proc) is True
    first.proc.stale = True
    rebuilt = _rebuilt_agent(old_agent)
    resumed = ensure(rebuilt)
    # A stale child's ACP session cannot be resumed, so the binding goes too.
    assert resumed.proc is not first.proc
    assert resumed.is_new_session is True
    assert "session/resume" not in _methods(world.report())
    assert old_agent.session_db.values.get((old_agent.session_id, "hermes_agy_acp")) is None
    assert world.mcp.unregisters == [old_agent]
    assert world.mcp.registers == [old_agent, rebuilt]
    close_session(rebuilt)
    assert world.mcp.unregisters == [old_agent, rebuilt]


def test_rebuilt_agent_takeover_drops_a_dead_childs_binding(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-takeover-dead")
    world.write({"session_id": "acp-takeover-dead"})
    old_agent = world.agent
    first = ensure(old_agent)
    assert session_proc.persist_binding(old_agent, first.proc) is True
    first.proc.popen.kill()
    first.proc.popen.wait()
    assert first.proc.popen.poll() is not None
    rebuilt = _rebuilt_agent(old_agent)
    resumed = ensure(rebuilt)
    assert resumed.proc is not first.proc
    assert resumed.is_new_session is True
    assert "session/resume" not in _methods(world.report())
    assert old_agent.session_db.values.get((old_agent.session_id, "hermes_agy_acp")) is None
    assert world.mcp.unregisters == [old_agent]
    close_session(rebuilt)
    assert world.mcp.unregisters == [old_agent, rebuilt]


def test_foreign_agent_steer_does_not_reach_the_owner_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-steer")
    world.write({
        "session_id": "acp-owned-steer",
        "prompts": [
            {
                "permission": {
                    "id": 9101,
                    "toolCall": {"name": "read", "kind": "read"},
                    "options": PERMISSION_OPTIONS,
                },
                "stopReason": "end_turn",
            }
        ],
    })
    proc = ensure(world.agent).proc
    fork = Agent(session_id=world.agent.session_id)
    at_permission = threading.Event()
    release = threading.Event()

    def hold_permission(*_args, **_kwargs):
        at_permission.set()
        release.wait(timeout=10)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", hold_permission)
    holder: dict = {}

    def run() -> None:
        try:
            holder["result"] = prompt(world.agent, proc, "hi", timeout=10)
        except BaseException as exc:  # pragma: no cover - surfaced by assertions
            holder["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert at_permission.wait(timeout=10)
        assert proc.active_prompt is not None
        assert session_proc.steer(fork, "sneaky steer") is False
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert "exc" not in holder, holder.get("exc")
        assert holder["result"]["stop_reason"] == "end_turn"
        assert _methods(world.report()).count("session/prompt") == 1
        # The owner's own steer still reaches its running prompt.
        assert "sneaky steer" not in _prompt_text(world.report())
    finally:
        release.set()
        if thread.is_alive():
            thread.join(timeout=5)
    close_session(world.agent)
    assert proc.reaped is True


def test_rebuilt_agent_takeover_mid_turn_detaches_the_old_child(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-takeover-midturn")
    world.write({"session_id": "acp-takeover-midturn"})
    old_agent = world.agent
    with session_proc.active_turn(old_agent):
        first = ensure(old_agent)
        assert first.proc.active_turns == 1
        assert session_proc.persist_binding(old_agent, first.proc) is True
        rebuilt = _rebuilt_agent(old_agent)
        resumed = ensure(rebuilt)
        # The in-flight child is detached to retire on idle, never clobbered.
        assert first.proc.retire_on_idle is True
        assert first.proc.reaped is False
        assert first.proc.popen.poll() is None
        assert first.proc.agent_ref is old_agent
        key = session_proc._map_key(old_agent)
        with session_proc._GUARD:
            assert first.proc in session_proc._DETACHED_BY_KEY.get(key, set())
        assert resumed.proc is not first.proc
        assert resumed.is_new_session is False
        assert resumed.proc.agent_ref is rebuilt
        # The old owner can still cancel its own draining child.
        session_proc.cancel(old_agent)
        assert first.proc.cancel_epoch == 1
        report = world.wait(
            lambda item: any(
                note.get("method") == "session/cancel"
                for note in item.get("notifications") or []
            )
        )
        notes = [
            item
            for item in report.get("notifications") or []
            if item.get("method") == "session/cancel"
        ]
        assert notes and notes[0]["params"]["sessionId"] == "acp-takeover-midturn"
    # Turn exit reaps the drained child and unregisters only its own owner.
    assert first.proc.popen.poll() is not None
    assert world.mcp.unregisters == [old_agent]
    assert resumed.proc.popen.poll() is None
    assert resumed.proc.reaped is False
    close_session(rebuilt)
    assert resumed.proc.popen.poll() is not None
    assert world.mcp.unregisters == [old_agent, rebuilt]


def test_ensure_reuse_inside_active_turn_pins_the_frame(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-reuse-frame")
    world.write({"session_id": "acp-reuse-frame"})
    first = ensure(world.agent)
    assert first.proc.active_turns == 0
    with session_proc.active_turn(world.agent):
        again = ensure(world.agent)
        assert again.proc is first.proc
        assert again.is_new_session is False
        assert first.proc.active_turns == 1
    assert first.proc.active_turns == 0
    assert first.proc.popen.poll() is None
    close_session(world.agent)
    assert first.proc.popen.poll() is not None


def test_foreign_close_session_cannot_pop_a_child_published_after_its_fast_path(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-pop-race")
    del world.agent
    owner = Agent(session_id="sess-pop-race")
    fork = Agent(session_id="sess-pop-race")
    key = session_proc._map_key(owner)
    seen: list[Any] = []
    real_pop = session_proc._pop_for_reap

    def spy(key_arg, *, owner=None):
        seen.append(owner)
        return real_pop(key_arg, owner=owner)

    monkeypatch.setattr(session_proc, "_pop_for_reap", spy)
    popen = _LivePopen()
    proc = session_proc.Proc(
        popen=popen,
        client=None,
        cwd=str(world.work),
        dirs_fingerprint="fp",
        acp_session_id="acp-pop-race",
        hermes_session_id="sess-pop-race",
        agent_ref=owner,
    )
    holding = threading.Event()
    release_key = threading.Event()
    holder_exit = threading.Event()

    def hold_key() -> None:
        with session_proc._hold_key(key):
            holding.set()
            release_key.wait(timeout=10)
        holder_exit.set()

    holder = threading.Thread(target=hold_key)
    holder.start()
    closer: dict = {}
    try:
        assert holding.wait(timeout=5)
        # The fork's fast path sees an empty map and blocks on the key lock.
        closer["thread"] = threading.Thread(
            target=lambda: session_proc.close_session(fork)
        )
        closer["thread"].start()
        time.sleep(0.05)
        session_proc._procs_put(key, proc)
        assert session_proc._lookup(owner) is proc
        release_key.set()
        holder.join(timeout=5)
        assert holder_exit.is_set()
        closer["thread"].join(timeout=5)
        assert not closer["thread"].is_alive()
        # The locked re-check ran and refused the foreign pop.
        assert seen == [fork]
        assert proc.reaped is False
        assert popen.poll() is None
        assert session_proc._lookup(owner) is proc
    finally:
        release_key.set()
        holder.join(timeout=5)
        thread = closer.get("thread")
        if thread is not None:
            thread.join(timeout=5)
        close_session(owner)
    assert proc.reaped is True
    assert popen.poll() is not None


def test_agy_exited_stderr_tail_scrubs_before_it_bounds(monkeypatch) -> None:
    secret = "boundary-secret-9f3c2a1b7d4e0c5f8a6b3"  # 40 chars
    filler = "x" * 350
    tail = "q" * 380
    raw = f"{filler}{secret}{tail}"
    # The old slice point landed inside the secret, so half of it survived.
    cut = len(raw) - session_proc._AGY_EXITED_STDERR_CHARS
    assert len(filler) < cut < len(filler) + len(secret)
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        stderr_parts=[raw],
    )
    monkeypatch.setattr(
        session_proc, "_attachment_secret_tuple", lambda _p, *, strict=False: (secret,)
    )
    out = session_proc._agy_exited_stderr_tail(proc)
    assert secret[20:] not in out
    assert secret not in out
    assert len(out) <= session_proc._AGY_EXITED_STDERR_CHARS
    assert "\n" not in out


def test_agy_exited_stderr_tail_scrubs_pattern_credentials_and_newlines(monkeypatch) -> None:
    bearer = "opaque-bearer-9x7z2k"
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        stderr_parts=[f"transport closed\nAuthorization: Bearer {bearer}\n"],
    )
    monkeypatch.setattr(
        session_proc, "_attachment_secret_tuple", lambda _p, *, strict=False: ()
    )
    out = session_proc._agy_exited_stderr_tail(proc)
    assert bearer not in out
    assert "transport closed" in out
    assert "\n" not in out


def test_agy_exited_stderr_tail_fails_closed_when_secrets_are_unavailable(
    monkeypatch,
) -> None:
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        stderr_parts=["child died holding a secret"],
    )

    def boom(_proc, *, strict=False):
        raise RuntimeError("attachment unavailable")

    monkeypatch.setattr(session_proc, "_attachment_secret_tuple", boom)
    assert session_proc._agy_exited_stderr_tail(proc) == "<unavailable>"


def test_agy_exited_stderr_tail_fails_closed_when_attachment_secrets_raise(
    monkeypatch,
) -> None:
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        attachment={"entry": {"env": []}, "forwarded_secrets": ["raw-secret-value"]},
        stderr_parts=["child died holding raw-secret-value"],
    )

    def boom(_attachment):
        raise RuntimeError("secret extraction failed")

    monkeypatch.setattr(session_proc, "attachment_secrets", boom)
    assert session_proc._agy_exited_stderr_tail(proc) == "<unavailable>"


def test_agy_exited_stderr_tail_fails_closed_on_a_malformed_attachment() -> None:
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        attachment="not-a-mapping",
        stderr_parts=["child died holding raw-secret-value"],
    )
    assert session_proc._agy_exited_stderr_tail(proc) == "<unavailable>"


def test_agy_exited_warning_sanitizes_the_child_supplied_version(caplog) -> None:
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
        agy_version="1.0.0\nFORGED where=evil code=99",
    )
    caplog.set_level(logging.WARNING, logger="session_proc")
    error = session_proc._agy_exited(proc, where="startup")
    assert error.code == "agy_exited:0"
    lines = [
        record.getMessage()
        for record in caplog.records
        if "agy exited:" in record.getMessage()
    ]
    assert len(lines) == 1
    message = lines[0]
    assert "\n" not in message
    assert "where=startup" in message
    assert "agy_version=1.0.0 FORGED where=evil code=99" in message


def test_agy_exited_error_survives_a_failing_log(monkeypatch) -> None:
    proc = session_proc.Proc(
        popen=_LivePopen(),
        client=None,
        cwd="/tmp",
        dirs_fingerprint="fp",
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("log handler exploded")

    monkeypatch.setattr(session_proc.logger, "warning", boom)
    error = session_proc._agy_exited(proc, where="prompt")
    assert error.code == "agy_exited:0"


def test_owner_close_session_reaps_after_a_same_agent_model_switch(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-switch", model="gemini-4-neon")
    world.write({"session_id": "acp-owned-switch", "session_models": _sample_session_models()})
    proc = ensure(world.agent).proc
    world.agent.model = "claude-sonnet-5-5"
    switched = ensure(world.agent)
    assert switched.proc is proc
    assert switched.is_new_session is False
    assert proc.agent_ref is world.agent
    close_session(world.agent)
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert has_live(world.agent) is False


def test_close_session_still_reaps_a_child_with_no_recorded_owner(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-owned-synthetic")
    world.write({"session_id": "acp-owned-synthetic"})
    proc = ensure(world.agent).proc
    proc.agent_ref = None
    fork = Agent(session_id=world.agent.session_id)
    close_session(fork)
    assert proc.reaped is True
    assert proc.popen.poll() is not None


def test_agy_exited_warning_records_state_and_scrubs_the_stderr_tail(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-exited-warn")
    bearer = "opaque-token-value-9f3c"
    world.write({
        "session_id": "acp-exited-warn",
        "die_on": ["session/prompt"],
        "exit_code": 0,
        "stderr": (
            "transport closed by peer\n"
            f"Authorization: Bearer {bearer}\n"
            f"bootstrap={world.mcp.bootstrap}\n"
        ),
    })
    proc = ensure(world.agent).proc
    caplog.set_level(logging.WARNING, logger="session_proc")
    with pytest.raises(session_proc.AgyExitedError) as exited:
        prompt(world.agent, proc, "hi", timeout=5)
    assert exited.value.code == "agy_exited:0"
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "agy exited:" in record.getMessage()
    ]
    assert len(lines) == 1
    message = lines[0]
    assert "code=0" in message
    assert "where=prompt" in message
    assert "agy_version=1.0.0" in message
    assert "reaped=" in message
    assert "retire_on_idle=" in message
    assert "stale=" in message
    assert "transport closed by peer" in message
    assert bearer not in message
    assert world.mcp.bootstrap not in message
    assert "\n" not in message


@pytest.mark.parametrize("degraded,expected", [(False, True), (True, False)])
def test_permission_forwards_uds_bridge_state(
    monkeypatch, tmp_path: Path, degraded: bool, expected: bool
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-uds-flag")
    world.write(
        {
            "session_id": "acp-uds-flag",
            "prompts": [
                {
                    "permission": {
                        "id": 7301,
                        "toolCall": {
                            "name": "call_mcp_tool",
                            "kind": "execute",
                            "rawInput": {
                                "ServerName": "hermes-tools",
                                "ToolName": "remote_machines",
                                "Arguments": {},
                            },
                        },
                        "options": PERMISSION_OPTIONS,
                    },
                    "stopReason": "end_turn",
                }
            ],
        }
    )
    proc = ensure(world.agent).proc
    proc.attachment = dict(proc.attachment, degraded=degraded)
    seen: list[object] = []

    def spy(*_args, **kwargs):
        seen.append(kwargs.get("hermes_tools_uds_active"))
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", spy)
    result = prompt(world.agent, proc, "hi", timeout=5)
    assert result["stop_reason"] == "end_turn"
    assert seen == [expected]
    close_session(world.agent)


def test_default_handle_permission_fails_closed_on_uds_flag(monkeypatch) -> None:
    seen: list[object] = []

    def spy(*_args, **kwargs):
        seen.append(kwargs.get("hermes_tools_uds_active"))
        return {"outcome": {"outcome": "cancelled"}}

    monkeypatch.setattr(session_proc, "decide", spy)

    class _Client:
        def notify(self, *_args, **_kwargs) -> None:
            return None

        def fail_unclaimed(self, *_args, **_kwargs) -> None:
            return None

        def wake_writer(self) -> None:
            return None

    session_proc._handle_permission(
        _Client(),
        1,
        {"toolCall": {"name": "call_mcp_tool"}, "options": PERMISSION_OPTIONS},
    )
    assert seen == [False]


def _load_entry_module():
    import importlib.util
    import uuid

    module_name = "sessionproc_entry_" + uuid.uuid4().hex
    init_file = os.path.join(str(_ROOT), "__init__.py")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[str(_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [str(_ROOT)]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, module_name


def _drop_entry_module(module_name: str) -> None:
    for key in list(sys.modules):
        if key == module_name or key.startswith(module_name + "."):
            sys.modules.pop(key, None)


def test_remote_approval_card_pauses_prompt_idle_until_settled(monkeypatch) -> None:
    """An open Hermes approval card for a remote_* call must pause agy idle.

    The plugin hooks (on_session_prompt / on_session_prompt_settled) keep the
    agy prompt idle timer from expiring while a person-answered card is open.
    """
    import queue

    from providers import unregister_provider

    module, module_name = _load_entry_module()
    hooks: dict[str, object] = {}

    class Ctx:
        def has_capability(self, name: str) -> bool:
            return name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj) -> None:
            self.spec = spec_obj

        def on_unload(self, fn) -> None:
            self.unload = fn

        def register_hook(self, name: str, fn, **kwargs) -> None:
            del kwargs
            hooks[name] = fn

    try:
        module.register(Ctx())
        assert set(hooks) == {"on_session_prompt", "on_session_prompt_settled"}
        tracked = sys.modules[f"{module_name}.session_proc"]
        sid = "sess-remote-approval-card"
        agent = type("ApprovalAgent", (), {"session_id": sid})()
        proc = tracked.Proc(
            popen=type("Live", (), {"poll": lambda self: None})(),
            client=None,
            cwd="/tmp",
            dirs_fingerprint="fp",
        )
        turn_queue: queue.Queue = queue.Queue()

        def _card_lifecycle() -> None:
            time.sleep(0.1)
            # Hermes opens the approval card for the remote_* permission.
            hooks["on_session_prompt"](session_id=sid, prompt_id="card-remote-1", kind="approval")
            time.sleep(0.45)  # well past the 0.15s agy idle window
            hooks["on_session_prompt_settled"](session_id=sid, prompt_id="card-remote-1")
            turn_queue.put(("done", {"stopReason": "end_turn"}))

        threading.Thread(target=_card_lifecycle, daemon=True).start()
        started = time.monotonic()
        result = tracked._drain_turn(  # pyright: ignore[reportArgumentType]
            agent, proc, None, turn_queue, 0.15, max_timeout=2.0
        )
        elapsed = time.monotonic() - started
        assert result["stop_reason"] == "end_turn"
        assert result["interrupted"] is False
        assert elapsed >= 0.5
        assert elapsed < 1.8
        assert tracked.has_open_viewer_prompt(sid) is False
    finally:
        unregister_provider("hermes-agy")
        _drop_entry_module(module_name)
