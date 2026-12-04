"""Process owner: spawn, resume, permissions, and reap. The agy child is fake."""

from __future__ import annotations

import json
import logging
import os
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
        results = []
        for line in peer.snapshot():
            message = json.loads(line)
            if message.get("id") == 42:
                results.append(message)
        assert len(results) == 1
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


def test_persist_disabled_skips_binding_read_and_write(monkeypatch, tmp_path: Path) -> None:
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
    world.write({"initialize": {"agentInfo": {"version": "1.5.21"}}, "session_id": "acp-new"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    names = _methods(world.report())
    assert "session/resume" not in names
    assert "session/load" not in names
    assert "session/new" in names
    assert world.agent.session_db.calls == []
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] == binding


class _Live:
    def poll(self):
        return None


def _turn_proc() -> session_proc.Proc:
    return session_proc.Proc(popen=_Live(), client=None, cwd="/tmp", dirs_fingerprint="fp")


def test_activity_bounds_keep_short_timeouts_exact() -> None:
    idle, hard = session_proc._activity_bounds(0.3)
    assert idle == 0.3
    assert hard == max(0.3 * 4.0, 0.3)
    assert session_proc._activity_bounds(300.0) == (300.0, 1800.0)
    assert session_proc._activity_bounds(2000.0) == (2000.0, 2000.0)
    assert session_proc.PROMPT_TIMEOUT == 300.0
    assert session_proc.PROMPT_MAX_TIMEOUT == 1800.0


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
        "error": "no_live_session",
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
    assert session_proc._CLIENT_VERSION == "0.2.7"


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
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=1800.0: 2700.0)
    assert session_proc._activity_bounds(300.0) == (300.0, 2700.0)
    assert session_proc._activity_bounds(3600.0) == (3600.0, 3600.0)
    # Direct short test timeouts still keep exact idle * 4.0 ceiling when allow_short_shortcut=True.
    assert session_proc._activity_bounds(0.3) == (0.3, 1.2)
    # Explicit max_timeout or production config (allow_short_shortcut=False) honors prompt_max_timeout even <10s.
    assert session_proc._activity_bounds(5.0, max_timeout=600.0) == (5.0, 600.0)
    assert session_proc._activity_bounds(5.0, max_timeout=1.0) == (5.0, 5.0)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, 2700.0)
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=1800.0: 1.0)
    assert session_proc._activity_bounds(5.0, allow_short_shortcut=False) == (5.0, 5.0)
    # Monkeypatching PROMPT_MAX_TIMEOUT takes precedence over plugin config and applies even <10s.
    monkeypatch.setattr(session_proc, "PROMPT_MAX_TIMEOUT", 900.0)
    assert session_proc._activity_bounds(300.0) == (300.0, 900.0)
    assert session_proc._activity_bounds(5.0) == (5.0, 900.0)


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
