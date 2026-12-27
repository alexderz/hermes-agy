"""Tests for v0.2.16 systemd scope OOM isolation and idle child reaping."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import scope_isolation
import session_config
import session_proc
from errors import AgyNotFoundError
from fakes_proc import PERMISSION_OPTIONS, boot


@pytest.fixture(autouse=True)
def _reset_isolation_and_procs():
    scope_isolation.reset_state_for_tests()
    session_proc.clear_viewer_prompts()
    yield
    session_proc.close_all()
    scope_isolation.reset_state_for_tests()
    session_proc.clear_viewer_prompts()


def _completed(rc: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(args=["cmd"], returncode=rc, stdout=stdout, stderr=stderr)


# --- session_config resolvers ----------------------------------------------


def test_resolve_scope_isolation_defaults_config_and_env(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_AGY_SCOPE_ISOLATION", raising=False)
    assert session_config.resolve_scope_isolation(config={}) is True
    assert session_config.resolve_scope_isolation(
        config={"plugins": {"entries": {"hermes-agy": {"config": {"scope_isolation": False}}}}}
    ) is False
    assert session_config.resolve_scope_isolation(
        config={"plugins": {"hermes-agy": {"scope_isolation": "off"}}}
    ) is False

    monkeypatch.setenv("HERMES_AGY_SCOPE_ISOLATION", "0")
    assert session_config.resolve_scope_isolation(
        config={"plugins": {"hermes-agy": {"scope_isolation": True}}}
    ) is False
    monkeypatch.setenv("HERMES_AGY_SCOPE_ISOLATION", "true")
    assert session_config.resolve_scope_isolation(
        config={"plugins": {"hermes-agy": {"scope_isolation": False}}}
    ) is True


def test_resolve_child_memory_max_mb_parsing(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_AGY_CHILD_MEMORY_MAX_MB", raising=False)
    assert session_config.resolve_child_memory_max_mb(config={}) is None
    assert session_config.resolve_child_memory_max_mb(
        config={"plugins": {"entries": {"hermes-agy": {"config": {"child_memory_max_mb": 4096}}}}}
    ) == 4096
    for disabled in (0, False, "0", "false", "no", "off", " OFF "):
        assert session_config.resolve_child_memory_max_mb(
            config={"plugins": {"hermes-agy": {"child_memory_max_mb": disabled}}}
        ) == 0
    for invalid in (True, -10, 32, "16", "not-a-number", 12.5):
        assert session_config.resolve_child_memory_max_mb(
            config={"plugins": {"hermes-agy": {"child_memory_max_mb": invalid}}}
        ) is None

    monkeypatch.setenv("HERMES_AGY_CHILD_MEMORY_MAX_MB", "3072")
    assert session_config.resolve_child_memory_max_mb(
        config={"plugins": {"hermes-agy": {"child_memory_max_mb": 4096}}}
    ) == 3072
    monkeypatch.setenv("HERMES_AGY_CHILD_MEMORY_MAX_MB", "off")
    assert session_config.resolve_child_memory_max_mb(
        config={"plugins": {"hermes-agy": {"child_memory_max_mb": 4096}}}
    ) == 0


def test_resolve_idle_reap_seconds_parsing(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_AGY_IDLE_REAP_SECONDS", raising=False)
    assert session_config.resolve_idle_reap_seconds(config={}) == 900.0
    assert session_config.resolve_idle_reap_seconds(
        config={"plugins": {"entries": {"hermes-agy": {"config": {"idle_reap_seconds": 300}}}}}
    ) == 300.0
    for disabled in (0, 0.0, False, "0", "0.0", "false", "no", "off"):
        assert session_config.resolve_idle_reap_seconds(
            config={"plugins": {"hermes-agy": {"idle_reap_seconds": disabled}}}
        ) == 0.0
    for invalid in (True, -5, "nan", "inf", "garbage"):
        assert session_config.resolve_idle_reap_seconds(
            config={"plugins": {"hermes-agy": {"idle_reap_seconds": invalid}}}
        ) == 900.0

    monkeypatch.setenv("HERMES_AGY_IDLE_REAP_SECONDS", "120")
    assert session_config.resolve_idle_reap_seconds(
        config={"plugins": {"hermes-agy": {"idle_reap_seconds": 300}}}
    ) == 120.0
    monkeypatch.setenv("HERMES_AGY_IDLE_REAP_SECONDS", "false")
    assert session_config.resolve_idle_reap_seconds(
        config={"plugins": {"hermes-agy": {"idle_reap_seconds": 300}}}
    ) == 0.0


# --- scope_isolation: bus derivation, memory math, probe, argv -------------


def test_systemd_user_bus_env_derives_only_for_owned_secure_socket(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    with tempfile.TemporaryDirectory(prefix="agy-bus-") as short_root:
        root = Path(short_root)
        runtime_dir = root / "run"
        runtime_dir.mkdir(mode=0o700)
        bus = runtime_dir / "bus"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(bus))
            monkeypatch.setattr(scope_isolation, "_default_user_runtime_dir", lambda: runtime_dir)

            derived = scope_isolation.systemd_user_bus_env({"PATH": "/usr/bin"})
            assert derived["XDG_RUNTIME_DIR"] == str(runtime_dir)
            assert derived["DBUS_SESSION_BUS_ADDRESS"] == f"unix:path={bus}"

            # Symlink runtime dir must be rejected
            sym_dir = root / "sym"
            sym_dir.symlink_to(runtime_dir)
            monkeypatch.setattr(scope_isolation, "_default_user_runtime_dir", lambda: sym_dir)
            rejected_sym = scope_isolation.systemd_user_bus_env({"PATH": "/usr/bin"})
            assert "DBUS_SESSION_BUS_ADDRESS" not in rejected_sym

            # Group-writable runtime dir must be rejected
            os.chmod(runtime_dir, 0o770)
            monkeypatch.setattr(scope_isolation, "_default_user_runtime_dir", lambda: runtime_dir)
            rejected_mode = scope_isolation.systemd_user_bus_env({"PATH": "/usr/bin"})
            assert "DBUS_SESSION_BUS_ADDRESS" not in rejected_mode
        finally:
            srv.close()

        # Non-socket bus file must be rejected
        plain_dir = root / "plain"
        plain_dir.mkdir(mode=0o700)
        (plain_dir / "bus").write_text("not a socket", encoding="utf-8")
        monkeypatch.setattr(scope_isolation, "_default_user_runtime_dir", lambda: plain_dir)
        rejected_plain = scope_isolation.systemd_user_bus_env({"PATH": "/usr/bin"})
        assert "DBUS_SESSION_BUS_ADDRESS" not in rejected_plain


def test_default_child_memory_max_and_enclosing_clamp(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    monkeypatch.setattr(scope_isolation, "enclosing_cgroup_memory_max_bytes", lambda: None)

    def _set_ram_gb(gb: int) -> None:
        page_size = 4096
        pages = (gb * 1024 * 1024 * 1024) // page_size
        monkeypatch.setattr(
            scope_isolation.os,
            "sysconf",
            lambda name: pages if name == "SC_PHYS_PAGES" else page_size,
        )

    _set_ram_gb(4)
    assert scope_isolation.default_child_memory_max_mb() == 2048
    assert scope_isolation.resolve_child_memory_max_bytes(None) == 2048 * 1024 * 1024

    _set_ram_gb(16)
    assert scope_isolation.default_child_memory_max_mb() == 4096

    _set_ram_gb(30)
    assert scope_isolation.default_child_memory_max_mb() == 6144
    assert scope_isolation.resolve_child_memory_max_bytes(None) == 6144 * 1024 * 1024

    _set_ram_gb(64)
    assert scope_isolation.default_child_memory_max_mb() == 6144

    # Disabled (0) omits MemoryMax entirely
    assert scope_isolation.resolve_child_memory_max_bytes(0) is None

    # Explicit override respected
    assert scope_isolation.resolve_child_memory_max_bytes(3072) == 3072 * 1024 * 1024

    # Tighter enclosing cgroup memory.max clamps both default and explicit override
    tight = 1536 * 1024 * 1024
    monkeypatch.setattr(scope_isolation, "enclosing_cgroup_memory_max_bytes", lambda: tight)
    assert scope_isolation.resolve_child_memory_max_bytes(None) == tight
    assert scope_isolation.resolve_child_memory_max_bytes(4096) == tight
    assert scope_isolation.resolve_child_memory_max_bytes(1024) == 1024 * 1024 * 1024
    assert scope_isolation.resolve_child_memory_max_bytes(0) is None


def test_probe_and_argv_with_expand_env_choom_and_memory_max(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    monkeypatch.setattr(scope_isolation, "enclosing_cgroup_memory_max_bytes", lambda: None)
    monkeypatch.setattr(
        scope_isolation.shutil,
        "which",
        lambda cmd: f"/usr/bin/{cmd}" if cmd in {"systemd-run", "choom"} else None,
    )
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        return _completed(0, stdout=b"1000\n")

    monkeypatch.setattr(scope_isolation.subprocess, "run", fake_run)

    built = scope_isolation.build_scope_argv(
        ["/usr/bin/agy", "acp", "--sandbox"],
        memory_max_mb=4096,
        owner_pid=4242,
        token="abcd1234",
    )
    assert built is not None
    argv, unit = built
    assert unit == "hermes-agy-4242-abcd1234.scope"
    assert argv == [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--expand-environment=no",
        "--unit",
        "hermes-agy-4242-abcd1234.scope",
        "--collect",
        "--property",
        "MemoryAccounting=yes",
        "--property",
        f"MemoryMax={4096 * 1024 * 1024}",
        "--",
        "/usr/bin/choom",
        "-n",
        "1000",
        "--",
        "/usr/bin/agy",
        "acp",
        "--sandbox",
    ]
    assert len(calls) == 1

    # Second call uses 60s TTL cache without re-probing; memory_max_mb=0 omits MemoryMax
    built_no_cap = scope_isolation.build_scope_argv(
        ["/usr/bin/agy", "acp"],
        memory_max_mb=0,
        owner_pid=4242,
        token="efgh5678",
    )
    assert built_no_cap is not None
    argv_no_cap, unit_no_cap = built_no_cap
    assert unit_no_cap == "hermes-agy-4242-efgh5678.scope"
    assert all(not part.startswith("MemoryMax=") for part in argv_no_cap)
    assert "/usr/bin/choom" in argv_no_cap
    assert len(calls) == 1


def test_probe_drops_expand_environment_on_older_systemd_and_degrades_without_choom(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    monkeypatch.setattr(scope_isolation, "enclosing_cgroup_memory_max_bytes", lambda: None)
    monkeypatch.setattr(
        scope_isolation.shutil,
        "which",
        lambda cmd: "/usr/bin/systemd-run" if cmd == "systemd-run" else None,
    )
    attempts: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        attempts.append(list(cmd))
        if "--expand-environment=no" in cmd:
            return _completed(1, stderr=b"systemd-run: unrecognized option '--expand-environment=no'\n")
        return _completed(0, stdout=b"200\n")

    monkeypatch.setattr(scope_isolation.subprocess, "run", fake_run)
    built = scope_isolation.build_scope_argv(
        ["/usr/bin/agy", "acp"],
        memory_max_mb=2048,
        owner_pid=99,
        token="tok1",
    )
    assert built is not None
    argv, _unit = built
    assert len(attempts) == 2
    assert "--expand-environment=no" not in argv
    assert "choom" not in " ".join(argv)
    assert f"MemoryMax={2048 * 1024 * 1024}" in argv


def test_probe_degrades_gracefully_on_non_linux_or_missing_bus(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", False)
    argv, env, unit = scope_isolation.wrap_spawn_if_enabled(
        ["/usr/bin/agy", "acp"], {"PATH": "/usr/bin"}, enabled=True
    )
    assert argv == ["/usr/bin/agy", "acp"]
    assert env == {"PATH": "/usr/bin"}
    assert unit is None

    scope_isolation.reset_state_for_tests()
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    monkeypatch.setattr(scope_isolation.shutil, "which", lambda _cmd: "/usr/bin/systemd-run")
    monkeypatch.setattr(
        scope_isolation.subprocess,
        "run",
        lambda *_a, **_k: _completed(1, stderr=b"Failed to connect to user scope bus"),
    )
    argv2, _env2, unit2 = scope_isolation.wrap_spawn_if_enabled(
        ["/usr/bin/agy", "acp"], {"PATH": "/usr/bin"}, enabled=True
    )
    assert argv2 == ["/usr/bin/agy", "acp"]
    assert unit2 is None


def test_sweep_dead_agy_scopes_stops_only_dead_owner_pids(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    my_pid = os.getpid()
    live_other_pid = my_pid + 100000
    dead_pid = my_pid + 200000

    listed_units = [
        f"hermes-agy-{my_pid}-mine0001.scope",
        f"hermes-agy-{live_other_pid}-live0002.scope",
        f"hermes-agy-{dead_pid}-dead0003.scope",
        f"hermes-agy-{dead_pid}-dead0004.scope",
        "hermes-agy-probe-999999-prob0005.scope",
        "hermes-fg-999999-fg000006.scope",
        "hermes-worker-proc_dead0007.scope",
        "unrelated.scope",
    ]
    monkeypatch.setattr(scope_isolation, "list_agy_scope_units", lambda: list(listed_units))
    monkeypatch.setattr(
        scope_isolation,
        "_pid_exists",
        lambda pid: pid in {my_pid, live_other_pid},
    )
    stopped: list[tuple[str, bool]] = []

    def fake_stop(unit: str, *, no_block: bool = True) -> bool:
        stopped.append((unit, no_block))
        return True

    monkeypatch.setattr(scope_isolation, "stop_scope_unit", fake_stop)
    count = scope_isolation.sweep_dead_agy_scopes()
    assert count == 2
    assert stopped == [
        (f"hermes-agy-{dead_pid}-dead0003.scope", True),
        (f"hermes-agy-{dead_pid}-dead0004.scope", True),
    ]


# --- session_proc integration: _spawn, _reap_proc scope stop ---------------


def test_spawn_wraps_in_scope_sweeps_once_and_reap_stops_scope(monkeypatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("HERMES_AGY_SCOPE_ISOLATION", "1")
    monkeypatch.setenv("HERMES_AGY_CHILD_MEMORY_MAX_MB", "3072")

    sweeps: list[int] = []
    monkeypatch.setattr(session_proc, "sweep_dead_agy_scopes_once", lambda: sweeps.append(1))
    monkeypatch.setattr(
        session_proc,
        "wrap_spawn_if_enabled",
        lambda argv, env, *, enabled=True, memory_max_mb=None: (
            ["systemd-run", "--user", "--scope", "--unit", "hermes-agy-12-abcd.scope", "--", *argv],
            {**env, "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus"},
            "hermes-agy-12-abcd.scope",
        ),
    )
    captured: list[tuple[list[str], dict[str, str]]] = []

    class DummyPopen:
        pid = 99999

        def poll(self):
            return 0

    def fake_popen(argv, **kwargs):
        captured.append((list(argv), dict(kwargs["env"])))
        return DummyPopen()

    monkeypatch.setattr(session_proc.subprocess, "Popen", fake_popen)
    popen = session_proc._spawn(str(fake_bin), [])
    assert sweeps == [1]
    assert captured[0][0][:5] == ["systemd-run", "--user", "--scope", "--unit", "hermes-agy-12-abcd.scope"]
    assert getattr(popen, "_hermes_agy_scope_unit") == "hermes-agy-12-abcd.scope"

    # Reap stops the scope even when popen already exited (double-forked descendants!)
    stopped_units: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        session_proc,
        "stop_scope_unit",
        lambda unit, *, no_block=True: stopped_units.append((unit, no_block)) or True,
    )
    proc = session_proc.Proc(
        popen=popen,
        client=None,
        cwd=str(tmp_path),
        dirs_fingerprint="fp",
        scope_unit=getattr(popen, "_hermes_agy_scope_unit"),
    )
    session_proc._reap_proc(None, proc)
    assert stopped_units == [("hermes-agy-12-abcd.scope", True)]
    assert proc.scope_unit is None


def test_spawn_missing_explicit_agy_bin_still_raises_agy_not_found_with_scope_enabled(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HERMES_AGY_SCOPE_ISOLATION", "1")
    with pytest.raises(AgyNotFoundError):
        session_proc._spawn(str(tmp_path / "does-not-exist"), [])


# --- idle child reaper -----------------------------------------------------


def test_idle_reaper_reaps_idle_child_preserves_binding_and_next_turn_resumes(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, name="idle-resume", session_id="sess-idle-resume")
    world.write({
        "session_id": "acp-thread-42",
        "prompts": [
            {"updates_before": ["turn one"], "stopReason": "end_turn"},
            {"updates_before": ["turn two"], "stopReason": "end_turn"},
        ],
    })
    first = session_proc.ensure(world.agent)
    assert first.is_new_session is True
    assert first.proc.acp_session_id == "acp-thread-42"
    out1 = session_proc.prompt(world.agent, first.proc, "hello 1", timeout=8)
    assert out1["final_response"] == "turn one"
    assert session_proc.persist_binding(world.agent, first.proc) is True
    assert session_proc.has_live(world.agent) is True
    assert world.mcp.registers == [world.agent]
    assert world.mcp.unregisters == []

    # Not yet past threshold -> untouched
    first.proc.last_activity_monotonic = time.monotonic() - 10.0
    assert session_proc.reap_idle_procs(idle_seconds=60.0) == 0
    assert session_proc.has_live(world.agent) is True

    # Past threshold -> reaped cleanly, exact agent_ref unregistered, binding preserved
    first.proc.last_activity_monotonic = time.monotonic() - 120.0
    assert session_proc.reap_idle_procs(idle_seconds=60.0) == 1
    assert session_proc.has_live(world.agent) is False
    assert first.proc.reaped is True
    assert first.proc.popen.poll() is not None
    assert world.mcp.unregisters == [world.agent]
    assert world.mcp.releases == 1

    # Persisted binding MUST still be intact!
    stored = world.agent.session_db.get_model_config_value("sess-idle-resume", "hermes_agy_acp")
    assert isinstance(stored, dict)
    assert stored["session_id"] == "acp-thread-42"

    # Next turn spawns a fresh child and seamlessly resumes acp-thread-42 via session/resume
    world.write({
        "session_id": "acp-thread-42",
        "prompts": [{"updates_before": ["turn two"], "stopReason": "end_turn"}],
    })
    second = session_proc.ensure(world.agent)
    assert second.proc is not first.proc
    assert second.is_new_session is False
    assert second.proc.acp_session_id == "acp-thread-42"
    methods = [m["method"] for m in world.report()["methods"]]
    assert "session/resume" in methods
    assert "session/new" not in methods
    out2 = session_proc.prompt(world.agent, second.proc, "hello 2", timeout=8)
    assert out2["final_response"] == "turn two"


def test_idle_reaper_never_reaps_mid_turn_child(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, name="idle-midturn", session_id="sess-idle-midturn")
    world.write({
        "session_id": "acp-midturn",
        "prompts": [{
            "updates_before": ["before "],
            "updates_after": ["after"],
            "permission": {
                "id": 9401,
                "toolCall": {"name": "read_file", "kind": "read", "rawInput": {"path": "x.txt"}},
                "options": PERMISSION_OPTIONS,
            },
            "stopReason": "end_turn",
        }],
    })
    proc = session_proc.ensure(world.agent).proc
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
            box["result"] = session_proc.prompt(world.agent, proc, "mid-turn", timeout=8)
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_prompt)
    thread.start()
    assert entered.wait(8)

    # Even with an artificially ancient activity timestamp, a mid-turn child MUST NOT be reaped
    proc.last_activity_monotonic = time.monotonic() - 10000.0
    assert session_proc.reap_idle_procs(idle_seconds=1.0) == 0
    assert session_proc.has_live(world.agent) is True
    assert proc.reaped is False

    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["final_response"] == "before after"

    # Prompt exit refreshed last_activity_monotonic so immediate sweep does not reap
    assert session_proc.reap_idle_procs(idle_seconds=60.0) == 0
    assert session_proc.has_live(world.agent) is True


def test_idle_reaper_disabled_when_zero_and_skips_held_key_or_viewer_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, name="idle-guards", session_id="sess-idle-guards")
    world.write({"session_id": "acp-guards"})
    monkeypatch.setenv("HERMES_AGY_IDLE_REAP_SECONDS", "0")
    proc = session_proc.ensure(world.agent).proc
    proc.last_activity_monotonic = time.monotonic() - 10000.0

    # Disabled via env=0 -> never reaps
    assert session_proc.reap_idle_procs() == 0
    assert session_proc.reap_idle_procs(idle_seconds=0.0) == 0
    assert session_proc.has_live(world.agent) is True

    # Open viewer prompt -> never reaps
    session_proc.note_viewer_prompt_opened("sess-idle-guards", "vp-1", "secret")
    assert session_proc.reap_idle_procs(idle_seconds=1.0) == 0
    assert session_proc.has_live(world.agent) is True
    session_proc.note_viewer_prompt_settled("sess-idle-guards", "vp-1")

    # Key lock held (simulating in-flight ensure()) -> never reaps
    key = session_proc._map_key(world.agent)
    with session_proc._hold_key(key):
        assert session_proc.reap_idle_procs(idle_seconds=1.0) == 0
        assert session_proc.has_live(world.agent) is True

    # Once unlocked and settled -> reaps cleanly
    assert session_proc.reap_idle_procs(idle_seconds=1.0) == 1
    assert session_proc.has_live(world.agent) is False


def test_background_idle_reaper_thread_reaps_automatically_and_exits(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HERMES_AGY_IDLE_REAP_SECONDS", "0.15")
    world = boot(monkeypatch, tmp_path, name="idle-bg", session_id="sess-idle-bg")
    world.write({"session_id": "acp-bg"})
    proc = session_proc.ensure(world.agent).proc
    assert session_proc.has_live(world.agent) is True

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and session_proc.has_live(world.agent):
        time.sleep(0.03)
    assert session_proc.has_live(world.agent) is False
    assert proc.reaped is True
    assert world.mcp.unregisters == [world.agent]

    # Once _PROCS is empty, background thread exits cleanly
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        with session_proc._GUARD:
            if session_proc._IDLE_REAPER_THREAD is None:
                break
        time.sleep(0.03)
    with session_proc._GUARD:
        assert session_proc._IDLE_REAPER_THREAD is None


def test_invalidate_probe_if_bus_lost_clears_cached_true_when_bus_vanishes(monkeypatch) -> None:
    monkeypatch.setattr(scope_isolation, "_IS_LINUX", True)
    with tempfile.TemporaryDirectory(prefix="agy-lost-") as short_root:
        root = Path(short_root)
        runtime_dir = root / "run"
        runtime_dir.mkdir(mode=0o700)
        bus = runtime_dir / "bus"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(bus))
            monkeypatch.setattr(scope_isolation, "_default_user_runtime_dir", lambda: runtime_dir)
            scope_isolation._SCOPE_AVAILABLE = True
            scope_isolation._SCOPE_PROBED_AT = time.monotonic()

            env_with_bus = scope_isolation.systemd_user_bus_env({"PATH": "/usr/bin"})
            assert scope_isolation.invalidate_probe_if_bus_lost(env_with_bus) is False
            assert scope_isolation._SCOPE_AVAILABLE is True
        finally:
            srv.close()
        bus.unlink()
        assert scope_isolation.invalidate_probe_if_bus_lost(env_with_bus) is True
        assert scope_isolation._SCOPE_AVAILABLE is False
