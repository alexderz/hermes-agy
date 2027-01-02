"""Binding-lane tests: durable per-session Antigravity login binding.

Real fake-CLI subprocesses (``fakes_proc.boot``) plus the real selector module
(``login_accounts``) and a synthetic meter projection under the test HERMES_HOME.
No real login, credential or provider is touched.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import runtime
import session_proc
from fakes_proc import Agent, MemoryStore, boot
from login_accounts import LoginUnavailable
from project_dirs import dirs_fingerprint
from session_config import HERMES_TOOL_GUIDANCE, prompt_fingerprint
from session_proc import close_session, ensure, persist_binding

_BINDING_KEY = "hermes_agy_acp"


@pytest.fixture(autouse=True)
def _reap() -> Any:
    yield
    session_proc.close_all()


def _now_iso(offset_seconds: int = -30) -> str:
    return (datetime.now(UTC) + timedelta(seconds=offset_seconds)).isoformat()


def _root(gemini_dir: str | Path) -> str:
    return hashlib.sha256(os.path.realpath(str(gemini_dir)).encode("utf-8")).hexdigest()


def _pool(
    *,
    health: str = "ok",
    eligible: bool = True,
    weekly_left: float | None = 80.0,
    short_left: float | None = 70.0,
    weekly_reset_at: str | None = None,
    short_reset_at: str | None = None,
    pace: float | None = 10.0,
) -> dict[str, Any]:
    return {
        "health": health,
        "eligible": eligible,
        "weekly_left": weekly_left,
        "short_left": short_left,
        "weekly_reset_at": weekly_reset_at,
        "short_reset_at": short_reset_at,
        "pace": pace,
    }


def _acct_state(
    root_id: str,
    *,
    priority: int = 0,
    label: str = "acct",
    status: str = "ok",
    observed_at: str | None = None,
    models: list[str] | None = None,
    pools: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "label": label,
        "priority": priority,
        "root_id": root_id,
        "status": status,
        "observed_at": _now_iso() if observed_at is None else observed_at,
        "models": list(models if models is not None else ["gemini-4-neon", "claude-opus-5-5"]),
        "pools": pools
        if pools is not None
        else {"agy-gemini": _pool(), "agy-3p": _pool()},
    }
    return entry


def _home_dir(world: Any) -> Path:
    return Path(world.profile_dir)


def _configure_accounts(world: Any, accounts: dict[str, Any]) -> None:
    """Write plugin accounts config into this world's HERMES_HOME config.yaml."""
    payload = {"plugins": {"entries": {"hermes-agy": {"accounts": accounts}}}}
    (_home_dir(world) / "config.yaml").write_text(json.dumps(payload), encoding="utf-8")


def _clear_accounts_config(world: Any) -> None:
    path = _home_dir(world) / "config.yaml"
    if path.exists():
        path.unlink()


def _write_meter(world: Any, accounts: dict[str, dict[str, Any]], *, stale_after_s: int = 7200) -> None:
    path = _home_dir(world) / "plugin-data" / "model-routing" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "agy_accounts": {
            "schema": 1,
            "stale_after_s": stale_after_s,
            "accounts": accounts,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _account_dirs(world: Any, *names: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        directory = world.root / f"gemini-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        out[name] = str(directory)
    return out


def _stored(world: Any, session_id: str | None = None) -> Any:
    sid = world.agent.session_id if session_id is None else session_id
    return world.agent.session_db.values.get((sid, _BINDING_KEY))


def _argv(world: Any) -> list[str]:
    return list(world.report().get("argv") or [])


def _gemini_dir(argv: list[str]) -> str | None:
    for index, part in enumerate(argv):
        if part == "--gemini-dir":
            return argv[index + 1] if index + 1 < len(argv) else ""
    return None


def _spawn_argvs(world: Any) -> list[list[str]]:
    if not world.spawn_log.exists():
        return []
    out: list[list[str]] = []
    for line in world.spawn_log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line)["argv"])
    return out


def _legacy_binding(world: Any, acp_id: str) -> dict[str, Any]:
    cwd = os.path.realpath(str(world.work))
    return {
        "session_id": acp_id,
        "cwd": cwd,
        "dirs_fingerprint": dirs_fingerprint([]),
        "prompt_fingerprint": prompt_fingerprint(HERMES_TOOL_GUIDANCE),
        "mcp_fingerprint": "",
        "agy_version": "1.5.21",
    }


def _pinned_binding(world: Any, acp_id: str, login: str, gemini_dir: str, model: str) -> dict[str, Any]:
    binding = _legacy_binding(world, acp_id)
    binding.update(
        {
            "login_id": login,
            "login_root_id": _root(gemini_dir),
            "login_model": model,
        }
    )
    return binding


def _two_accounts(world: Any) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    dirs = _account_dirs(world, "ultra", "backup")
    config = {
        "ultra": {"label": "Ultra", "priority": 0, "gemini_dir": dirs["ultra"]},
        "backup": {"label": "Backup", "priority": 1, "gemini_dir": dirs["backup"]},
    }
    meter = {
        "ultra": _acct_state(_root(dirs["ultra"]), priority=0, label="Ultra"),
        "backup": _acct_state(_root(dirs["backup"]), priority=1, label="Backup"),
    }
    return dirs, config, meter


# ---------------------------------------------------------------------------
# Single-login ABI preserved
# ---------------------------------------------------------------------------


def test_unconfigured_spawn_and_binding_keep_legacy_shape(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-single", model="gemini-4-neon")
    world.write({"session_id": "acp-single"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    assert _gemini_dir(_argv(world)) is None
    assert "--gemini-dir" not in _argv(world)
    assert persist_binding(world.agent, created.proc) is True
    binding = _stored(world)
    assert binding == {
        "session_id": "acp-single",
        "cwd": os.path.realpath(str(world.work)),
        "dirs_fingerprint": dirs_fingerprint([]),
        "prompt_fingerprint": prompt_fingerprint(HERMES_TOOL_GUIDANCE),
        "mcp_fingerprint": "",
        "agy_version": "1.0.0",
    }
    assert "login_id" not in binding and "login_root_id" not in binding and "login_model" not in binding
    again = ensure(world.agent)
    assert again.proc is created.proc
    assert world.spawns() == 1


# ---------------------------------------------------------------------------
# Selection, pinning and reuse
# ---------------------------------------------------------------------------


def test_new_session_selects_priority_login_pins_base_model_and_flags_spawn(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(
        monkeypatch, tmp_path, session_id="sess-new", model="gemini-4-neon-high"
    )
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-new"})
    created = ensure(world.agent)
    assert created.is_new_session is True
    assert created.proc.login_id == "ultra"
    assert created.proc.login_root_id == _root(dirs["ultra"])
    assert created.proc.login_label == "Ultra"
    assert getattr(created.proc.login, "id", None) == "ultra"
    assert getattr(created.proc.login, "label", None) == "Ultra"
    assert created.proc.login_model == "gemini-4-neon"
    assert _gemini_dir(_argv(world)) == dirs["ultra"]
    # Pin-only binding is persisted at assignment time, before any turn commit.
    pinned_early = _stored(world)
    assert pinned_early == {
        "login_id": "ultra",
        "login_root_id": _root(dirs["ultra"]),
        "login_model": "gemini-4-neon",
    }
    assert persist_binding(world.agent, created.proc) is True
    stored = _stored(world)
    assert stored["session_id"] == "acp-new"
    assert stored["login_id"] == "ultra"
    assert stored["login_root_id"] == _root(dirs["ultra"])
    assert stored["login_model"] == "gemini-4-neon"


def test_live_child_keeps_login_when_meter_ratios_change(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-ratio", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-ratio"})
    first = ensure(world.agent)
    assert first.proc.login_id == "ultra"
    assert persist_binding(world.agent, first.proc) is True
    # Ratios flip: backup now looks far healthier than ultra.
    meter["ultra"]["pools"]["agy-gemini"] = _pool(
        health="hot", weekly_left=12.0, short_left=8.0, pace=-30.0
    )
    meter["backup"]["pools"]["agy-gemini"] = _pool(weekly_left=99.0, short_left=99.0, pace=40.0)
    _write_meter(world, meter)
    second = ensure(world.agent)
    assert second.proc is first.proc
    assert second.proc.login_id == "ultra"
    assert world.spawns() == 1
    assert _stored(world)["login_id"] == "ultra"


def test_resume_after_restart_stays_on_pinned_login_even_when_other_is_better(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-resume", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    # First binding is the lower-priority backup account.
    world.agent.session_db.values[("sess-resume", _BINDING_KEY)] = _pinned_binding(
        world, "acp-backup", "backup", dirs["backup"], "gemini-4-neon"
    )
    meter["backup"]["pools"]["agy-gemini"] = _pool(weekly_left=15.0, short_left=20.0, pace=-20.0)
    meter["ultra"]["pools"]["agy-gemini"] = _pool(weekly_left=95.0, short_left=95.0, pace=50.0)
    _write_meter(world, meter)
    world.write({"session_id": "acp-backup"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert resumed.proc.login_id == "backup"
    assert _gemini_dir(_argv(world)) == dirs["backup"]
    assert "session/resume" in [
        item.get("method") for item in world.report().get("methods") or []
    ]
    assert _stored(world)["login_id"] == "backup"
    assert _stored(world)["session_id"] == "acp-backup"


def test_rebuilt_agent_resumes_pinned_login_after_cold_restart(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-cold", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-cold"})
    first = ensure(world.agent)
    assert first.proc.login_id == "ultra"
    assert persist_binding(world.agent, first.proc) is True
    close_session(world.agent)
    # Backup now ranks first if anything re-ranked; the pin must hold.
    meter["ultra"]["pools"]["agy-gemini"] = _pool(weekly_left=5.0, short_left=5.0, pace=-40.0)
    _write_meter(world, meter)
    rebuilt = Agent(session_id="sess-cold", platform=world.agent.platform, model="gemini-4-neon")
    rebuilt.session_db = world.agent.session_db
    world.agent = rebuilt
    world.write({"session_id": "acp-cold"})
    resumed = ensure(rebuilt)
    assert resumed.is_new_session is False
    assert resumed.proc.login_id == "ultra"
    assert _gemini_dir(_argv(world)) == dirs["ultra"]
    assert world.spawns() == 2
    resumed_methods = [item.get("method") for item in world.report().get("methods") or []]
    assert "session/resume" in resumed_methods


def test_effort_only_change_keeps_login_and_reuses_child(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-effort", model="gemini-4-neon-high")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-effort"})
    first = ensure(world.agent)
    assert first.proc.login_id == "ultra"
    persist_binding(world.agent, first.proc)
    world.agent.model = "gemini-4-neon-medium"
    second = ensure(world.agent)
    assert second.proc is first.proc
    assert second.proc.login_id == "ultra"
    assert world.spawns() == 1
    persist_binding(world.agent, second.proc)
    assert _stored(world)["login_model"] == "gemini-4-neon"


def test_model_change_same_login_reuses_child_and_updates_pin(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-model-same", model="gemini-4-neon")
    dirs = _account_dirs(world, "ultra")
    _configure_accounts(
        world, {"ultra": {"label": "Ultra", "priority": 0, "gemini_dir": dirs["ultra"]}}
    )
    _write_meter(
        world,
        {"ultra": _acct_state(_root(dirs["ultra"]), label="Ultra")},
    )
    world.write({"session_id": "acp-same"})
    first = ensure(world.agent)
    assert first.proc.login_id == "ultra"
    persist_binding(world.agent, first.proc)
    world.agent.model = "claude-opus-5-5-high"
    second = ensure(world.agent)
    assert second.proc is first.proc
    assert second.proc.login_id == "ultra"
    assert world.spawns() == 1
    assert persist_binding(world.agent, second.proc) is True
    stored = _stored(world)
    assert stored["session_id"] == "acp-same"
    assert stored["login_model"] == "claude-opus-5-5"
    assert stored["login_id"] == "ultra"


def test_model_change_to_other_login_switches_identity_and_drops_old_acp_id(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-switch", model="gemini-4-neon")
    dirs = _account_dirs(world, "gem", "claude")
    _configure_accounts(
        world,
        {
            "gem": {"label": "Gem", "priority": 0, "gemini_dir": dirs["gem"]},
            "claude": {"label": "Claude", "priority": 0, "gemini_dir": dirs["claude"]},
        },
    )
    _write_meter(
        world,
        {
            "gem": _acct_state(
                _root(dirs["gem"]),
                label="Gem",
                models=["gemini-4-neon"],
                pools={"agy-gemini": _pool(), "agy-3p": _pool()},
            ),
            "claude": _acct_state(
                _root(dirs["claude"]),
                label="Claude",
                models=["claude-opus-5-5"],
                pools={"agy-gemini": _pool(), "agy-3p": _pool()},
            ),
        },
    )
    world.write({"session_id": "acp-gem-1"})
    first = ensure(world.agent)
    assert first.proc.login_id == "gem"
    assert persist_binding(world.agent, first.proc) is True
    assert _stored(world)["session_id"] == "acp-gem-1"
    # Switch to a model only the other login supports.
    world.agent.model = "claude-opus-5-5"
    world.write({"session_id": "acp-claude-1"})
    second = ensure(world.agent)
    assert second.is_new_session is True
    assert second.proc is not first.proc
    assert second.proc.login_id == "claude"
    assert first.proc.popen.poll() is not None
    assert world.spawns() == 2
    assert _gemini_dir(_spawn_argvs(world)[-1]) == dirs["claude"]
    # No old ACP id survives the identity switch; the crossed boundary is recorded.
    early = _stored(world)
    assert early == {
        "login_id": "claude",
        "login_root_id": _root(dirs["claude"]),
        "login_model": "claude-opus-5-5",
        "login_history_crossed": True,
    }
    assert "acp-gem-1" not in json.dumps(early)
    methods = [item.get("method") for item in world.report().get("methods") or []]
    assert "session/new" in methods
    assert "session/resume" not in methods
    assert persist_binding(world.agent, second.proc) is True
    stored = _stored(world)
    assert stored["session_id"] == "acp-claude-1"
    assert stored["login_id"] == "claude"


# ---------------------------------------------------------------------------
# Pinned failure modes: fail closed, never fall back or reassign
# ---------------------------------------------------------------------------


def test_pinned_removed_login_fails_closed_before_spawn(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-removed", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    binding = _pinned_binding(world, "acp-removed", "ultra", dirs["ultra"], "gemini-4-neon")
    world.agent.session_db.values[("sess-removed", _BINDING_KEY)] = dict(binding)
    # Operator removed the ultra login; only backup remains configured.
    _configure_accounts(world, {"backup": config["backup"]})
    _write_meter(world, meter)
    with pytest.raises(LoginUnavailable) as caught:
        ensure(world.agent)
    assert caught.value.reason == "missing"
    assert caught.value.login_id == "ultra"
    assert world.spawns() == 0
    assert _stored(world) == binding


def test_pinned_root_remap_fails_closed_before_spawn(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-remap", model="gemini-4-neon")
    dirs, _, meter = _two_accounts(world)
    moved = world.root / "gemini-moved"
    moved.mkdir(parents=True, exist_ok=True)
    binding = _pinned_binding(world, "acp-remap", "ultra", dirs["ultra"], "gemini-4-neon")
    world.agent.session_db.values[("sess-remap", _BINDING_KEY)] = dict(binding)
    _configure_accounts(
        world, {"ultra": {"label": "Ultra", "priority": 0, "gemini_dir": str(moved)}}
    )
    _write_meter(world, {"ultra": _acct_state(_root(str(moved)), label="Ultra")})
    with pytest.raises(LoginUnavailable) as caught:
        ensure(world.agent)
    assert caught.value.reason == "missing"
    assert caught.value.login_id == "ultra"
    assert world.spawns() == 0
    assert _stored(world) == binding


def test_pinned_exhausted_login_does_not_fail_over_to_other_login(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-exhausted", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    future = _now_iso(3600 * 4)
    binding = _pinned_binding(world, "acp-exhausted", "ultra", dirs["ultra"], "gemini-4-neon")
    world.agent.session_db.values[("sess-exhausted", _BINDING_KEY)] = dict(binding)
    _configure_accounts(world, config)
    meter["ultra"]["pools"]["agy-gemini"] = _pool(
        health="exhausted", eligible=False, weekly_left=0.0, weekly_reset_at=future
    )
    _write_meter(world, meter)
    with pytest.raises(LoginUnavailable) as caught:
        ensure(world.agent)
    assert caught.value.reason == "weekly"
    assert caught.value.login_id == "ultra"
    assert caught.value.reset_at == future
    assert world.spawns() == 0
    assert _stored(world) == binding


def test_invalid_accounts_config_fails_closed_even_for_legacy_binding(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-invalid", model="gemini-4-neon")
    legacy = _legacy_binding(world, "acp-legacy-invalid")
    world.agent.session_db.values[("sess-invalid", _BINDING_KEY)] = dict(legacy)
    _configure_accounts(world, {"Bad": {"gemini_dir": "/abs/never-used"}})
    with pytest.raises(LoginUnavailable):
        ensure(world.agent)
    assert world.spawns() == 0
    assert _stored(world) == legacy


def test_new_session_without_trustworthy_meter_data_raises_refresh_no_spawn(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-nodata", model="gemini-4-neon")
    dirs, config, _ = _two_accounts(world)
    _configure_accounts(world, config)
    with pytest.raises(LoginUnavailable) as caught:
        ensure(world.agent)
    assert caught.value.reason == "unknown"
    assert "refresh" in str(caught.value).lower()
    assert world.spawns() == 0
    assert _stored(world) is None


def test_legacy_binding_without_login_fields_stays_on_default_in_multi_mode(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-legacy-multi", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    legacy = _legacy_binding(world, "acp-legacy-multi")
    world.agent.session_db.values[("sess-legacy-multi", _BINDING_KEY)] = dict(legacy)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-legacy-multi"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert resumed.proc.login_id == "default"
    assert _gemini_dir(_argv(world)) is None
    methods = [item.get("method") for item in world.report().get("methods") or []]
    assert "session/resume" in methods
    stored = _stored(world)
    assert stored["session_id"] == "acp-legacy-multi"
    assert stored["login_id"] == "default"
    assert stored["login_root_id"] == "default"
    assert stored["login_model"] == "gemini-4-neon"


# ---------------------------------------------------------------------------
# Pin survives native thread invalidation
# ---------------------------------------------------------------------------


def test_pin_survives_resume_failure_thread_invalidation(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-invalidate", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    world.agent.session_db.values[("sess-invalidate", _BINDING_KEY)] = _pinned_binding(
        world, "acp-old-thread", "ultra", dirs["ultra"], "gemini-4-neon"
    )
    # Backup ranks better now; the pin must still hold after the native thread is lost.
    meter["ultra"]["pools"]["agy-gemini"] = _pool(weekly_left=10.0, short_left=10.0, pace=-25.0)
    meter["backup"]["pools"]["agy-gemini"] = _pool(weekly_left=99.0, short_left=99.0, pace=50.0)
    _write_meter(world, meter)
    world.write(
        {
            "session_id": "acp-fresh-thread",
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    fresh = ensure(world.agent)
    assert fresh.is_new_session is True
    assert fresh.proc.login_id == "ultra"
    assert _gemini_dir(_argv(world)) == dirs["ultra"]
    # Binding keeps the pin (no ACP id from the dead thread).
    pin_only = _stored(world)
    assert pin_only == {
        "login_id": "ultra",
        "login_root_id": _root(dirs["ultra"]),
        "login_model": "gemini-4-neon",
    }
    assert "acp-old-thread" not in json.dumps(pin_only)
    assert persist_binding(world.agent, fresh.proc) is True
    stored = _stored(world)
    assert stored["session_id"] == "acp-fresh-thread"
    assert stored["login_id"] == "ultra"


def test_pinned_session_resumes_after_transient_login_unavailable(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-recover", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    binding = _pinned_binding(world, "acp-recover", "ultra", dirs["ultra"], "gemini-4-neon")
    world.agent.session_db.values[("sess-recover", _BINDING_KEY)] = dict(binding)
    _configure_accounts(world, config)
    future = _now_iso(3600 * 4)
    exhausted = dict(meter)
    exhausted["ultra"] = _acct_state(
        _root(dirs["ultra"]),
        priority=0,
        label="Ultra",
        pools={
            "agy-gemini": _pool(
                health="exhausted", eligible=False, weekly_left=0.0, weekly_reset_at=future
            ),
            "agy-3p": _pool(),
        },
    )
    _write_meter(world, exhausted)
    with pytest.raises(LoginUnavailable) as caught:
        ensure(world.agent)
    assert caught.value.reason == "weekly"
    assert world.spawns() == 0
    assert _stored(world) == binding
    # Reset passes / meter fresh again: the same pinned login resumes its thread.
    _write_meter(world, meter)
    world.write({"session_id": "acp-recover"})
    resumed = ensure(world.agent)
    assert resumed.is_new_session is False
    assert resumed.proc.login_id == "ultra"
    assert _gemini_dir(_argv(world)) == dirs["ultra"]
    methods = [item.get("method") for item in world.report().get("methods") or []]
    assert "session/resume" in methods


# ---------------------------------------------------------------------------
# Ephemeral spawns: cold compact, durable fork, detached fork, review
# ---------------------------------------------------------------------------


def test_cold_compact_spawns_on_bound_login(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-compact", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    world.agent.session_db.values[("sess-compact", _BINDING_KEY)] = _pinned_binding(
        world, "acp-compact", "backup", dirs["backup"], "gemini-4-neon"
    )
    _write_meter(world, meter)
    world.write({"prompts": [{"updates_before": ["summary"], "stopReason": "end_turn"}]})
    outcome = session_proc.compact_session(world.agent)
    assert world.spawns() == 1
    assert _gemini_dir(_spawn_argvs(world)[0]) == dirs["backup"]
    assert outcome.get("aborted") is not True


def test_cold_compact_pinned_login_unavailable_raises_before_spawn(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-compact-gone", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    world.agent.session_db.values[("sess-compact-gone", _BINDING_KEY)] = _pinned_binding(
        world, "acp-compact-gone", "ultra", dirs["ultra"], "gemini-4-neon"
    )
    _configure_accounts(world, {"backup": config["backup"]})
    _write_meter(world, meter)
    outcome = session_proc.compact_session(world.agent)
    assert outcome.get("noop") is True
    assert outcome.get("compacted") is False
    assert outcome.get("aborted") is False
    assert not outcome.get("error")
    assert outcome.get("headline") == "Compaction did not run."
    assert world.spawns() == 0


def test_durable_fork_inherits_parent_login_and_spawns_with_flags(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork-parent", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    parent = _pinned_binding(world, "acp-parent", "ultra", dirs["ultra"], "gemini-4-neon")
    world.agent.session_db.values[("sess-fork-parent", _BINDING_KEY)] = dict(parent)
    world.write(
        {
            "initialize": {
                "agentInfo": {"version": "1.6.7"},
                "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
            },
            "fork_session_id": "acp-fork-child",
        }
    )
    forked = session_proc.fork_session(
        parent_session_id="sess-fork-parent",
        child_session_id="sess-fork-child-row",
        persistence=world.agent.session_db,
    )
    assert forked is not None
    child = forked[_BINDING_KEY]
    assert child["acp_session_id"] == "acp-fork-child"
    assert child["login_id"] == "ultra"
    assert child["login_root_id"] == _root(dirs["ultra"])
    assert child["login_model"] == "gemini-4-neon"
    assert world.spawns() == 1
    assert _gemini_dir(_spawn_argvs(world)[0]) == dirs["ultra"]
    assert _stored(world, "sess-fork-parent") == parent
    assert _stored(world, "sess-fork-child-row") is None


def test_durable_fork_of_live_parent_uses_live_login_pin(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-live-fork", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write({"session_id": "acp-live-parent"})
    parent = ensure(world.agent)
    assert parent.proc.login_id == "ultra"
    world.write(
        {
            "initialize": {
                "agentInfo": {"version": "1.6.7"},
                "agentCapabilities": {"sessionCapabilities": {"fork": {}}},
            },
            "fork_session_id": "acp-live-fork-child",
        }
    )
    forked = session_proc.fork_session(
        parent_session_id="sess-live-fork",
        child_session_id="sess-live-fork-child-row",
        persistence=world.agent.session_db,
    )
    assert forked is not None
    child = forked[_BINDING_KEY]
    assert child["acp_session_id"] == "acp-live-fork-child"
    assert child["login_id"] == "ultra"
    assert child["login_root_id"] == _root(dirs["ultra"])
    assert child["login_model"] == "gemini-4-neon"
    assert world.spawns() == 2
    assert _gemini_dir(_spawn_argvs(world)[-1]) == dirs["ultra"]


def test_durable_fork_with_removed_pinned_login_raises_before_spawn(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork-gone", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, {"backup": config["backup"]})
    _write_meter(world, meter)
    world.agent.session_db.values[("sess-fork-gone", _BINDING_KEY)] = _pinned_binding(
        world, "acp-parent-gone", "ultra", dirs["ultra"], "gemini-4-neon"
    )
    with pytest.raises(LoginUnavailable) as caught:
        session_proc.fork_session(
            parent_session_id="sess-fork-gone",
            child_session_id="sess-fork-gone-child",
            persistence=world.agent.session_db,
        )
    assert caught.value.reason == "missing"
    assert world.spawns() == 0


def test_detached_persist_disabled_fork_keeps_parent_login_identity(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-fork-detached", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    parent = _pinned_binding(world, "acp-detached-parent", "backup", dirs["backup"], "gemini-4-neon")
    world.agent.session_db.values[("sess-fork-detached", _BINDING_KEY)] = dict(parent)
    parent_agent = world.agent
    fork = Agent(session_id="sess-fork-detached", platform="cli", model="gemini-4-neon")
    fork.session_db = parent_agent.session_db
    fork._persist_disabled = True
    world.write({"session_id": "acp-detached-child"})
    created = ensure(fork)
    assert created.proc.login_id == "backup"
    assert _gemini_dir(_argv(world)) == dirs["backup"]
    # The fork never writes the parent's store or binding.
    assert parent_agent.session_db.values[("sess-fork-detached", _BINDING_KEY)] == parent
    writes = [call for call in parent_agent.session_db.calls if call[0] == "patch"]
    assert writes == []


def test_cold_detached_fork_named_pin_with_removed_config_fails_closed(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-gone", model="gemini-4-neon")
    dirs, _, _ = _two_accounts(world)
    parent_binding = _pinned_binding(
        world, "acp-detached-parent-gone", "ultra", dirs["ultra"], "gemini-4-neon"
    )
    fork = Agent(session_id="sess-detached-gone", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {_BINDING_KEY: dict(parent_binding)}
    # Accounts configuration was removed after the parent session was pinned.
    with pytest.raises(LoginUnavailable) as caught:
        ensure(fork)
    assert caught.value.reason == "missing"
    assert caught.value.login_id == "ultra"
    assert world.spawns() == 0
    assert fork.session_db.calls == []
    assert fork.session_db.values == {}


@pytest.mark.parametrize(
    "snapshot",
    (None, {_BINDING_KEY: "not-json-binding"}),
)
def test_cold_detached_fork_unreadable_parent_snapshot_fails_closed(
    monkeypatch, tmp_path: Path, snapshot: Any
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-unreadable", model="gemini-4-neon")
    fork = Agent(session_id="sess-detached-unreadable", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = snapshot
    with pytest.raises(LoginUnavailable) as caught:
        ensure(fork)
    assert caught.value.reason == "unknown"
    assert "refusing to fall back to the default login" in str(caught.value)
    assert world.spawns() == 0
    assert fork.session_db.calls == []
    assert fork.session_db.values == {}


def test_cold_detached_fork_parent_snapshot_error_marker_fails_closed(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-error", model="gemini-4-neon")
    fork = Agent(session_id="sess-detached-error", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    fork._inherited_model_config_error = True
    world.write({"session_id": "acp-never"})
    with pytest.raises(LoginUnavailable) as caught:
        ensure(fork)
    assert caught.value.reason == "unknown"
    assert world.spawns() == 0


def test_cold_detached_fork_inherits_named_pin_while_configured(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-live", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    parent_binding = _pinned_binding(
        world, "acp-detached-parent-live", "backup", dirs["backup"], "gemini-4-neon"
    )
    fork = Agent(session_id="sess-detached-live", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {_BINDING_KEY: dict(parent_binding)}
    world.write({"session_id": "acp-detached-live-child"})
    created = ensure(fork)
    assert created.is_new_session is True
    assert created.proc.login_id == "backup"
    assert _gemini_dir(_argv(world)) == dirs["backup"]
    methods = [item.get("method") for item in world.report().get("methods") or []]
    assert "session/new" in methods
    assert "session/resume" not in methods
    assert [call for call in fork.session_db.calls if call[0] == "patch"] == []
    assert fork.session_db.values == {}


def test_cold_detached_fork_empty_snapshot_keeps_legacy_default(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-empty", model="gemini-4-neon")
    fork = Agent(session_id="sess-detached-empty", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    world.write({"session_id": "acp-detached-empty-child"})
    created = ensure(fork)
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert _gemini_dir(_argv(world)) is None
    assert fork.session_db.calls == []
    assert fork.session_db.values == {}


def test_combined_core_snapshot_read_failure_refuses_detached_fork(
    monkeypatch, tmp_path: Path
) -> None:
    import run_agent
    from agent import background_review as bg

    world = boot(monkeypatch, tmp_path, session_id="sess-core-fail", model="gemini-4-neon")

    class _ForkRecorder:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = kwargs.get("model")
            self.platform = kwargs.get("platform")
            self.provider = kwargs.get("provider")
            self.api_mode = kwargs.get("api_mode")
            self.tools = []
            self._cached_system_prompt = None
            self._cached_system_prompt_static = None
            self._memory_write_origin = None
            self._memory_write_context = None
            self._memory_store = None
            self._memory_enabled = None
            self._user_profile_enabled = None
            self._memory_nudge_interval = None
            self._skill_nudge_interval = None
            self.suppress_status_output = None
            self.session_start = None
            self.session_id = None
            self.valid_tool_names = set()
            self._tool_snapshot_generation = 0

    def _raising_get(_sid: Any) -> Any:
        raise OSError("parent store unreadable")

    parent = SimpleNamespace(
        model="gemini-4-neon",
        platform="cli",
        provider="hermes-agy",
        api_mode="agy_acp_delegated",
        session_id="sess-core-fail",
        quiet_mode=True,
        _memory_store=None,
        _memory_enabled=True,
        _user_profile_enabled=False,
        _memory_nudge_interval=5,
        _skill_nudge_interval=5,
        background_review_callback=None,
        status_callback=None,
        _cached_system_prompt="parent prompt",
        ephemeral_system_prompt="",
        session_start=datetime.now(UTC),
        _MEMORY_REVIEW_PROMPT="review memory",
        _SKILL_REVIEW_PROMPT="review skills",
        _COMBINED_REVIEW_PROMPT="review both",
        enabled_toolsets=[],
        disabled_toolsets=[],
        reasoning_config={"enabled": True, "effort": "medium"},
        prefill_messages=[],
        providers_allowed=[],
        providers_ignored=None,
        providers_order=None,
        provider_sort="throughput",
        provider_require_parameters=False,
        provider_data_collection=None,
        tools=[],
        persistence=SimpleNamespace(
            sessions=SimpleNamespace(get=_raising_get),
        ),
        _conversation_root_id=lambda: "conv-root",
    )
    monkeypatch.setattr(bg, "_delegated_parent_binding_key", lambda _agent: _BINDING_KEY)
    monkeypatch.setattr(
        bg,
        "_resolve_review_runtime",
        lambda _agent, _task_cfg=None: {
            "routed": False,
            "provider": "hermes-agy",
            "model": "gemini-4-neon",
            "api_mode": "agy_acp_delegated",
        },
    )
    monkeypatch.setattr(run_agent, "AIAgent", _ForkRecorder)
    monkeypatch.setattr(bg, "_inherit_parent_tool_surface", lambda *a, **k: None)
    monkeypatch.setattr(bg, "_detach_fork_compression", lambda *a, **k: None)
    monkeypatch.setattr(bg, "_review_input_token_budget", lambda *a, **k: None)
    fork, _rt, _routed = bg.build_cache_parity_fork(
        parent, {}, max_iterations=5, write_origin="side_question"
    )
    assert getattr(fork, "_inherited_model_config_error", None) is True
    assert fork._inherited_model_config == {}
    with pytest.raises(LoginUnavailable) as caught:
        ensure(fork)
    assert caught.value.reason == "unknown"
    assert world.spawns() == 0
    assert _spawn_argvs(world) == []


def test_cold_detached_fork_legacy_parent_snapshot_keeps_default(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-detached-legacy", model="gemini-4-neon")
    legacy_parent = _legacy_binding(world, "acp-parent-legacy")
    fork = Agent(session_id="sess-detached-legacy", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {_BINDING_KEY: dict(legacy_parent)}
    world.write({"session_id": "acp-detached-legacy-child"})
    created = ensure(fork)
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert _gemini_dir(_argv(world)) is None
    assert fork.session_db.calls == []
    assert fork.session_db.values == {}


def test_review_fork_uses_parent_login_flags(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-review", model="gemini-4-neon")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    parent = _pinned_binding(world, "acp-review-parent", "backup", dirs["backup"], "gemini-4-neon")
    world.agent.session_db.values[("sess-review", _BINDING_KEY)] = dict(parent)
    review = Agent(
        session_id="sess-review",
        platform="cli",
        model="gemini-4-neon",
        store=MemoryStore(),
    )
    review._persist_disabled = True
    review._session_db = None
    review.session_db = None
    review.persistence = None
    review.skip_background_review = True
    review._memory_write_origin = "background_review"
    review._memory_write_context = "background_review"
    review._turn_origin = "background_review"
    review._delegated_review_parent = world.agent
    review._delegated_review_tools = frozenset({"skill_view", "skills_list", "skill_manage", "memory"})
    world.write(
        {
            "initialize": {
                "agentInfo": {"version": "1.6.7"},
                "agentCapabilities": {
                    "sessionCapabilities": {"fork": {}},
                    "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
                },
            },
            "fork_session_id": "acp-review-fork",
        }
    )
    created = ensure(review)
    assert created.proc.login_id == "backup"
    assert _gemini_dir(_argv(world)) == dirs["backup"]
    assert _stored(world, "sess-review") == parent


# ---------------------------------------------------------------------------
# Host route_assignment seam helper (pure patch, no store)
# ---------------------------------------------------------------------------


def _route(**kwargs: Any) -> dict[str, Any] | None:
    params: dict[str, Any] = {
        "event": "session_created",
        "active": True,
        "session_id": "sess-route",
        "profile_id": "default",
        "model": "gemini-4-neon-high",
        "provider": "hermes-agy",
        "base_url": "agy://local",
        "api_mode": "agy_acp_delegated",
        "previous_model": None,
        "previous_provider": None,
        "previous_base_url": None,
        "previous_api_mode": None,
        "existing_model_config": {},
    }
    params.update(kwargs)
    return session_proc.route_assignment(**params)


def test_route_assignment_session_created_returns_pin_patch_only(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    existing: dict[str, Any] = {}
    patch = _route(existing_model_config=existing)
    assert patch == {
        _BINDING_KEY: {
            "login_id": "ultra",
            "login_root_id": _root(dirs["ultra"]),
            "login_model": "gemini-4-neon",
        }
    }
    assert existing == {}


def test_route_assignment_unconfigured_returns_none(monkeypatch, tmp_path: Path) -> None:
    boot(monkeypatch, tmp_path, session_id="unused")
    assert _route() is None
    assert (
        _route(
            event="model_changed",
            model="claude-opus-5-5",
            previous_model="gemini-4-neon",
            previous_provider="hermes-agy",
            previous_api_mode="agy_acp_delegated",
        )
        is None
    )


def test_route_assignment_active_false_drops_stale_binding(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    _configure_accounts(world, {"ultra": {"gemini_dir": str(world.root)}})
    assert _route(active=False, existing_model_config={}) is None
    assert _route(
        active=False, existing_model_config={_BINDING_KEY: {"login_id": "ultra"}}
    ) == {_BINDING_KEY: None}


def test_route_assignment_effort_only_model_change_returns_none(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    binding = _pinned_binding(world, "acp-route-effort", "ultra", dirs["ultra"], "gemini-4-neon")
    patch = _route(
        event="model_changed",
        model="gemini-4-neon-medium",
        previous_model="gemini-4-neon-high",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: dict(binding)},
    )
    assert patch is None


def test_route_assignment_model_change_same_login_keeps_thread_id(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs = _account_dirs(world, "ultra")
    _configure_accounts(
        world, {"ultra": {"label": "Ultra", "priority": 0, "gemini_dir": dirs["ultra"]}}
    )
    _write_meter(world, {"ultra": _acct_state(_root(dirs["ultra"]), label="Ultra")})
    binding = _pinned_binding(world, "acp-route-same", "ultra", dirs["ultra"], "gemini-4-neon")
    patch = _route(
        event="model_changed",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: dict(binding)},
    )
    assert patch is not None
    value = patch[_BINDING_KEY]
    assert value["session_id"] == "acp-route-same"
    assert value["login_id"] == "ultra"
    assert value["login_model"] == "claude-opus-5-5"


def test_route_assignment_model_change_other_login_drops_thread_id(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs = _account_dirs(world, "gem", "claude")
    _configure_accounts(
        world,
        {
            "gem": {"label": "Gem", "priority": 0, "gemini_dir": dirs["gem"]},
            "claude": {"label": "Claude", "priority": 0, "gemini_dir": dirs["claude"]},
        },
    )
    _write_meter(
        world,
        {
            "gem": _acct_state(_root(dirs["gem"]), label="Gem", models=["gemini-4-neon"]),
            "claude": _acct_state(_root(dirs["claude"]), label="Claude", models=["claude-opus-5-5"]),
        },
    )
    binding = _pinned_binding(world, "acp-route-other", "gem", dirs["gem"], "gemini-4-neon")
    patch = _route(
        event="model_changed",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: dict(binding)},
    )
    assert patch == {
        _BINDING_KEY: {
            "login_id": "claude",
            "login_root_id": _root(dirs["claude"]),
            "login_model": "claude-opus-5-5",
            "login_history_crossed": True,
        }
    }


def test_route_assignment_return_from_other_runtime_reassigns_fresh(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    # Stale binding from an earlier agy visit; session left agy in between.
    stale = _pinned_binding(world, "acp-stale-other", "backup", dirs["backup"], "gemini-4-neon")
    patch = _route(
        event="model_changed",
        model="gemini-4-neon-high",
        previous_model="gemini-4-neon",
        previous_provider="openrouter",
        previous_api_mode="chat_completions",
        existing_model_config={_BINDING_KEY: dict(stale)},
    )
    assert patch == {
        _BINDING_KEY: {
            "login_id": "ultra",
            "login_root_id": _root(dirs["ultra"]),
            "login_model": "gemini-4-neon",
            "login_history_crossed": True,
        }
    }


def test_route_assignment_session_created_no_data_raises(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs, config, _ = _two_accounts(world)
    _configure_accounts(world, config)
    with pytest.raises(LoginUnavailable):
        _route()


def test_route_assignment_removed_pinned_login_on_model_change_raises(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    dirs, _, _ = _two_accounts(world)
    binding = _pinned_binding(world, "acp-route-gone", "ultra", dirs["ultra"], "gemini-4-neon")
    with pytest.raises(LoginUnavailable) as caught:
        _route(
            event="model_changed",
            model="claude-opus-5-5",
            previous_model="gemini-4-neon",
            previous_provider="hermes-agy",
            previous_api_mode="agy_acp_delegated",
            existing_model_config={_BINDING_KEY: dict(binding)},
        )
    assert caught.value.reason == "missing"
    assert caught.value.login_id == "ultra"


def test_route_assignment_legacy_binding_real_model_change_adds_pin_and_keeps_thread(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="unused")
    _configure_accounts(world, {"default": {"label": "Home"}})
    _write_meter(
        world,
        {"default": _acct_state("default", label="Home")},
    )
    legacy = _legacy_binding(world, "acp-legacy-route")
    patch = _route(
        event="model_changed",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: dict(legacy)},
    )
    assert patch is not None
    value = patch[_BINDING_KEY]
    assert value["session_id"] == "acp-legacy-route"
    assert value["login_id"] == "default"
    assert value["login_root_id"] == "default"
    assert value["login_model"] == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# Journey: two turns through runtime.run_turn
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_run_turn_journey_pins_once_and_reuses_across_meter_changes(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-journey", model="gemini-4-neon-high")
    dirs, config, meter = _two_accounts(world)
    _configure_accounts(world, config)
    _write_meter(world, meter)
    world.write(
        {
            "session_id": "acp-journey",
            "prompts": [
                {"updates_before": ["first reply"], "stopReason": "end_turn"},
                {"updates_before": ["second reply"], "stopReason": "end_turn"},
            ],
        }
    )
    first = runtime.run_turn(world.agent, user_message="hello", messages=[])
    assert first["error"] is None
    assert world.spawns() == 1
    assert _gemini_dir(_spawn_argvs(world)[0]) == dirs["ultra"]
    stored = _stored(world)
    assert stored["login_id"] == "ultra"
    assert stored["login_model"] == "gemini-4-neon"
    assert stored["session_id"] == "acp-journey"

    # Meter ratios change between turns; the pinned login and child both hold.
    meter["ultra"]["pools"]["agy-gemini"] = _pool(weekly_left=8.0, short_left=9.0, pace=-20.0)
    meter["backup"]["pools"]["agy-gemini"] = _pool(weekly_left=99.0, short_left=99.0, pace=60.0)
    _write_meter(world, meter)
    second = runtime.run_turn(world.agent, user_message="again", messages=[])
    assert second["error"] is None
    assert world.spawns() == 1
    assert _stored(world)["login_id"] == "ultra"
