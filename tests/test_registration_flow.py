"""Actual plugin registration, command lookup/dispatch, reload and unload tests.

Uses a synthetic installed plugin copy in an isolated clean Hermes home and the
real PluginManager discovery/registration API (no mocked registry lookups).
Synthetic fixtures only; no network, credentials, real accounts or live state.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path

import pytest

from test_reservation_gateway import NOW, World, _state

import login_accounts
import reservation_store as store


class RegWorld(World):
    def install_plugin(self, monkeypatch, *, accounts: dict | None | str = "default",
                       granted: bool = True) -> None:
        src = Path(__file__).resolve().parents[1]
        dest = self.hermes_home / "plugins" / "hermes-agy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(
            src, dest,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache",
                                          ".ruff_cache", "tests"),
        )
        bundled = self.tmp / "empty-bundled"
        bundled.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
        monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
        cfg = json.loads(json.dumps(self.cfg))
        plugins = cfg.setdefault("plugins", {})
        plugins["enabled"] = ["hermes-agy"]
        entry = plugins.setdefault("entries", {}).setdefault("hermes-agy", {})
        if granted:
            entry["granted_capabilities"] = ["delegated_runtime"]
        else:
            entry.pop("granted_capabilities", None)
        if accounts == "default":
            pass  # keep accounts from the base config
        elif accounts is None:
            if isinstance(entry.get("config"), dict):
                entry["config"].pop("accounts", None)
        else:
            entry.setdefault("config", {})["accounts"] = accounts
        (self.hermes_home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        self.cfg = cfg
        from hermes_cli.plugins import get_plugin_manager

        manager = get_plugin_manager()
        manager.discover_and_load(force=True)
        self.manager = manager


@pytest.fixture
def reg_world(tmp_path, monkeypatch):
    world = RegWorld(tmp_path, monkeypatch)
    monkeypatch.setattr("reservation_store.utcnow", lambda: NOW)
    try:
        yield world
    finally:
        try:
            manager = getattr(world, "manager", None)
            if manager is not None:
                manager.unload()
        finally:
            world.close()


@pytest.mark.asyncio
async def test_actual_register_reload_unload_and_real_dispatch(reg_world, monkeypatch):
    from hermes_cli.plugins import (
        get_plugin_command_handler, get_plugin_manager,
        registered_plugin_command,
    )
    from agent.delegated_runtime import get_delegated_runtime
    from providers import get_provider_profile

    reg_world.install_plugin(monkeypatch)
    manager = reg_world.manager = get_plugin_manager()
    loaded = manager._plugins.get("hermes-agy")
    assert loaded is not None and loaded.enabled is True and loaded.error is None
    assert registered_plugin_command("agy-reserve") == "agy-reserve"
    handler = get_plugin_command_handler("agy-reserve")
    assert callable(handler)
    assert get_provider_profile("hermes-agy") is not None
    assert get_delegated_runtime("agy_acp_delegated") is not None
    active_cmd = [
        reg for regs in manager._ownership_ledger.values() for reg in regs
        if reg.active and reg.kind == "command" and reg.key == "agy-reserve"
    ]
    assert len(active_cmd) == 1

    session = reg_world.create_local(reg_world.actor(), "registered-owner")
    sid = session.session_id
    out = await reg_world.command(sid, "apply reserve 30")
    assert "Reservation recorded" in out and "Scope: this session" in out
    p = store.store_path(reg_world.hermes_home)
    now = datetime.now(UTC)
    assert len(store.active_grants(now=now, path=p)) == 1
    # Real selector accepts the recorded grant using target's own facts.
    assert reg_world.selector_select(sid, at=now).id == "reserve"
    assert reg_world.selector_decide(sid, at=now).login.id == "reserve"

    # Force reload through the real manager: no duplicate or stale command registration.
    manager.discover_and_load(force=True)
    assert registered_plugin_command("agy-reserve") == "agy-reserve"
    assert callable(get_plugin_command_handler("agy-reserve"))
    assert loaded is not manager._plugins.get("hermes-agy")
    assert manager._plugins["hermes-agy"].enabled is True
    assert manager._plugins["hermes-agy"].error is None
    assert get_provider_profile("hermes-agy") is not None
    assert get_delegated_runtime("agy_acp_delegated") is not None
    active_cmd = [
        reg for regs in manager._ownership_ledger.values() for reg in regs
        if reg.active and reg.kind == "command" and reg.key == "agy-reserve"
    ]
    assert len(active_cmd) == 1
    assert sum(1 for key in manager._plugin_commands if key == "agy-reserve") == 1
    # Store persisted across reload; real command dispatch works after reload.
    status = await reg_world.command(sid, "status")
    assert "Recorded reservations for this target:" in status
    assert "Account: Reserve" in status
    released = await reg_world.command(sid, "release")
    assert "Reservation released" in released
    assert store.active_grants(now=now, path=p) == []

    # Release/unload removes command, provider and delegated runtime registrations.
    assert manager.unload("hermes-agy") is True
    assert "agy-reserve" not in manager._plugin_commands
    assert get_plugin_command_handler("agy-reserve") is None
    assert registered_plugin_command("agy-reserve") is None
    assert get_provider_profile("hermes-agy") is None
    assert get_delegated_runtime("agy_acp_delegated") is None
    active_cmd = [
        reg for regs in manager._ownership_ledger.values() for reg in regs
        if reg.active and reg.kind == "command" and reg.key == "agy-reserve"
    ]
    assert active_cmd == []
    # Re-discovery after an unload registers a fresh single command again.
    manager.discover_and_load(force=True)
    assert registered_plugin_command("agy-reserve") == "agy-reserve"
    assert get_provider_profile("hermes-agy") is not None
    assert get_delegated_runtime("agy_acp_delegated") is not None
    manager.unload("hermes-agy")


@pytest.mark.asyncio
async def test_actual_register_without_reserve_and_ordinary_signin_independent(reg_world, monkeypatch):
    from hermes_cli.plugins import get_plugin_command_handler, registered_plugin_command

    # Accounts configured with only an ordinary login: no reserve, no named-reserve controls.
    accounts = {
        "primary": {"label": "Primary", "priority": 0,
                    "gemini_dir": str(reg_world.primary_dir)},
    }
    reg_world.install_plugin(monkeypatch, accounts=accounts)
    assert registered_plugin_command("agy-reserve") == "agy-reserve"
    assert callable(get_plugin_command_handler("agy-reserve"))

    session = reg_world.create_local(reg_world.actor(), "ordinary-owner")
    sid = session.session_id
    p = store.store_path(reg_world.hermes_home)
    # Reserve login absent and ordinary login not marked reserve: refused, no store created.
    out_missing = await reg_world.command(sid, "apply reserve 1")
    assert "not configured" in out_missing
    out_plain = await reg_world.command(sid, "apply primary 1")
    assert "not marked reserve: true" in out_plain
    out_named = await reg_world.command(sid, "apply some-named-account 1")
    assert "not configured" in out_named
    assert not p.exists()

    # Ordinary sign-in selection stays independent (primary configured/healthy).
    state_path = reg_world.tmp / "state-ordinary.json"
    state_path.write_text(json.dumps(_state(reg_world.primary_dir, reg_world.reserve_dir,
                                            reg_world.reserve2_dir, exhausted=False)), encoding="utf-8")
    picked = login_accounts.select_login(
        "gemini-4-neon", config=reg_world.cfg, state_path=state_path,
        session_id=sid, profile_id="default", project_id=None, now=NOW,
        authority_scope=None,
    )
    assert picked.id == "primary" and picked.reserve is False
    # No accounts configured at all keeps the legacy ordinary default selection.
    no_accounts_cfg = json.loads(json.dumps(reg_world.cfg))
    del no_accounts_cfg["plugins"]["entries"]["hermes-agy"]["config"]
    legacy = login_accounts.select_login(
        "gemini-4-neon", config=no_accounts_cfg, state_path=state_path, now=NOW,
    )
    assert legacy.id == "default" and legacy.reserve is False and legacy.acp_args() == ()


@pytest.mark.asyncio
async def test_registration_requires_capability_and_no_command_without_grant(reg_world, monkeypatch):
    from hermes_cli.plugins import get_plugin_command_handler, registered_plugin_command
    from agent.delegated_runtime import get_delegated_runtime
    from providers import get_provider_profile

    reg_world.install_plugin(monkeypatch, granted=False)
    loaded = reg_world.manager._plugins.get("hermes-agy")
    assert loaded is not None and loaded.enabled is True
    # Without the delegated_runtime capability the plugin register() returns early;
    # no command/provider/runtime is registered and nothing is exposed.
    assert registered_plugin_command("agy-reserve") is None
    assert get_plugin_command_handler("agy-reserve") is None
    assert get_provider_profile("hermes-agy") is None
    assert get_delegated_runtime("agy_acp_delegated") is None


def test_old_host_without_command_identity_denies_reads_and_mutations(reg_world, monkeypatch, tmp_path):
    old_core_env = os.environ.get("GRANT_TEST_OLD_CORE_ROOT")
    candidate = Path(old_core_env) if old_core_env else Path(__file__).resolve().parents[3] / "integration-r2" / "core"
    if not (candidate / "gateway").is_dir():
        pytest.skip("older host core not available")
    plugin_src = Path(__file__).resolve().parents[1]
    old_root = tmp_path / "old-host"
    old_root.mkdir()
    script = textwrap.dedent('''
        import hashlib, importlib.util, json, os, shutil, sys
        from datetime import UTC, datetime
        from pathlib import Path
        root = Path(sys.argv[1]); src = Path(sys.argv[2])
        home = root / "hermes"; (home / "plugins").mkdir(parents=True)
        shutil.copytree(src, home / "plugins" / "hermes-agy",
                        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache",
                                                      ".ruff_cache", "tests"))
        bundled = root / "empty-bundled"; bundled.mkdir()
        user_home = root / "user-home"; user_home.mkdir()
        os.environ["HERMES_HOME"] = str(home)
        os.environ["HOME"] = str(user_home)
        os.environ["HERMES_BUNDLED_PLUGINS"] = str(bundled)
        os.environ["HERMES_ENABLE_PROJECT_PLUGINS"] = "0"
        from hermes_constants import set_hermes_home_override
        set_hermes_home_override(home)
        primary = root / "gemini-primary"; primary.mkdir()
        reserve = root / "gemini-reserve"; reserve.mkdir()
        root_hash = hashlib.sha256(os.path.realpath(str(reserve)).encode()).hexdigest()
        cfg = {"plugins": {"enabled": ["hermes-agy"], "entries": {"hermes-agy": {
            "granted_capabilities": ["delegated_runtime"],
            "config": {"accounts": {
                "primary": {"label": "Primary", "gemini_dir": str(primary)},
                "reserve": {"label": "Reserve", "gemini_dir": str(reserve), "reserve": True},
            }}}}}}
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        from hermes_cli.plugins import (PluginManager, get_plugin_command_handler,
                                        registered_plugin_command)
        from hermes_cli.plugin_command_dispatch import invoke_plugin_command
        from hermes_cli.plugin_sdk.sessions import HostSessions
        assert not hasattr(HostSessions, "command_identity"), "expected older host without identity"
        mgr = PluginManager()
        mgr.discover_and_load()
        assert registered_plugin_command("agy-reserve") == "agy-reserve"
        handler = get_plugin_command_handler("agy-reserve")
        assert callable(handler)
        spec = importlib.util.spec_from_file_location(
            "old_reservation_store", str(home / "plugins" / "hermes-agy" / "reservation_store.py"))
        store = importlib.util.module_from_spec(spec); spec.loader.exec_module(store)
        db = store.store_path(home)
        now = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
        # Fresh home: no store creation for denied status/apply/release.
        out1 = invoke_plugin_command(handler, "status", session_id="s-op", source=None)
        out2 = invoke_plugin_command(handler, "apply reserve 1", session_id="s-op", source=None)
        out3 = invoke_plugin_command(handler, "release", session_id="s-op", source=None)
        fresh_store_absent = not db.exists()
        # Seeded active grant: still no read leak and no mutation.
        grant = store.apply_grant(login_id="reserve", login_root_id=root_hash,
                                  profile_id="default", scope_kind="session", scope_id="s-op",
                                  hours=30, granted_by_actor="uid:old", granted_by_session="s-op",
                                  now=now, path=db)
        before = store.active_grants(now=now, path=db)
        out4 = invoke_plugin_command(handler, "status", session_id="s-op", source=None)
        out5 = invoke_plugin_command(handler, "apply reserve 1", session_id="s-op", source=None)
        out6 = invoke_plugin_command(handler, "release", session_id="s-op", source=None)
        after = store.active_grants(now=now, path=db)
        leaks = {
            "reserve": "reserve" in out4.lower(),
            "session": "s-op" in out4,
            "root": root_hash[:12] in out4,
            "recorded": "recorded" in out4.lower(),
        }
        print(json.dumps({
            "fresh_store_absent": fresh_store_absent,
            "outputs": [out1, out2, out3, out4, out5, out6],
            "before": before, "after": after, "leaks": leaks,
            "grant_id": grant["id"],
        }))
    ''')
    script_path = old_root / "probe_old_host.py"
    script_path.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(candidate)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(reg_world.tmp)
    proc = subprocess.run([sys.executable, "-B", str(script_path), str(old_root), str(plugin_src)],
                          text=True, capture_output=True, env=env, timeout=60, cwd=str(old_root))
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["fresh_store_absent"] is True
    for out in result["outputs"]:
        assert "verified host command identity is unavailable" in out
    assert result["before"] == result["after"] and len(result["before"]) == 1
    assert result["before"][0]["id"] == result["grant_id"]
    assert not any(result["leaks"].values()), result["leaks"]
