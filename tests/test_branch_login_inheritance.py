"""Real-SQLite branch login inheritance (correction B1).

A branch without a native fork thread must keep only the parent's route
assignment pin (login_id/login_root_id/login_model) on the child row, never
ACP/session handles, paths, fingerprints, unrelated model_config fields or
stale prepared fork patches. Quota flips must not move the child to another
login, and a removed/remapped pinned login fails closed.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import session_proc
from login_accounts import LoginUnavailable

_BINDING_KEY = "hermes_agy_acp"
_PIN = {"login_id": "primary", "login_root_id": "ROOT_PRIMARY", "login_model": "gemini-4-neon"}


@pytest.fixture(autouse=True)
def _register_branch_runtime(request):
    """Register the plugin provider and delegated runtime through supported host APIs."""
    from agent.delegated_runtime import (
        DelegatedRuntimeSpec,
        register_delegated_runtime,
        unregister_delegated_runtime,
    )
    from providers import ProviderProfile, register_provider, unregister_provider

    async def run_turn(agent, **kwargs):
        raise AssertionError("branch inheritance tests never run a turn")

    profile = ProviderProfile(
        name="hermes-agy", api_mode="agy_acp_delegated", display_name="hermes-agy",
        description="branch inheritance test provider", auth_type="oauth_external",
        base_url="agy://local", supports_streaming=True, supports_health_check=False,
        supports_model_listing=True,
    )
    register_provider(profile)
    spec = DelegatedRuntimeSpec(
        api_mode="agy_acp_delegated", run_turn=run_turn, owns_authoritative_thread=True,
        supports_hermes_compaction=False, refuses_checkpoint_required=True,
        route_assignment_key=_BINDING_KEY,
    )
    register_delegated_runtime(spec, replace=True)

    def cleanup():
        unregister_delegated_runtime("agy_acp_delegated", expected=spec)
        unregister_provider("hermes-agy", expected=profile)

    request.addfinalizer(cleanup)
    return spec


def _root(path: Path) -> str:
    return hashlib.sha256(os.path.realpath(path).encode("utf-8")).hexdigest()


def _acct(root_id: str, *, short: float, priority: int = 0, label: str = "acct") -> dict[str, Any]:
    now = datetime.now(UTC)
    pool = {
        "health": "ok" if short > 15 else "hot",
        "eligible": True,
        "weekly_left": 80.0,
        "short_left": short,
        "weekly_reset_at": (now + timedelta(days=4)).isoformat(),
        "short_reset_at": (now + timedelta(hours=3)).isoformat(),
        "pace": 10.0,
    }
    return {
        "label": label, "priority": priority, "root_id": root_id, "status": "ok",
        "observed_at": now.isoformat(), "models": ["gemini-4-neon", "claude-opus-5-5"],
        "pools": {"agy-gemini": pool, "agy-3p": dict(pool)},
    }


class BranchWorld:
    def __init__(self, tmp_path: Path, monkeypatch):
        self.tmp = tmp_path
        self.hermes_home = tmp_path / "hermes"
        self.user_home = tmp_path / "home"
        self.root_primary = tmp_path / "root_primary"
        self.root_backup = tmp_path / "root_backup"
        for path in (self.hermes_home, self.user_home, self.root_primary, self.root_backup):
            path.mkdir(parents=True, exist_ok=True)
        self.root_primary_id = _root(self.root_primary)
        self.root_backup_id = _root(self.root_backup)
        monkeypatch.setenv("HERMES_HOME", str(self.hermes_home))
        monkeypatch.setenv("HOME", str(self.user_home))
        self.write_accounts({
            "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(self.root_primary)},
            "backup": {"label": "Backup", "priority": 0, "gemini_dir": str(self.root_backup)},
        })
        self.write_quota(primary_short=90.0, backup_short=10.0)

    def write_accounts(self, accounts: dict[str, Any]) -> None:
        (self.hermes_home / "config.yaml").write_text(
            json.dumps({"plugins": {"entries": {"hermes-agy": {"accounts": accounts}}}}),
            encoding="utf-8",
        )

    def write_quota(self, *, primary_short: float, backup_short: float) -> None:
        state_dir = self.hermes_home / "plugin-data" / "model-routing"
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "agy_accounts": {
                "schema": 1, "stale_after_s": 7200,
                "accounts": {
                    "primary": _acct(self.root_primary_id, short=primary_short, label="Primary"),
                    "backup": _acct(self.root_backup_id, short=backup_short, label="Backup"),
                },
            }
        }
        (state_dir / "state.json").write_text(json.dumps(payload), encoding="utf-8")

    def open(self):
        from persistence_assembly import open_persistence, profile_scope

        return open_persistence(profile_scope(home=self.hermes_home))

    def commit_parent(self, store, model_config: dict[str, Any], *, request_id: str = "req-1") -> tuple[str, int]:
        from gateway.platforms.base import Platform, SessionSource
        from gateway.session import SessionEntry, build_session_key
        from persistence.authority.bindings import local_session_id
        from persistence.sqlite.authority._local import commit_local_session

        now = datetime.now(UTC)
        sid = local_session_id(str(self.hermes_home), "u1", request_id)
        source = SessionSource(Platform.LOCAL, sid, user_id="u1", chat_type="dm")
        route = build_session_key(source)
        entry = SessionEntry(route, sid, now, now, origin=source, platform=Platform.LOCAL)
        policy = {
            "source": "cli", "model": "gemini-4-neon", "cwd": str(self.tmp),
            "config_json": json.dumps({"model": {"default": "gemini-4-neon", "provider": "hermes-agy"}}),
            "request_json": json.dumps({"source": "cli", "model": "gemini-4-neon"}),
        }
        receipt = {
            "profile_id": str(self.hermes_home), "principal_id": "u1", "request_id": request_id,
            "session_id": sid, "route": route, "entry": entry.to_dict(), "policy": policy,
        }
        epoch = store.runtime.begin_epoch(instance_id="branch-test")
        commit_local_session(
            store.bindings._store.holder(), epoch=epoch, receipt=receipt, client_request={},
            created_source="cli", model_config=model_config,
        )
        return sid, epoch

    def seed_messages(self, store, sid: str, count: int = 4) -> list[int]:
        now = datetime.now(UTC).timestamp()

        def write(conn):
            for index in range(count):
                conn.execute(
                    "INSERT INTO messages(session_id,role,content,timestamp) VALUES(?,?,?,?)",
                    (sid, "user" if index % 2 == 0 else "assistant", f"m{index}", now + index),
                )
            return [row[0] for row in conn.execute(
                "SELECT id FROM messages WHERE session_id=? ORDER BY id", (sid,)).fetchall()]

        return store.bindings._store.holder()._execute_write(write)

    def branch(self, store, sid: str, *, through: int | None = None,
               prepared: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        from persistence.sqlite.authority._mutation_publish import branch_in_transaction

        holder = store.bindings._store.holder()
        payload = {"through_message_id": through} if through is not None else {}

        def write(conn):
            return branch_in_transaction(holder, conn, sid, payload, prepared=prepared)

        _, result = holder._execute_write(write)
        child = result["branched_session_id"]
        with holder._read_ctx() as conn:
            raw = conn.execute("SELECT model_config FROM sessions WHERE id=?", (child,)).fetchone()[0]
        return child, json.loads(raw or "{}")


def _full_binding(world: BranchWorld, *, acp_id: str | None = "acp-parent-1",
                  crossed: Any = None) -> dict[str, Any]:
    binding = {
        **_PIN, "login_root_id": world.root_primary_id,
        "cwd": str(world.tmp), "dirs_fingerprint": "dirs", "prompt_fingerprint": "prompt",
        "mcp_fingerprint": "mcp", "cli_fingerprint": "cli", "agy_version": "1.6.7",
        "private_sibling": "must-not-copy",
    }
    if acp_id:
        binding["session_id"] = acp_id
        binding["acp_session_id"] = acp_id
    if crossed is not None:
        binding["login_history_crossed"] = crossed
    return binding


def _pin_only(world: BranchWorld, *, crossed: bool = False) -> dict[str, Any]:
    pin: dict[str, Any] = {
        "login_id": "primary", "login_root_id": world.root_primary_id, "login_model": "gemini-4-neon",
    }
    if crossed:
        pin["login_history_crossed"] = True
    return pin


@pytest.mark.parametrize("case", ["pre-turn-1", "mid-transcript"])
def test_branch_without_native_thread_keeps_only_pin_and_quota_flip_cannot_rerank(tmp_path, monkeypatch, case):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        binding = _full_binding(world, acp_id=None if case == "pre-turn-1" else "acp-parent-1")
        sid, _ = world.commit_parent(store, {
            _BINDING_KEY: binding, "provider": "hermes-agy", "private_note": {"a": 1},
        })
        ids = world.seed_messages(store, sid, 4)
        through = ids[1] if case == "mid-transcript" else None
        child, child_mc = world.branch(store, sid, through=through)
        # Flip quota so backup is healthier/better than the parent's pinned primary.
        world.write_quota(primary_short=10.0, backup_short=90.0)
        resolved = session_proc._resolve_login_for_turn(
            model_base="gemini-4-neon", identity_binding=child_mc.get(_BINDING_KEY), session_id=child,
        )
        assert resolved.id == "primary"
        assert resolved.raw is not None and resolved.raw.gemini_dir == str(world.root_primary)
        assert child_mc[_BINDING_KEY] == _pin_only(world)
        assert "private_note" not in child_mc and "provider" not in child_mc
        for forbidden in ("acp_session_id", "session_id", "cwd", "dirs_fingerprint",
                          "prompt_fingerprint", "mcp_fingerprint", "cli_fingerprint", "private_sibling"):
            assert forbidden not in child_mc[_BINDING_KEY]


def test_branch_removed_or_remapped_pinned_login_fails_closed_not_fresh_pick(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, _ = world.commit_parent(store, {_BINDING_KEY: _full_binding(world)})
        world.seed_messages(store, sid, 2)
        world.write_accounts({"backup": {
            "label": "Backup", "priority": 0, "gemini_dir": str(world.root_backup),
        }})
        world.write_quota(primary_short=10.0, backup_short=90.0)
        child, child_mc = world.branch(store, sid, through=1)
        with pytest.raises(LoginUnavailable) as refused:
            session_proc._resolve_login_for_turn(
                model_base="gemini-4-neon", identity_binding=child_mc.get(_BINDING_KEY), session_id=child,
            )
        assert refused.value.reason == "missing"
        assert child_mc[_BINDING_KEY] == _pin_only(world)

        # Root remap on the pinned login also fails closed (never selects backup).
        world.write_accounts({
            "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(world.tmp / "remapped")},
            "backup": {"label": "Backup", "priority": 0, "gemini_dir": str(world.root_backup)},
        })
        (world.tmp / "remapped").mkdir(exist_ok=True)
        with pytest.raises(LoginUnavailable) as remapped:
            session_proc._resolve_login_for_turn(
                model_base="gemini-4-neon", identity_binding=child_mc.get(_BINDING_KEY), session_id=child,
            )
        assert remapped.value.reason in {"missing", "unknown"}


def test_stale_prepared_native_patch_is_dropped_and_authoritative_pin_survives(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(store, {_BINDING_KEY: _full_binding(world)})
        world.seed_messages(store, sid, 4)
        child_binding = {**_full_binding(world, acp_id="acp-child-stale")}
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: child_binding},
            "fork_boundary": {"target": sid, "boundary": 0, "whole_tip": 0, "rollback_active_turn": False},
            "request_id": "branch-stale", "child": "unused",
        }
        child, child_mc = world.branch(store, sid, prepared=prepared)
        assert "acp-child-stale" not in json.dumps(child_mc)
        assert child_mc[_BINDING_KEY] == _pin_only(world)


def test_fresh_prepared_native_tip_patch_keeps_its_own_thread(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(store, {_BINDING_KEY: _full_binding(world)})
        world.seed_messages(store, sid, 4)
        boundary = store.runtime.branch_boundary(epoch, session_id=sid)
        child_binding = {**_full_binding(world, acp_id="acp-child-1")}
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: child_binding},
            "fork_boundary": boundary.to_guard(),
            "request_id": "branch-native", "child": "unused",
        }
        child, child_mc = world.branch(store, sid, prepared=prepared)
        assert child_mc[_BINDING_KEY]["acp_session_id"] == "acp-child-1"
        assert child_mc[_BINDING_KEY]["session_id"] == "acp-child-1"
        assert child_mc[_BINDING_KEY]["login_id"] == "primary"


def test_branch_unrelated_or_legacy_parent_does_not_invent_assignment(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        # Unrelated provider with no assignment record.
        sid1, _ = world.commit_parent(store, {"provider": "anthropic", "private_note": {"a": 1}},
                                      request_id="req-unrelated")
        ids1 = world.seed_messages(store, sid1, 2)
        child1, mc1 = world.branch(store, sid1, through=ids1[0])
        assert set(mc1) == {"_branched_from", "_fork_after_row_id"}

        # Legacy binding without login pin fields stays legacy (no pin invented).
        legacy = {"session_id": "acp-legacy", "acp_session_id": "acp-legacy", "cwd": str(world.tmp)}
        sid2, _ = world.commit_parent(store, {_BINDING_KEY: legacy}, request_id="req-legacy")
        ids2 = world.seed_messages(store, sid2, 2)
        child2, mc2 = world.branch(store, sid2, through=ids2[0])
        assert _BINDING_KEY not in mc2
        assert set(mc2) == {"_branched_from", "_fork_after_row_id"}


def test_branch_rollback_active_turn_drops_native_patch_and_keeps_pin_only(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(store, {_BINDING_KEY: _full_binding(world)})
        ids = world.seed_messages(store, sid, 4)
        holder = store.bindings._store.holder()

        def add_active_turn(conn):
            conn.execute(
                "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,"
                "lineage_json,payload_json,payload_digest,intent,status,owner_epoch,generation,"
                "transcript_mark,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("adm-1", "req-turn", "u1", sid, json.dumps([sid]), "{}", "digest-1", "queue",
                 "started", int(epoch), 0, max(ids), datetime.now(UTC).timestamp()),
            )

        holder._execute_write(add_active_turn)
        boundary = store.runtime.branch_boundary(epoch, session_id=sid)
        assert boundary.rollback_active_turn is True
        # Even a prepared native patch is dropped while a turn is active; pin still survives.
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: _full_binding(world, acp_id="acp-child-active")},
            "fork_boundary": boundary.to_guard(), "request_id": "branch-active", "child": "unused",
        }
        _child, child_mc = world.branch(store, sid, prepared=prepared)
        assert "acp-child-active" not in json.dumps(child_mc)
        assert child_mc[_BINDING_KEY] == _pin_only(world)


def test_branch_pin_spawns_on_parent_login_after_quota_flip(tmp_path, monkeypatch):
    from fakes_proc import boot

    world = boot(monkeypatch, tmp_path, session_id="branch-child", model="gemini-4-neon")
    primary = world.root / "primary"
    backup = world.root / "backup"
    primary.mkdir()
    backup.mkdir()
    (world.profile_dir / "config.yaml").write_text(json.dumps({"plugins": {"entries": {"hermes-agy": {"accounts": {
        "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(primary)},
        "backup": {"label": "Backup", "priority": 0, "gemini_dir": str(backup)},
    }}}}}), encoding="utf-8")
    state_dir = world.profile_dir / "plugin-data" / "model-routing"
    state_dir.mkdir(parents=True)
    (state_dir / "state.json").write_text(json.dumps({"agy_accounts": {
        "schema": 1, "stale_after_s": 7200, "accounts": {
            "primary": _acct(_root(primary), short=10.0, label="Primary"),
            "backup": _acct(_root(backup), short=90.0, label="Backup"),
        },
    }}), encoding="utf-8")
    pin = {"login_id": "primary", "login_root_id": _root(primary), "login_model": "gemini-4-neon"}
    world.agent.session_db.values[("branch-child", _BINDING_KEY)] = pin
    world.write({"session_id": "acp-child"})
    created = session_proc.ensure(world.agent)
    assert created.proc.login_id == "primary"
    argv = json.loads(world.spawn_log.read_text(encoding="utf-8").splitlines()[0])["argv"]
    assert argv[argv.index("--gemini-dir") + 1] == str(primary)
    assert str(backup) not in argv


def _session_count(world: BranchWorld, store) -> int:
    with store.bindings._store.holder()._read_ctx() as conn:
        return conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]


@pytest.mark.parametrize("decoy,drop_profile", [
    ("alpha_settings", False),
    ("gateway_runtime", False),
    ("alpha_settings", True),
])
def test_branch_unregistered_runtime_with_decoy_fails_closed(
    tmp_path, monkeypatch, _register_branch_runtime, decoy, drop_profile,
):
    from agent.delegated_runtime import unregister_delegated_runtime
    from persistence.core.errors import AuthorityRefusal
    from providers import get_provider_profile, unregister_provider

    unregister_delegated_runtime("agy_acp_delegated", expected=_register_branch_runtime)
    if drop_profile:
        profile = get_provider_profile("hermes-agy")
        unregister_provider("hermes-agy", expected=profile)
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        decoy_binding = {
            "login_id": "other", "login_root_id": "other-root", "login_model": "gemini-4-neon",
        }
        sid, _ = world.commit_parent(store, {
            decoy: decoy_binding, _BINDING_KEY: _full_binding(world), "provider": "hermes-agy",
        })
        ids = world.seed_messages(store, sid, 4)
        with pytest.raises(AuthorityRefusal) as refused:
            world.branch(store, sid, through=ids[1])
        assert refused.value.reason == "route_assignment_unavailable"
        assert refused.value.field == "branch"
        assert _session_count(world, store) == 1


def test_branch_projection_ignores_decoy_keys_and_keeps_restriction(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        decoy = {"login_id": "other", "login_root_id": "other-root", "login_model": "gemini-4-neon"}
        sid, _ = world.commit_parent(store, {
            "alpha_settings": dict(decoy), "gateway_runtime": dict(decoy),
            _BINDING_KEY: _full_binding(world, crossed=True), "provider": "hermes-agy",
            "private_note": {"a": 1},
        })
        ids = world.seed_messages(store, sid, 4)
        child, child_mc = world.branch(store, sid, through=ids[1])
        world.write_quota(primary_short=10.0, backup_short=90.0)
        assert "alpha_settings" not in child_mc and "gateway_runtime" not in child_mc
        assert "private_note" not in child_mc and "provider" not in child_mc
        assert child_mc[_BINDING_KEY] == _pin_only(world, crossed=True)
        resolved = session_proc._resolve_login_for_turn(
            model_base="gemini-4-neon", identity_binding=child_mc.get(_BINDING_KEY), session_id=child,
        )
        assert resolved.id == "primary"
        assert resolved.raw is not None and resolved.raw.gemini_dir == str(world.root_primary)


@pytest.mark.parametrize("clear", ["omit", "false"])
def test_branch_native_fresh_patch_cannot_erase_restriction(tmp_path, monkeypatch, clear):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(store, {
            _BINDING_KEY: _full_binding(world, crossed=True), "provider": "hermes-agy",
        })
        world.seed_messages(store, sid, 4)
        boundary = store.runtime.branch_boundary(epoch, session_id=sid)
        child_binding = {
            "login_id": "primary", "login_root_id": world.root_primary_id,
            "login_model": "gemini-4-neon",
            "acp_session_id": "acp-child-1", "session_id": "acp-child-1",
        }
        if clear == "false":
            child_binding["login_history_crossed"] = False
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: child_binding},
            "fork_boundary": boundary.to_guard(),
            "request_id": "branch-native-restriction", "child": "unused",
        }
        _child, child_mc = world.branch(store, sid, prepared=prepared)
        binding = child_mc[_BINDING_KEY]
        assert binding == {
            "login_id": "primary", "login_root_id": world.root_primary_id,
            "login_model": "gemini-4-neon", "login_history_crossed": True,
            "acp_session_id": "acp-child-1", "session_id": "acp-child-1",
        }


def test_branch_stale_prepared_patch_after_pin_change_is_dropped(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(store, {
            _BINDING_KEY: _full_binding(world, crossed=True), "provider": "hermes-agy",
        })
        world.seed_messages(store, sid, 4)
        boundary = store.runtime.branch_boundary(epoch, session_id=sid)
        stale = {
            **_full_binding(world, acp_id="acp-child-stale", crossed=True),
            "login_id": "other", "login_root_id": "other-root",
        }
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: stale},
            "fork_boundary": boundary.to_guard(),
            "request_id": "branch-stale-pin", "child": "unused",
        }
        _child, child_mc = world.branch(store, sid, prepared=prepared)
        assert "acp-child-stale" not in json.dumps(child_mc)
        assert child_mc[_BINDING_KEY] == _pin_only(world, crossed=True)


@pytest.mark.parametrize("case", ["partial-pin", "malformed-restriction", "non-dict"])
def test_branch_partial_or_malformed_identity_fails_closed(tmp_path, monkeypatch, case):
    from persistence.core.errors import AuthorityRefusal

    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        if case == "partial-pin":
            binding = {"login_id": "primary", "login_model": "gemini-4-neon"}
        elif case == "malformed-restriction":
            binding = _full_binding(world, crossed="true")
        else:
            binding = "not-a-dict"
        sid, _ = world.commit_parent(store, {_BINDING_KEY: binding, "provider": "hermes-agy"})
        ids = world.seed_messages(store, sid, 4)
        with pytest.raises(AuthorityRefusal) as refused:
            world.branch(store, sid, through=ids[1])
        assert refused.value.reason == "route_assignment_unavailable"
        assert refused.value.field == "branch"
        assert _session_count(world, store) == 1


def test_branch_legacy_unbound_does_not_assert_permission(tmp_path, monkeypatch):
    world = BranchWorld(tmp_path, monkeypatch)
    with world.open() as store:
        store.ready()
        sid1, _ = world.commit_parent(store, {
            "provider": "anthropic", "private_note": {"a": 1},
            "alpha_settings": {"login_id": "other", "login_root_id": "other-root", "login_model": "gemini-4-neon"},
        }, request_id="req-unrelated-2")
        ids1 = world.seed_messages(store, sid1, 2)
        _c1, mc1 = world.branch(store, sid1, through=ids1[0])
        assert set(mc1) == {"_branched_from", "_fork_after_row_id"}

        legacy = {"session_id": "acp-legacy", "acp_session_id": "acp-legacy", "cwd": str(world.tmp)}
        sid2, _ = world.commit_parent(store, {_BINDING_KEY: legacy}, request_id="req-legacy-2")
        ids2 = world.seed_messages(store, sid2, 2)
        _c2, mc2 = world.branch(store, sid2, through=ids2[0])
        assert _BINDING_KEY not in mc2

        legacy_crossed = {**legacy, "login_history_crossed": True}
        sid3, _ = world.commit_parent(store, {_BINDING_KEY: legacy_crossed}, request_id="req-legacy-crossed")
        ids3 = world.seed_messages(store, sid3, 2)
        _c3, mc3 = world.branch(store, sid3, through=ids3[0])
        assert mc3[_BINDING_KEY] == {"login_history_crossed": True}
