"""Creation deferral for verified project grants + override-active branch controls."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import reservation_store
import session_proc
from agent.delegated_runtime import compute_route_assignment
from fakes_proc import Agent, MemoryStore

import test_cold_login_isolation as cold
import test_grant_runtime as gr

_BINDING_KEY = "hermes_agy_acp"
_MARKERS = cold._ALPHA_MARKERS


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Any:
    clock = gr._Clock(gr.NOW)
    monkeypatch.setattr(session_proc, "_utcnow", clock, raising=False)
    yield clock
    session_proc.set_verified_host_identity_resolver(None)
    session_proc.close_all()


@pytest.fixture(autouse=True)
def host_identity() -> Any:
    ident = gr._Identity()
    session_proc.set_verified_host_identity_resolver(ident)
    yield ident
    session_proc.set_verified_host_identity_resolver(None)


@pytest.fixture
def host_runtime() -> Any:
    from agent.delegated_runtime import (
        DelegatedRuntimeSpec,
        register_delegated_runtime,
        unregister_delegated_runtime,
    )
    from providers import ProviderProfile, register_provider, unregister_provider

    async def run_turn(agent: Any, **kwargs: Any) -> Any:
        raise AssertionError("creation tests never run a host turn")

    profile = ProviderProfile(
        name="hermes-agy",
        api_mode="agy_acp_delegated",
        display_name="hermes-agy",
        description="grant creation test provider",
        auth_type="oauth_external",
        base_url="agy://local",
        supports_streaming=True,
        supports_health_check=False,
        supports_model_listing=True,
    )
    register_provider(profile)
    spec = DelegatedRuntimeSpec(
        api_mode="agy_acp_delegated",
        run_turn=run_turn,
        owns_authoritative_thread=True,
        supports_hermes_compaction=False,
        refuses_checkpoint_required=True,
        route_assignment=session_proc.route_assignment,
        route_assignment_key=_BINDING_KEY,
    )
    register_delegated_runtime(spec, replace=True)
    try:
        yield spec
    finally:
        unregister_delegated_runtime("agy_acp_delegated", expected=spec)
        unregister_provider("hermes-agy", expected=profile)


def _facts(
    *,
    session_id: str = "sess-create",
    profile: str = "default",
    project: str | None = "proj-a",
) -> dict[str, Any]:
    return {
        "verified": True,
        "profile_id": profile,
        "session_id": session_id,
        "project_id": project,
    }


def _create(
    *,
    session_id: str = "sess-create",
    profile_id: str = "default",
    model: str = "gemini-4-neon",
    existing: dict[str, Any] | None = None,
    creation_identity: Any = None,
) -> dict[str, Any] | None:
    return session_proc.route_assignment(
        event="session_created",
        active=True,
        session_id=session_id,
        profile_id=profile_id,
        model=model,
        provider="hermes-agy",
        base_url="agy://local",
        api_mode="agy_acp_delegated",
        existing_model_config=existing or {},
        creation_identity=creation_identity,
    )


def _new_agent(world: Any, session_id: str) -> Agent:
    return Agent(
        session_id=session_id,
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )


def test_creation_defers_for_verified_matching_project_grant_then_first_turn_uses_reserve(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name="create-grant",
        exhausted={"primary", "backup"},
    )
    grant = gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    status_before = reservation_store.status(
        home=gr._store_home(world), now=clock.now
    )
    store_dir = reservation_store.store_path(home=gr._store_home(world)).parent
    files_before = sorted(item.name for item in store_dir.iterdir())
    existing_config: dict[str, Any] = {}
    agent = _new_agent(world, "sess-create")
    patch = _create(
        profile_id=str(world.profile_dir),
        creation_identity=_facts(),
        existing=existing_config,
    )
    assert patch == {_BINDING_KEY: None}
    assert existing_config == {}
    assert gr._stored_optional(world, agent) is None
    status_after = reservation_store.status(
        home=gr._store_home(world), now=clock.now
    )
    assert status_after["active"] == status_before["active"]
    assert status_after["grants"] == status_before["grants"]
    assert sorted(item.name for item in store_dir.iterdir()) == files_before
    assert world.spawns() == 0

    host_identity.set("sess-create", project="proj-a")
    world.write(cold._fake_config(session_id="acp-reserve-create", reply="create reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, agent, [], "first granted turn", notices)
    report = world.report()
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "first granted turn" in cold._prompt_text(report)
    assert notices
    binding = gr._stored_optional(world, agent)
    assert isinstance(binding, dict)
    assert binding.get("login_id") is None
    assert binding.get("login_root_id") is None
    assert binding["login_override"] == {
        "login_id": "reserve",
        "login_root_id": gr._root(dirs["reserve"]),
        "source": "grant",
    }
    assert binding["session_id"] == "acp-reserve-create"
    assert grant["login_id"] == "reserve"


@pytest.mark.parametrize("event", ["revoked", "expired"])
def test_creation_deferral_revalidated_before_first_prompt(
    monkeypatch,
    tmp_path: Path,
    clock: Any,
    host_identity: Any,
    event: str,
) -> None:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name=f"create-{event}",
        exhausted={"primary", "backup"},
    )
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    assert _create(creation_identity=_facts()) == {_BINDING_KEY: None}
    agent = _new_agent(world, "sess-create")
    host_identity.set("sess-create", project="proj-a")
    if event == "revoked":
        assert gr._release(world, clock, scope_kind="project", scope_id="proj-a")
    else:
        clock.now = gr.NOW + timedelta(hours=31)
        gr._write_meter(world, dirs, clock, exhausted={"primary", "backup"})
    world.write(cold._fake_config(session_id="acp-never", reply="never"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, agent, [], "after authority loss", notices)
    assert result["completed"] is False
    assert str(result.get("error", "")).startswith("login_unavailable:weekly")
    assert world.spawns() == 0
    assert gr._stored_optional(world, agent) is None


def test_creation_preserves_ordinary_pin_when_ordinary_is_available(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="create-ordinary")
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    patch = _create(creation_identity=_facts())
    assert patch == {
        _BINDING_KEY: {
            "login_id": "primary",
            "login_root_id": gr._root(dirs["primary"]),
            "login_model": "gemini-4-neon",
        }
    }


@pytest.mark.parametrize(
    "case",
    [
        "no-identity",
        "unverified",
        "missing-project",
        "project-absent",
        "foreign-project",
        "wrong-profile",
        "wrong-session",
        "no-grant",
        "session-grant",
        "parallel-grants",
        "signed-out",
    ],
)
def test_creation_without_matching_authority_preserves_refusal(
    monkeypatch,
    tmp_path: Path,
    clock: Any,
    host_identity: Any,
    case: str,
) -> None:
    exhausted = {"primary", "backup"} if case != "signed-out" else set()
    world, dirs = gr._setup(
        monkeypatch, tmp_path, clock, name=f"neg-{case}", exhausted=exhausted
    )
    identity: Any = _facts()
    expected_reason = "weekly"
    if case == "signed-out":
        # Fresh signed-out primary, no grant: ordinary refusal preserved.
        gr._write_meter(world, dirs, clock, exhausted=set())
        state_path = Path(world.profile_dir) / "plugin-data" / "model-routing" / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["agy_accounts"]["accounts"]["primary"]["status"] = "signed_out"
        state["agy_accounts"]["accounts"]["reserve"]["status"] = "signed_out"
        state["agy_accounts"]["accounts"]["backup"]["status"] = "signed_out"
        state_path.write_text(json.dumps(state), encoding="utf-8")
        identity = None
        expected_reason = "signed_out"
    elif case != "no-grant":
        if case in ("foreign-project",):
            gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
        elif case in ("session-grant",):
            gr._apply(
                world,
                dirs,
                clock,
                scope_kind="session",
                scope_id="sess-create",
            )
        elif case == "parallel-grants":
            # A second reserve login with another matching project grant makes
            # the deferral choice ambiguous and must preserve refusal.
            dirs2 = dict(dirs)
            extra = world.root / "gemini-reserve-2"
            extra.mkdir(parents=True, exist_ok=True)
            dirs2["reserve-2"] = str(extra)
            config_path = Path(world.profile_dir) / "config.yaml"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["plugins"]["entries"]["hermes-agy"]["accounts"]["reserve-2"] = {
                "label": "Reserve 2",
                "priority": 1,
                "gemini_dir": str(extra),
                "reserve": True,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
            # Fixture adaptation for legacy ambiguous rows: the corrected store
            # refuses same-target parallel grants via unique indexes, so seed the
            # legacy shape directly (no indexes) to preserve the refusal control.
            import sqlite3
            store_db = reservation_store.store_path(home=gr._store_home(world))
            conn = sqlite3.connect(str(store_db))
            try:
                conn.execute("DROP INDEX IF EXISTS one_active_grant_per_target")
                conn.execute("DROP INDEX IF EXISTS one_active_grant_per_login")
                conn.execute("DROP INDEX IF EXISTS one_active_grant_per_root")
                row = conn.execute(
                    "SELECT id FROM grants WHERE profile_id='default' AND scope_kind='project' AND scope_id='proj-a' AND active=1 LIMIT 1"
                ).fetchone()
                assert row is not None
                conn.execute(
                    "INSERT INTO grants (id, login_id, login_root_id, profile_id, scope_kind, scope_id, "
                    "granted_at, expires_at, revoked_at, granted_by_actor, granted_by_session, created_via, active) "
                    "SELECT ?, ?, ?, profile_id, scope_kind, scope_id, granted_at, expires_at, NULL, "
                    "granted_by_actor, granted_by_session, created_via, 1 FROM grants WHERE id = ?",
                    ("legacy-parallel", "reserve-2", gr._root(extra), row[0]),
                )
                conn.commit()
            finally:
                conn.close()
        else:
            gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    if case == "no-identity":
        identity = None
    elif case == "unverified":
        identity = {**_facts(), "verified": False}
    elif case == "missing-project":
        identity = {
            "verified": True,
            "profile_id": "default",
            "session_id": "sess-create",
        }
    elif case == "project-absent":
        identity = _facts(project=None)
    elif case == "foreign-project":
        identity = _facts(project="proj-b")
    elif case == "wrong-profile":
        identity = _facts(profile="other-profile")
    elif case == "wrong-session":
        identity = _facts(session_id="sess-other")
    with pytest.raises(session_proc.LoginUnavailable) as caught:
        _create(creation_identity=identity)
    assert caught.value.reason == expected_reason
    if case == "no-grant":
        db_path = reservation_store.store_path(home=gr._store_home(world))
        assert not db_path.exists()
        assert not db_path.with_name("reservations.lock").exists()
    assert world.spawns() == 0


def test_creation_store_failure_preserves_ordinary_refusal(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name="neg-store",
        exhausted={"primary", "backup"},
    )
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(reservation_store, "authority_scope", boom)
    with pytest.raises(session_proc.LoginUnavailable) as caught:
        _create(creation_identity=_facts())
    assert caught.value.reason == "weekly"


def test_actual_host_callback_matches_plugin_creation_path(
    monkeypatch,
    tmp_path: Path,
    clock: Any,
    host_identity: Any,
    host_runtime: Any,
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="host-callback")
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    kwargs = dict(
        event="session_created",
        active=True,
        session_id="sess-create",
        profile_id=str(world.profile_dir),
        model="gemini-4-neon",
        provider="hermes-agy",
        base_url="agy://local",
        api_mode="agy_acp_delegated",
        existing_model_config={},
    )
    host_patch = compute_route_assignment(**kwargs)
    direct = _create(
        profile_id=str(world.profile_dir), creation_identity=_facts()
    )
    assert host_patch == direct == {
        _BINDING_KEY: {
            "login_id": "primary",
            "login_root_id": gr._root(dirs["primary"]),
            "login_model": "gemini-4-neon",
        }
    }

    world2, dirs2 = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name="host-callback-refuse",
        exhausted={"primary", "backup"},
    )
    gr._apply(world2, dirs2, clock, scope_kind="project", scope_id="proj-a")
    kwargs2 = dict(kwargs, profile_id=str(world2.profile_dir))
    params = inspect.signature(compute_route_assignment).parameters
    if "creation_identity" in params:
        patch = compute_route_assignment(
            **kwargs2, creation_identity=_facts()
        )
        assert patch == {_BINDING_KEY: None}
    else:
        from persistence.core.errors import AuthorityRefusal

        with pytest.raises(AuthorityRefusal) as refused:
            compute_route_assignment(**kwargs2)
        assert refused.value.reason == "route_assignment_unavailable"
        assert _create(creation_identity=_facts()) == {_BINDING_KEY: None}


# ---------------------------------------------------------------------------
# Branch controls while a temporary grant override is active
# ---------------------------------------------------------------------------

def _branch_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, name: str) -> Any:
    import test_branch_login_inheritance as bt

    world = bt.BranchWorld(tmp_path, monkeypatch)
    root_reserve = tmp_path / "root_reserve"
    root_reserve.mkdir(parents=True, exist_ok=True)
    world.root_reserve = root_reserve
    world.root_reserve_id = bt._root(root_reserve)
    world.write_accounts(
        {
            "primary": {
                "label": "Primary",
                "priority": 0,
                "gemini_dir": str(world.root_primary),
            },
            "reserve": {
                "label": "Reserve",
                "priority": 1,
                "gemini_dir": str(root_reserve),
                "reserve": True,
            },
            "backup": {
                "label": "Backup",
                "priority": 2,
                "gemini_dir": str(world.root_backup),
            },
        }
    )
    now = datetime.now(UTC)
    pool = {
        "health": "ok",
        "eligible": True,
        "weekly_left": 80.0,
        "short_left": 70.0,
        "weekly_reset_at": None,
        "short_reset_at": None,
        "pace": 10.0,
    }
    def acct(root_id: str, priority: int, label: str, models: list[str]) -> dict[str, Any]:
        return {
            "label": label,
            "priority": priority,
            "root_id": root_id,
            "status": "ok",
            "observed_at": now.isoformat(),
            "models": models,
            "pools": {"agy-gemini": dict(pool), "agy-3p": dict(pool)},
        }
    state_dir = world.hermes_home / "plugin-data" / "model-routing"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "agy_accounts": {
                    "schema": 1,
                    "stale_after_s": 7200,
                    "accounts": {
                        "primary": acct(
                            world.root_primary_id, 0, "Primary", ["gemini-4-neon"]
                        ),
                        "reserve": acct(
                            world.root_reserve_id,
                            1,
                            "Reserve",
                            ["gemini-4-neon", "claude-opus-5-5"],
                        ),
                        "backup": acct(
                            world.root_backup_id, 2, "Backup", ["gemini-4-neon"]
                        ),
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return world


def _override_parent_binding(world: Any, *, acp_id: str = "acp-reserve-parent") -> dict[str, Any]:
    return {
        "login_id": "primary",
        "login_root_id": world.root_primary_id,
        "login_model": "gemini-4-neon",
        "login_override": {
            "login_id": "reserve",
            "login_root_id": world.root_reserve_id,
            "source": "grant",
        },
        "login_history_crossed": True,
        "session_id": acp_id,
        "acp_session_id": acp_id,
        "cwd": str(world.tmp),
        "dirs_fingerprint": "dirs",
        "prompt_fingerprint": "prompt",
        "mcp_fingerprint": "mcp",
        "cli_fingerprint": "cli",
        "agy_version": "1.6.7",
    }


def _write_branch_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    name: str,
    child_binding: dict[str, Any],
    child_session_id: str,
    with_grant: bool,
    clock: Any,
    host_identity: Any,
    dirs_override: dict[str, str] | None = None,
) -> tuple[Any, dict[str, str], Agent, dict[str, Any], list[tuple[str, str]]]:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=name)
    if dirs_override is not None:
        dirs = dict(dirs_override)
        gr._write_config(world, dirs)
        gr._write_meter(world, dirs, clock)
    if with_grant:
        gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
        host_identity.set(child_session_id, project="proj-a")
    agent = Agent(
        session_id=child_session_id,
        platform="cli",
        model="gemini-4-neon",
        store=MemoryStore(),
    )
    agent.session_db.values[(child_session_id, _BINDING_KEY)] = dict(child_binding)
    world.write(cold._fake_config(session_id="acp-child-run", reply="child reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, agent, cold._prior_messages(), "child current only", notices
    )
    return world, dirs, agent, result, notices


@pytest.mark.parametrize("with_grant", [False, True])
def test_partial_branch_while_override_active_keeps_pin_and_restriction(
    tmp_path,
    monkeypatch,
    clock,
    host_identity,
    host_runtime,
    with_grant,
) -> None:
    world = _branch_world(tmp_path, monkeypatch, name="branch-partial")
    parent_binding = _override_parent_binding(world)
    with world.open() as store:
        store.ready()
        sid, _ = world.commit_parent(
            store,
            {_BINDING_KEY: parent_binding, "provider": "hermes-agy"},
            request_id="req-override-parent",
        )
        ids = world.seed_messages(store, sid, 4)
        child, child_mc = world.branch(store, sid, through=ids[1])
    child_binding = child_mc[_BINDING_KEY]
    assert child_binding == {
        "login_id": "primary",
        "login_root_id": world.root_primary_id,
        "login_model": "gemini-4-neon",
        "login_history_crossed": True,
    }
    assert "login_override" not in child_binding
    assert "acp-reserve-parent" not in json.dumps(child_binding)
    assert "session_id" not in child_binding

    fake, dirs, agent, result, notices = _write_branch_child(
        monkeypatch,
        tmp_path,
        name=f"partial-child-{with_grant}",
        child_binding=child_binding,
        child_session_id=child,
        with_grant=with_grant,
        clock=clock,
        host_identity=host_identity,
        dirs_override={
            "primary": str(world.root_primary),
            "reserve": str(world.root_reserve),
            "backup": str(world.root_backup),
        },
    )
    report = fake.report()
    assert result["completed"] is True
    forbidden_markers = cold._all_method_text(report)
    for marker in _MARKERS:
        assert marker not in forbidden_markers
    assert "child current only" in cold._prompt_text(report)
    assert len(cold._method_params(report, "session/prompt")) == 1
    if with_grant:
        assert cold._gemini_dir(cold._argv(fake)) == dirs["reserve"]
        assert notices
    else:
        assert cold._gemini_dir(cold._argv(fake)) == dirs["primary"]
    after = agent.session_db.values[(child, _BINDING_KEY)]
    assert after["login_id"] == "primary"
    assert after["login_history_crossed"] is True
    assert "acp-reserve-parent" not in json.dumps(after)
    if with_grant:
        assert after["login_override"]["login_id"] == "reserve"
    else:
        assert "login_override" not in after


def test_native_fork_plugin_refuses_override_parent_without_spawn(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="fork-guard")
    binding = {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
        "login_override": {
            "login_id": "reserve",
            "login_root_id": gr._root(dirs["reserve"]),
            "source": "grant",
        },
        "login_history_crossed": True,
        "session_id": "acp-reserve-parent",
        "acp_session_id": "acp-reserve-parent",
        "cwd": str(world.work),
    }
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    world.write(
        cold._fake_config(
            session_id="acp-child", reply="never", fork=True
        )
    )
    assert (
        session_proc.fork_session(
            parent_session_id="sess-cold",
            child_session_id="sess-child",
            agent=world.agent,
        )
        is None
    )
    assert world.spawns() == 0


def test_native_fork_refuses_override_parent_and_prepared_child_is_sanitized(
    tmp_path, monkeypatch, clock, host_identity, host_runtime
) -> None:
    world = _branch_world(tmp_path, monkeypatch, name="branch-native")
    parent_binding = _override_parent_binding(world)
    with world.open() as store:
        store.ready()
        sid, epoch = world.commit_parent(
            store,
            {_BINDING_KEY: parent_binding, "provider": "hermes-agy"},
            request_id="req-native-parent",
        )
        world.seed_messages(store, sid, 4)
        # Direct plugin fork_session refuses a temporary-override parent.
        agent_for_fork = Agent(
            session_id=sid,
            platform="cli",
            model="gemini-4-neon",
            store=MemoryStore(),
        )
        agent_for_fork.session_db.values[(sid, _BINDING_KEY)] = dict(parent_binding)
        assert (
            session_proc.fork_session(
                parent_session_id=sid, child_session_id="child-x", agent=agent_for_fork
            )
            is None
        )
        # A prepared native child patch cannot inherit override as authority or
        # reuse the parent thread; host projection pins stay authoritative.
        child_binding = {
            **_override_parent_binding(world, acp_id="acp-child-native"),
            "acp_session_id": "acp-child-native",
            "session_id": "acp-child-native",
        }
        boundary = store.runtime.branch_boundary(epoch, session_id=sid)
        prepared = {
            "snapshot": {"target": sid},
            "child_model_config": {_BINDING_KEY: child_binding},
            "fork_boundary": boundary.to_guard(),
            "request_id": "req-native-child",
            "child": "unused",
        }
        child, child_mc = world.branch(store, sid, prepared=prepared)
    assert "acp-reserve-parent" not in json.dumps(child_mc)
    staged = child_mc[_BINDING_KEY]
    assert staged["login_id"] == "primary"
    assert staged["login_history_crossed"] is True

    fake, dirs, agent, result, notes = _write_branch_child(
        monkeypatch,
        tmp_path,
        name="native-child-no-grant",
        child_binding=staged,
        child_session_id=child,
        with_grant=False,
        clock=clock,
        host_identity=host_identity,
        dirs_override={
            "primary": str(world.root_primary),
            "reserve": str(world.root_reserve),
            "backup": str(world.root_backup),
        },
    )
    report = fake.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(fake)) == dirs["primary"]
    for marker in _MARKERS:
        assert marker not in cold._all_method_text(report)
    after = agent.session_db.values[(child, _BINDING_KEY)]
    assert after["login_id"] == "primary"
    assert "login_override" not in after
    assert after["session_id"] == "acp-child-run"
    assert "acp-child-native" not in json.dumps(after)
    assert "acp-reserve-parent" not in json.dumps(after)


# ---------------------------------------------------------------------------
# Host SDK turn_identity boundary + plugin registration lifecycle
# ---------------------------------------------------------------------------

def _sdk_response(
    *,
    session_id: str = "sess-sdk",
    profile_id: str = "default",
    schema: Any = 1,
    verified: Any = True,
    reason: Any = "ok",
    project_state: Any = "assigned",
    project_id: Any = "proj-a",
    source: Any = {"platform": "local", "chat_type": "dm"},
    lineage: Any = {"kind": "root"},
    project_active: Any = None,
) -> dict[str, Any]:
    response = {
        "schema": schema,
        "verified": verified,
        "reason": reason,
        "profile_id": profile_id,
        "session_id": session_id,
        "project_state": project_state,
        "project_id": project_id,
        "source": source,
        "lineage": lineage,
    }
    if project_active is not None:
        response["project_active"] = project_active
    return response


def _load_plugin_module() -> tuple[str, Any]:
    repo_root = str(Path(__file__).resolve().parents[1])
    module_name = "grant_create_pkg_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        module_name,
        os.path.join(repo_root, "__init__.py"),
        submodule_search_locations=[repo_root],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module_name, module


def test_turn_identity_sdk_response_validation_rejects_inconsistent_shapes() -> None:
    validate = session_proc.validate_turn_identity_response
    args = {"expected_session_id": "sess-sdk", "expected_profile_id": "default"}
    assert validate(_sdk_response(), **args) == {
        "profile_id": "default",
        "project_id": "proj-a",
        "session_id": "sess-sdk",
    }
    assert validate(
        _sdk_response(project_state="detached", project_id=None), **args
    ) == {"profile_id": "default", "project_id": None, "session_id": "sess-sdk"}
    assert validate(
        _sdk_response(project_state="auto", project_id=None), **args
    ) == {"profile_id": "default", "project_id": None, "session_id": "sess-sdk"}
    bad = [
        _sdk_response(verified=False, session_id="residual-session", project_id="proj-a"),
        _sdk_response(schema=2),
        _sdk_response(schema=True),
        _sdk_response(reason="denied"),
        _sdk_response(project_state="assigned", project_id=None),
        _sdk_response(project_state="assigned", project_id=""),
        _sdk_response(project_state="detached", project_id="proj-a"),
        _sdk_response(project_state="auto", project_id=""),
        _sdk_response(project_state="unknown", project_id="proj-a"),
        _sdk_response(profile_id="other-profile"),
        _sdk_response(session_id="sess-other"),
        _sdk_response(source=None),
        _sdk_response(source=""),
        _sdk_response(lineage=[]),
        _sdk_response(lineage=[123]),
        {k: v for k, v in _sdk_response().items() if k != "source"},
        {k: v for k, v in _sdk_response().items() if k != "lineage"},
        {k: v for k, v in _sdk_response().items() if k != "project_id"},
        {k: v for k, v in _sdk_response().items() if k != "project_state"},
        "not-a-mapping",
        None,
    ]
    for response in bad:
        assert validate(response, **args) is None, response
    assert (
        validate(
            _sdk_response(project_state="assigned", project_id="proj-a", project_active=False),
            **args,
        )
        is None
    )


def test_turn_identity_adapter_registration_lifecycle_and_no_cache(
    monkeypatch, tmp_path
) -> None:
    module_name, module = _load_plugin_module()
    mod_session = sys.modules[f"{module_name}.session_proc"]
    calls: list[str] = []
    responses: list[Any] = [
        _sdk_response(project_state="assigned", project_id="proj-a"),
        _sdk_response(project_state="detached", project_id=None),
        _sdk_response(verified=False, session_id="residual", project_id="proj-a"),
        RuntimeError("sdk down"),
        _sdk_response(profile_id="other-profile"),
    ]

    class FakeSessions:
        def turn_identity(self, *, expected_session_id: str) -> Any:
            calls.append(expected_session_id)
            item = responses.pop(0) if responses else _sdk_response()
            if isinstance(item, BaseException):
                raise item
            return item

    class Ctx:
        def __init__(self) -> None:
            self.profile_name = "default"
            self.sessions = FakeSessions()
            self.specs: list[Any] = []
            self.unloads: list[Any] = []

        def has_capability(self, name: str) -> bool:
            return name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj: Any) -> None:
            self.specs.append(spec_obj)

        def on_unload(self, fn: Any) -> None:
            self.unloads.append(fn)

    agent = SimpleNamespace(session_id="sess-sdk")
    try:
        ctx = Ctx()
        module.register(ctx)
        assert module._TURN_IDENTITY_INSTALLED is True
        resolver = mod_session._HOST_IDENTITY_RESOLVER
        assert callable(resolver)
        assert resolver(agent) == {
            "profile_id": "default",
            "project_id": "proj-a",
            "session_id": "sess-sdk",
        }
        assert resolver(agent) == {
            "profile_id": "default",
            "project_id": None,
            "session_id": "sess-sdk",
        }
        assert resolver(agent) is None
        assert resolver(agent) is None
        assert resolver(agent) is None
        assert calls == ["sess-sdk"] * 5

        for unload in ctx.unloads:
            unload()
        assert mod_session._HOST_IDENTITY_RESOLVER is None
        assert module._TURN_IDENTITY_INSTALLED is False

        # Reload with a fresh context: no stale identity or old SDK binding.
        old_calls = list(calls)
        ctx2 = Ctx()
        responses[:] = [_sdk_response(project_state="auto", project_id=None)]
        module.register(ctx2)
        resolver2 = mod_session._HOST_IDENTITY_RESOLVER
        assert resolver2 is not None
        assert resolver2(agent) == {
            "profile_id": "default",
            "project_id": None,
            "session_id": "sess-sdk",
        }
        assert calls[len(old_calls):] == ["sess-sdk"]
        for unload in ctx2.unloads:
            unload()
        assert mod_session._HOST_IDENTITY_RESOLVER is None

        # Legacy host context without turn_identity stays ordinary-only.
        class LegacyCtx(Ctx):
            def __init__(self) -> None:
                super().__init__()
                self.sessions = SimpleNamespace()

        ctx3 = LegacyCtx()
        module.register(ctx3)
        assert module._TURN_IDENTITY_INSTALLED is False
        assert mod_session._HOST_IDENTITY_RESOLVER is None
        for unload in ctx3.unloads:
            unload()
    finally:
        for key in list(sys.modules):
            if key == module_name or key.startswith(module_name + "."):
                sys.modules.pop(key, None)


@pytest.mark.parametrize(
    "response",
    [
        _sdk_response(verified=False, session_id="residual", project_id="proj-a"),
        _sdk_response(schema=2),
        _sdk_response(project_state="assigned", project_id=None),
        _sdk_response(profile_id="other-profile"),
        _sdk_response(session_id="sess-other"),
        _sdk_response(source=None),
    ],
)
def test_sdk_boundary_rejects_inconsistent_identity_before_reserve_use(
    monkeypatch, tmp_path: Path, clock: Any, response: dict[str, Any]
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="sdk-bad")
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    sdk_calls: list[str] = []

    def sdk(*, expected_session_id: str) -> Any:
        sdk_calls.append(expected_session_id)
        return dict(response)

    session_proc.set_verified_host_identity_resolver(
        session_proc.make_host_turn_identity_resolver(
            sdk, expected_profile_id="default"
        )
    )
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, [], "assigned work", notices)
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert "login_override" not in gr._stored(world)
    assert notices == []
    assert sdk_calls == ["sess-cold"]


def test_sdk_boundary_valid_identity_opens_reserve_and_fresh_call_each_turn(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="sdk-good")
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    responses: list[Any] = [
        _sdk_response(session_id="sess-cold", project_state="assigned", project_id="proj-a"),
        _sdk_response(
            session_id="sess-cold",
            verified=False,
            reason="not_member",
            project_state="detached",
            project_id=None,
        ),
    ]
    calls: list[str] = []

    def sdk(*, expected_session_id: str) -> Any:
        calls.append(expected_session_id)
        return responses.pop(0) if responses else _sdk_response(
            session_id=expected_session_id, verified=False
        )

    session_proc.set_verified_host_identity_resolver(
        session_proc.make_host_turn_identity_resolver(
            sdk, expected_profile_id="default"
        )
    )
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "grant turn", notices)
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert notices
    assert gr._stored(world)["login_override"]["login_id"] == "reserve"

    world.write(cold._fake_config(session_id="acp-primary-2", reply="primary reply"))
    notices2: list[tuple[str, str]] = []
    second = cold._run(world, world.agent, first["messages"], "membership gone", notices2)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert notices2
    assert "login_override" not in gr._stored(world)
    assert calls == ["sess-cold", "sess-cold"]
