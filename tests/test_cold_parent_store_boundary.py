"""Detached cold fork parent-store boundary and cached restriction preservation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import session_proc
from fakes_proc import Agent

import test_cold_login_isolation as cold
import test_grant_runtime as gr
import test_override_clear as oc

_BINDING_KEY = "hermes_agy_acp"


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


def _detached_fork(world: Any, *, session_id: str | None = None) -> Agent:
    fork = Agent(
        session_id=session_id or world.agent.session_id,
        platform="cli",
        model="gemini-4-neon",
    )
    fork.session_db = world.agent.session_db
    fork._persist_disabled = True
    assert not hasattr(fork, "_inherited_model_config")
    return fork


def _named_restricted_pin(world: Any, dirs: dict[str, str]) -> dict[str, Any]:
    return {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": True,
    }


def test_cold_detached_fork_no_carrier_reads_shared_store_and_refuses_marker_only(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="cold-parent-marker",
                            exhausted=set())
    marker = {"login_history_crossed": True}
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(marker)
    oc._remove_accounts(world)
    fork = _detached_fork(world)
    calls_before = len(world.agent.session_db.calls)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(fork, model="gemini-4-neon")
    assert world.spawns() == 0
    assert world.agent.session_db.values[("sess-cold", _BINDING_KEY)] == marker
    assert fork.session_db.values[("sess-cold", _BINDING_KEY)] == marker
    new_calls = world.agent.session_db.calls[calls_before:]
    assert all(call[0] == "get" for call in new_calls)
    assert new_calls, "restriction check must read the shared parent store read-only"


def test_cold_detached_fork_no_carrier_reads_shared_store_and_refuses_named_restriction(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="cold-parent-named",
                            exhausted=set())
    binding = _named_restricted_pin(world, dirs)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    oc._remove_accounts(world)
    fork = _detached_fork(world)
    calls_before = len(world.agent.session_db.calls)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(fork, model="gemini-4-neon")
    assert world.spawns() == 0
    assert world.agent.session_db.values[("sess-cold", _BINDING_KEY)] == binding
    new_calls = world.agent.session_db.calls[calls_before:]
    assert all(call[0] == "get" for call in new_calls)
    assert new_calls


def test_explicit_empty_snapshot_legacy_default_and_no_store_read(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world = gr.boot(monkeypatch, tmp_path, name="cold-empty-snapshot",
                    session_id="sess-empty", model="gemini-4-neon")
    fork = Agent(session_id="sess-empty", platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    world.write({"session_id": "acp-detached-empty-child"})
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert cold._gemini_dir(cold._argv(world)) is None
    assert fork.session_db.calls == []
    assert fork.session_db.values == {}


def test_never_switched_no_store_no_carrier_keeps_legacy_default_without_writes(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="cold-parent-empty",
                            exhausted=set())
    oc._remove_accounts(world)
    fork = _detached_fork(world)
    calls_before = len(world.agent.session_db.calls)
    world.write(cold._fake_config(session_id="acp-default-legacy", reply="legacy"))
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert cold._gemini_dir(cold._argv(world)) is None
    new_calls = world.agent.session_db.calls[calls_before:]
    assert all(call[0] == "get" for call in new_calls)
    assert fork.session_db.values == {}


def test_active_cached_history_restriction_not_lost_with_stale_ordinary_pin(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="cached-restricted-pin",
                            exhausted=set())
    binding = {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": True,
    }
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    world.write(cold._fake_config(session_id="acp-restricted-live", reply="first reply"))
    result = cold._run(world, world.agent, [], "restricted start", [])
    assert result["completed"] is True
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None and proc.history_restricted is True
    stored = gr._stored(world)
    # Stale ordinary pin in the store drops the marker while the active child is restricted.
    stale = dict(stored)
    stale.pop("login_history_crossed", None)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(stale)
    identity = session_proc._session_identity_binding(
        world.agent, review_attempt=False, review_parent_binding=None,
        cand=proc, configured=True,
    )
    assert session_proc._history_restricted(identity) is True
    ensured = session_proc.ensure(world.agent, model="gemini-4-neon")
    assert ensured.history_seed_allowed is False
    assert ensured.seed_blocked_reason == "history_crossed"
    # A committed turn restores the marker in the stored binding (pin preserved).
    world.write(cold._fake_config(session_id="acp-restricted-live", reply="second reply"))
    result2 = cold._run(world, world.agent, [{"role": "user", "content": "x"}], "second", [])
    assert result2["completed"] is True
    after = gr._stored(world)
    assert after["login_history_crossed"] is True
    assert after["login_id"] == "primary"
    assert after["login_root_id"] == gr._root(dirs["primary"])
