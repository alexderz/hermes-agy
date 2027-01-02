"""Cold detached fork parent-store read failures and corrupt bindings fail closed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import session_proc
from fakes_proc import Agent, MemoryStore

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


class RaisingStore:
    """Shared parent store whose binding reader raises."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.values: dict[tuple[str, str], Any] = {}

    def get_model_config_value(self, session_id: str, key: str) -> Any:
        self.calls.append(("get", session_id, key))
        raise OSError("parent store unreadable")

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        self.calls.append(("patch", session_id, patch))
        raise AssertionError("parent store must not be written")


class CountingStore(MemoryStore):
    pass


def _detached_fork(world: Any) -> Agent:
    fork = Agent(
        session_id=world.agent.session_id, platform="cli", model="gemini-4-neon",
    )
    fork.session_db = world.agent.session_db
    fork._persist_disabled = True
    assert not hasattr(fork, "_inherited_model_config")
    return fork


def test_unreadable_parent_store_refuses_default_client(monkeypatch, tmp_path: Path, clock: Any) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="unreadable-parent",
                            exhausted=set())
    oc._remove_accounts(world)
    store = RaisingStore()
    world.agent.session_db = store
    fork = _detached_fork(world)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable) as caught:
        session_proc.ensure(fork, model="gemini-4-neon")
    assert caught.value.reason == "unknown"
    assert "could not be read" in str(caught.value)
    assert world.spawns() == 0
    assert store.values == {}
    assert all(call[0] == "get" for call in store.calls)
    assert store.calls, "parent identity lookup must have attempted a read"


@pytest.mark.parametrize(
    "corrupt_value",
    [
        "not-a-json-binding",
        ["unexpected", "shape"],
        {"login_history_crossed": "malformed"},
    ],
)
def test_corrupt_parent_binding_refuses_default_client(
    monkeypatch, tmp_path: Path, clock: Any, corrupt_value: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="corrupt-parent",
                            exhausted=set())
    oc._remove_accounts(world)
    store = CountingStore()
    store.values[("sess-cold", _BINDING_KEY)] = corrupt_value
    world.agent.session_db = store
    fork = _detached_fork(world)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(fork, model="gemini-4-neon")
    assert world.spawns() == 0
    assert store.values[("sess-cold", _BINDING_KEY)] == corrupt_value
    assert all(call[0] == "get" for call in store.calls)


def test_true_absent_parent_store_still_keeps_legacy_default_without_writes(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="absent-parent",
                            exhausted=set())
    oc._remove_accounts(world)
    store = CountingStore()
    world.agent.session_db = store
    fork = _detached_fork(world)
    world.write(cold._fake_config(session_id="acp-default-legacy", reply="legacy"))
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert cold._gemini_dir(cold._argv(world)) is None
    assert all(call[0] == "get" for call in store.calls)
    assert store.values == {}


@pytest.mark.parametrize("store_cls", [RaisingStore, CountingStore])
def test_explicit_empty_snapshot_legacy_default_never_reads_shared_store(
    monkeypatch, tmp_path: Path, clock: Any, store_cls: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="empty-snapshot-store",
                            exhausted=set())
    oc._remove_accounts(world)
    store = store_cls()
    if isinstance(store, CountingStore):
        store.values[("sess-empty", _BINDING_KEY)] = "not-a-json-binding"
    world.agent.session_db = store
    fork = Agent(session_id="sess-empty", platform="cli", model="gemini-4-neon")
    fork.session_db = store
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    world.write(cold._fake_config(session_id="acp-empty-legacy", reply="legacy"))
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "default"
    assert cold._gemini_dir(cold._argv(world)) is None
    assert store.calls == []


def _start_live_parent(world: Any, *, reply: str = "parent reply") -> Any:
    world.write(cold._fake_config(session_id="acp-live-parent", reply=reply))
    result = cold._run(world, world.agent, [], "start parent", [])
    assert result["completed"] is True
    return result


@pytest.mark.parametrize("store_cls", [RaisingStore, CountingStore])
def test_explicit_empty_snapshot_configured_accounts_never_reads_shared_store(
    monkeypatch, tmp_path: Path, clock: Any, store_cls: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="empty-configured",
                            exhausted=set())
    store = store_cls()
    if isinstance(store, CountingStore):
        store.values[("sess-empty", _BINDING_KEY)] = "not-a-json-binding"
    world.agent.session_db = store
    fork = Agent(session_id="sess-empty", platform="cli", model="gemini-4-neon")
    fork.session_db = store
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    world.write(cold._fake_config(session_id="acp-empty-configured", reply="ok"))
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "primary"
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert store.calls == []


@pytest.mark.parametrize("store_cls", [RaisingStore, CountingStore])
def test_warm_parent_unreadable_or_corrupt_store_refuses_instead_of_default(
    monkeypatch, tmp_path: Path, clock: Any, store_cls: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="warm-unreadable",
                            exhausted=set())
    oc._remove_accounts(world)
    _start_live_parent(world)
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None
    store = store_cls()
    if isinstance(store, CountingStore):
        store.values[("sess-cold", _BINDING_KEY)] = "not-a-json-binding"
    world.agent.session_db = store
    fork = _detached_fork(world)
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable) as caught:
        session_proc.ensure(fork, model="gemini-4-neon")
    assert caught.value.reason == "unknown"
    assert world.spawns() == spawns_before
    assert all(call[0] == "get" for call in store.calls)
    assert store.calls


def test_warm_parent_readable_stored_restriction_still_merges(monkeypatch, tmp_path: Path, clock: Any) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="warm-restricted",
                            exhausted=set())
    oc._remove_accounts(world)
    _start_live_parent(world)
    store = CountingStore()
    store.values[("sess-cold", _BINDING_KEY)] = {"login_history_crossed": True}
    world.agent.session_db = store
    fork = _detached_fork(world)
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(fork, model="gemini-4-neon")
    assert world.spawns() == spawns_before
    assert all(call[0] == "get" for call in store.calls)


def test_explicit_empty_snapshot_retains_live_restricted_history_protection_without_store_read(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="empty-live-restricted",
                            exhausted=set())
    binding = {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": True,
    }
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    _start_live_parent(world)
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None and proc.history_restricted is True
    store = RaisingStore()
    world.agent.session_db = store
    oc._remove_accounts(world)
    fork = Agent(session_id="sess-cold", platform="cli", model="gemini-4-neon")
    fork.session_db = store
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(fork, model="gemini-4-neon")
    assert world.spawns() == spawns_before
    assert store.calls == []


def test_explicit_empty_snapshot_retains_live_identity_pin_without_store_read(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="empty-live-pin",
                            exhausted=set())
    _start_live_parent(world)
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None and proc.login_pin is not None
    store = RaisingStore()
    world.agent.session_db = store
    fork = Agent(session_id="sess-cold", platform="cli", model="gemini-4-neon")
    fork.session_db = store
    fork._persist_disabled = True
    fork._inherited_model_config = {}
    world.write(cold._fake_config(session_id="acp-empty-live-pin", reply="ok"))
    created = session_proc.ensure(fork, model="gemini-4-neon")
    assert created.is_new_session is True
    assert created.proc.login_id == "primary"
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert store.calls == []
