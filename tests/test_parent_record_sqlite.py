"""Real SQLite parent-record corruption must fail closed for detached forks."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import session_proc
from fakes_proc import Agent

import test_cold_login_isolation as cold
import test_grant_runtime as gr
import test_override_clear as oc

_BINDING_KEY = "hermes_agy_acp"
_CORRUPT = "{not valid json"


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


def _sqlite_home(tmp_path: Path, *, row_id: str | None = None,
                 model_config: dict | None = None, corrupt: bool = False) -> Path:
    from persistence_assembly import open_persistence, profile_scope
    from persistence.conversation.sessions import NewSession

    home = tmp_path / "real-sqlite-home"
    home.mkdir(parents=True, exist_ok=True)
    handle = open_persistence(profile_scope(home=home), eager=True)
    try:
        if row_id is not None:
            handle.sessions.create(NewSession(
                session_id=row_id, source="cli", model="gemini-4-neon",
                model_config=model_config or {},
            ))
    finally:
        handle.close()
    db_path = home / "state.db"
    assert db_path.exists()
    if corrupt and row_id is not None:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("UPDATE sessions SET model_config = ? WHERE id = ?", (_CORRUPT, row_id))
            conn.commit()
        finally:
            conn.close()
    return home


class _CountingProxy:
    def __init__(self, target: Any) -> None:
        self.target = target
        self.calls: list[tuple] = []

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.target, name)
        if name in {
            "get", "get_session", "get_model_config_value",
            "get_session_model_config_value",
        } and callable(attr):
            def wrapped(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                return attr(*args, **kwargs)
            return wrapped
        if name in {"patch_model_config", "patch_session_model_config"}:
            def forbidden(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                raise AssertionError("parent store must not be written")
            return forbidden
        return attr


@contextmanager
def _real_store(kind: str, home: Path, *, proxy: bool = False):
    if kind == "repository":
        from persistence_assembly import open_persistence_reader

        with open_persistence_reader(home) as reader:
            store = reader.sessions
            yield _CountingProxy(store) if proxy else store
    elif kind == "session_db":
        from hermes_state import SessionDB

        db = SessionDB(db_path=home / "state.db", read_only=True)
        try:
            yield _CountingProxy(db) if proxy else db
        finally:
            db.close()
    else:  # pragma: no cover
        raise AssertionError(kind)


def _detached(sid: str, store: Any, *, empty_snapshot: bool = False) -> Agent:
    fork = Agent(session_id=sid, platform="cli", model="gemini-4-neon")
    fork._persist_disabled = True
    fork.session_db = store
    if empty_snapshot:
        fork._inherited_model_config = {}
    else:
        assert not hasattr(fork, "_inherited_model_config")
    return fork


def _raw_model_config(home: Path, sid: str) -> str | None:
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        row = conn.execute("SELECT model_config FROM sessions WHERE id = ?", (sid,)).fetchone()
        return None if row is None else row[0]
    finally:
        conn.close()


def _row_count(home: Path) -> int:
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        return conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    finally:
        conn.close()


def _start_live_parent(world: Any, *, reply: str = "parent reply") -> None:
    world.write(cold._fake_config(session_id="acp-live-parent", reply=reply))
    result = cold._run(world, world.agent, [], "start parent", [])
    assert result["completed"] is True


@pytest.mark.parametrize("kind", ["repository", "session_db"])
@pytest.mark.parametrize("accounts", ["removed", "available"])
def test_cold_detached_real_sqlite_corrupt_refuses_before_startup(
    monkeypatch, tmp_path: Path, clock: Any, kind: str, accounts: str
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=f"cold-corrupt-{kind}-{accounts}",
                            exhausted=set())
    if accounts == "removed":
        oc._remove_accounts(world)
    home = _sqlite_home(tmp_path, row_id="parent-corrupt",
                        model_config={_BINDING_KEY: {"login_history_crossed": True}},
                        corrupt=True)
    with _real_store(kind, home) as store:
        fork = _detached("parent-corrupt", store)
        spawns_before = world.spawns()
        world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
        with pytest.raises(session_proc.LoginUnavailable) as caught:
            session_proc.ensure(fork, model="gemini-4-neon")
        assert caught.value.reason == "unknown"
        assert "could not be read" in str(caught.value)
        assert world.spawns() == spawns_before == 0
        assert _raw_model_config(home, "parent-corrupt") == _CORRUPT


@pytest.mark.parametrize("kind", ["repository", "session_db"])
@pytest.mark.parametrize("accounts", ["removed", "available"])
def test_warm_detached_real_sqlite_corrupt_refuses_before_startup(
    monkeypatch, tmp_path: Path, clock: Any, kind: str, accounts: str
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=f"warm-corrupt-{kind}-{accounts}",
                            exhausted=set())
    oc._remove_accounts(world)
    _start_live_parent(world)
    if accounts == "available":
        gr._write_config(world, dirs)
    home = _sqlite_home(tmp_path, row_id="sess-cold",
                        model_config={_BINDING_KEY: {"login_history_crossed": True}},
                        corrupt=True)
    with _real_store(kind, home) as store:
        world.agent.session_db = store
        fork = _detached("sess-cold", store)
        spawns_before = world.spawns()
        world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
        with pytest.raises(session_proc.LoginUnavailable) as caught:
            session_proc.ensure(fork, model="gemini-4-neon")
        assert caught.value.reason == "unknown"
        assert world.spawns() == spawns_before
        assert _raw_model_config(home, "sess-cold") == _CORRUPT


@pytest.mark.parametrize("kind", ["repository", "session_db"])
@pytest.mark.parametrize("accounts", ["removed", "available"])
def test_real_sqlite_absent_parent_row_keeps_legacy_and_primary_controls(
    monkeypatch, tmp_path: Path, clock: Any, kind: str, accounts: str
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=f"absent-{kind}-{accounts}",
                            exhausted=set())
    if accounts == "removed":
        oc._remove_accounts(world)
    home = _sqlite_home(tmp_path, row_id="other-session")
    other_before = _raw_model_config(home, "other-session")
    with _real_store(kind, home) as store:
        fork = _detached("parent-missing", store)
        world.write(cold._fake_config(session_id="acp-legacy-ok", reply="ok"))
        created = session_proc.ensure(fork, model="gemini-4-neon")
        assert created.is_new_session is True
        if accounts == "removed":
            assert created.proc.login_id == "default"
            assert cold._gemini_dir(cold._argv(world)) is None
        else:
            assert created.proc.login_id == "primary"
            assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
        assert _row_count(home) == 1
        assert _raw_model_config(home, "other-session") == other_before


@pytest.mark.parametrize("kind", ["repository", "session_db"])
def test_real_sqlite_valid_restricted_parent_binding_still_refuses(
    monkeypatch, tmp_path: Path, clock: Any, kind: str
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=f"valid-restricted-{kind}",
                            exhausted=set())
    oc._remove_accounts(world)
    home = _sqlite_home(tmp_path, row_id="parent-restricted",
                        model_config={_BINDING_KEY: {"login_history_crossed": True}})
    with _real_store(kind, home) as store:
        fork = _detached("parent-restricted", store)
        spawns_before = world.spawns()
        world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
        with pytest.raises(session_proc.LoginUnavailable) as caught:
            session_proc.ensure(fork, model="gemini-4-neon")
        assert caught.value.reason == "missing"
        assert world.spawns() == spawns_before == 0


@pytest.mark.parametrize("kind", ["repository", "session_db"])
def test_explicit_empty_snapshot_real_sqlite_has_zero_store_access(
    monkeypatch, tmp_path: Path, clock: Any, kind: str
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=f"empty-real-{kind}",
                            exhausted=set())
    home = _sqlite_home(tmp_path, row_id="parent-corrupt",
                        model_config={_BINDING_KEY: {"login_history_crossed": True}},
                        corrupt=True)
    with _real_store(kind, home, proxy=True) as store:
        fork = _detached("parent-corrupt", store, empty_snapshot=True)
        world.write(cold._fake_config(session_id="acp-empty-ok", reply="ok"))
        created = session_proc.ensure(fork, model="gemini-4-neon")
        assert created.is_new_session is True
        assert created.proc.login_id == "primary"
        assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
        assert store.calls == []
        assert _raw_model_config(home, "parent-corrupt") == _CORRUPT


@pytest.mark.parametrize("accounts", ["removed", "available"])
def test_warm_review_inherited_error_refuses_before_live_binding_and_no_store_read(
    monkeypatch, tmp_path: Path, clock: Any, accounts: str
) -> None:
    world, _dirs = gr._setup(
        monkeypatch, tmp_path, clock, name=f"warm-review-{accounts}", exhausted=set(),
    )
    if accounts == "removed":
        oc._remove_accounts(world)
    _start_live_parent(world)
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None
    live_binding = session_proc._proc_binding_dict(proc)
    home = _sqlite_home(
        tmp_path, row_id="parent-corrupt",
        model_config={_BINDING_KEY: {"login_history_crossed": True}}, corrupt=True,
    )
    with _real_store("repository", home, proxy=True) as store:
        review = Agent(
            session_id="parent-corrupt", platform="cli", model="gemini-4-neon",
        )
        review.session_db = store
        review._persist_disabled = True
        review._inherited_model_config_error = True
        with pytest.raises(session_proc.LoginUnavailable) as caught:
            session_proc._session_identity_binding(
                review, review_attempt=True, review_parent_binding=live_binding,
                cand=None, configured=accounts == "available",
            )
        assert caught.value.reason == "unknown"
        assert "could not be read" in str(caught.value)
        assert store.calls == [], "early inherited-error refusal must not re-read storage"

        # Explicit empty snapshot (no error flag) still follows the live parent binding.
        empty = Agent(
            session_id="parent-corrupt", platform="cli", model="gemini-4-neon",
        )
        empty.session_db = store
        empty._persist_disabled = True
        empty._inherited_model_config = {}
        got = session_proc._session_identity_binding(
            empty, review_attempt=True, review_parent_binding=dict(live_binding),
            cand=None, configured=accounts == "available",
        )
        assert got == live_binding
        assert store.calls == []
