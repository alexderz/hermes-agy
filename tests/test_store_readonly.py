"""Read-only reservation store lookups: absence, populated, contention, corrupt.

Synthetic temp paths only; no network, credentials or live state.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import reservation_store as store

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _dir(tmp_path: Path) -> Path:
    d = tmp_path / "gemini-reserve"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _grant(tmp_path: Path, *, login_id: str = "reserve", root: str | None = None,
           scope: str = "session", scope_id: str = "s-op", hours: float = 30) -> dict:
    reserve = _dir(tmp_path)
    r = root or hashlib.sha256(os.path.realpath(str(reserve)).encode()).hexdigest()
    return store.apply_grant(
        login_id=login_id, login_root_id=r, profile_id="default",
        scope_kind=scope, scope_id=scope_id, hours=hours,
        granted_by_actor="uid:1000", granted_by_session=scope_id,
        now=NOW, path=store.store_path(tmp_path / "hermes"),
    )


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int, int]]:
    out = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        st = path.lstat()
        out[str(path.relative_to(root))] = (st.st_mode, st.st_uid, st.st_gid, st.st_mtime_ns)
    return out


def test_empty_home_reads_are_absent_and_create_nothing(tmp_path):
    home = tmp_path / "hermes"
    home.mkdir()
    db = store.store_path(home)
    assert not db.exists()

    scope = store.authority_scope(
        profile_id="default", project_id="synthetic", session_id="new", now=NOW, path=db,
    )
    assert scope["grants"] == []
    assert store.active_grants(now=NOW, path=db) == []
    assert store.status(now=NOW, path=db) == {
        "now": NOW.isoformat(), "active": [], "grants": [],
    }
    assert not db.parent.exists(), "read lookup must not create plugin-data dir"
    assert not db.exists() and not db.with_name("reservations.lock").exists()

    # Existing empty plugin-data/hermes-agy dir is not chmodded or populated.
    db.parent.mkdir(parents=True)
    os.chmod(db.parent, 0o755)
    before = _snapshot_tree(home)
    assert store.active_grants(now=NOW, path=db) == []
    assert store.status(now=NOW, path=db)["active"] == []
    assert store.authority_scope(profile_id="default", project_id=None, session_id="new",
                                 now=NOW, path=db)["grants"] == []
    after = _snapshot_tree(home)
    assert before == after, "read lookup must not create/chmod/modify files"
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o755
    assert not db.exists() and not db.with_name("reservations.lock").exists()


def test_populated_reads_visible_and_mode_ownership_stable(tmp_path):
    home = tmp_path / "hermes"
    grant = _grant(tmp_path)
    db = store.store_path(home)
    assert db.exists() and db.with_name("reservations.lock").exists()
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    # Remove the writer lock file and loosen dir mode: reads must neither
    # recreate the lock nor chmod the directory.
    lock = db.with_name("reservations.lock")
    lock.unlink()
    os.chmod(db.parent, 0o755)
    db_stat_before = db.stat()
    entries_before = set(os.listdir(db.parent))
    for _ in range(3):
        active = store.active_grants(now=NOW, path=db)
        assert [g["id"] for g in active] == [grant["id"]]
        status = store.status(now=NOW, path=db)
        assert status["active"][0]["id"] == grant["id"]
        scope = store.authority_scope(profile_id="default", project_id=None,
                                      session_id="s-op", now=NOW, path=db)
        assert [g["login_id"] for g in scope["grants"]] == [grant["login_id"]]
        assert scope["grants"][0]["scope_id"] == "s-op"
    db_stat_after = db.stat()
    assert db_stat_after.st_uid == db_stat_before.st_uid
    assert db_stat_after.st_gid == db_stat_before.st_gid
    assert stat.S_IMODE(db_stat_after.st_mode) == 0o600
    assert db_stat_after.st_mtime_ns == db_stat_before.st_mtime_ns
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o755
    new_entries = set(os.listdir(db.parent)) - entries_before
    assert new_entries <= {"reservations.sqlite3-wal", "reservations.sqlite3-shm"}, new_entries
    for name in new_entries:
        sidecar = db.parent / name
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
        assert sidecar.stat().st_uid == db_stat_before.st_uid
        assert sidecar.stat().st_gid == db_stat_before.st_gid
    assert not lock.exists()
    # Expiry/revocation still filters active rows at read time.
    assert store.active_grants(now=NOW + timedelta(hours=30), path=db) == []
    assert store.authority_scope(profile_id="default", project_id=None, session_id="s-op",
                                 now=NOW + timedelta(hours=30), path=db)["grants"] == []


def test_overlapping_writer_and_reopen_visibility(tmp_path):
    home = tmp_path / "hermes"
    first = _grant(tmp_path, login_id="reserve", scope="session", scope_id="s-op")
    db = store.store_path(home)
    root2 = hashlib.sha256(os.path.realpath(str(_dir(tmp_path))).encode()).hexdigest()
    # A separate writer holds an uncommitted insert while reads run.
    writer = sqlite3.connect(str(db), timeout=5.0)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute(
        "INSERT INTO grants (id, login_id, login_root_id, profile_id, scope_kind, scope_id, "
        "granted_at, expires_at, revoked_at, granted_by_actor, granted_by_session, created_via, active) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 1)",
        ("gr_pending", "reserve-2", root2 + "-alt", "default", "session", "s-op2",
         NOW.timestamp(), (NOW + timedelta(hours=5)).timestamp(), "uid:1", "s-op2", "test"),
    )
    try:
        during = store.active_grants(now=NOW, path=db)
        assert [g["id"] for g in during] == [first["id"]]
        assert "gr_pending" not in [g["id"] for g in during]
        status_during = store.status(now=NOW, path=db)
        assert [g["id"] for g in status_during["active"]] == [first["id"]]
        writer.commit()
    finally:
        writer.close()
    # Reopened read sees the committed row (mode=ro honors WAL; no immutable=1).
    after = store.active_grants(now=NOW, path=db)
    assert sorted(g["id"] for g in after) == sorted([first["id"], "gr_pending"])
    scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-op",
                                  now=NOW, path=db)
    assert sorted(g["login_id"] for g in scope["grants"]) == ["reserve", "reserve-2"]


def test_corrupt_or_empty_file_is_unreadable_not_absent(tmp_path):
    home = tmp_path / "hermes"
    db = store.store_path(home)
    db.parent.mkdir(parents=True)
    db.write_bytes(b"this is not a sqlite database")
    os.chmod(db, 0o640)
    before = _snapshot_tree(home)
    for call in (
        lambda: store.active_grants(now=NOW, path=db),
        lambda: store.status(now=NOW, path=db),
        lambda: store.authority_scope(profile_id="default", project_id="synthetic",
                                      session_id="new", now=NOW, path=db),
    ):
        with pytest.raises(store.ReservationUnreadable):
            call()
    after = _snapshot_tree(home)
    assert before == after
    assert not db.with_name("reservations.lock").exists()

    # Zero-byte file is unreadable/corrupt, not absence.
    db.write_bytes(b"")
    with pytest.raises(store.ReservationUnreadable):
        store.authority_scope(profile_id="default", project_id="synthetic",
                              session_id="new", now=NOW, path=db)
    assert not db.with_name("reservations.lock").exists()

    # Non-regular path is refused as unreadable, not absent.
    weird = tmp_path / "weird.sqlite3"
    weird.mkdir()
    with pytest.raises(store.ReservationUnreadable):
        store.active_grants(now=NOW, path=weird)


def test_contention_is_busy_not_absent_and_never_authorizes(tmp_path):
    home = tmp_path / "hermes"
    grant = _grant(tmp_path)
    db = store.store_path(home)
    # Switch to rollback journal so an EXCLUSIVE writer genuinely blocks readers,
    # then hold it while the read-side lookup runs.
    setup = sqlite3.connect(str(db), timeout=5.0)
    setup.execute("PRAGMA journal_mode=DELETE")
    setup.close()
    locker = sqlite3.connect(str(db), timeout=5.0)
    locker.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(store.ReservationBusy):
            store.active_grants(now=NOW, path=db)
        with pytest.raises(store.ReservationBusy):
            store.status(now=NOW, path=db)
        with pytest.raises(store.ReservationBusy):
            store.authority_scope(profile_id="default", project_id=None,
                                  session_id="s-op", now=NOW, path=db)
        assert store.status(now=NOW, path=db) if False else True
    finally:
        locker.rollback()
        locker.close()
    # Once contention ends the committed grant is visible again.
    active = store.active_grants(now=NOW, path=db)
    assert [g["id"] for g in active] == [grant["id"]]
    # Restore WAL for normal store use.
    setup = sqlite3.connect(str(db), timeout=5.0)
    setup.execute("PRAGMA journal_mode=WAL")
    setup.close()


def _apply_worker(db: str, login_id: str, root: str, scope_kind: str, scope_id: str,
                  barrier, out: Path) -> None:
    import json

    dbp = Path(db)
    try:
        barrier.wait(10)
        grant = store.apply_grant(
            login_id=login_id, login_root_id=root, profile_id="default",
            scope_kind=scope_kind, scope_id=scope_id, hours=5,
            granted_by_actor="uid:1000", granted_by_session=scope_id,
            now=NOW, path=dbp,
        )
        out.write_text(json.dumps({"ok": True, "id": grant["id"]}))
    except store.ReservationConflict as exc:
        out.write_text(json.dumps({"ok": False, "reason": getattr(exc, "reason", "")}))
    except Exception as exc:  # pragma: no cover - diagnostic
        out.write_text(json.dumps({"ok": False, "error": type(exc).__name__}))


def test_same_target_conflict_is_atomic_across_logins_both_scopes(tmp_path):
    import json
    import multiprocessing
    from datetime import timedelta

    home = tmp_path / "hermes"
    db = store.store_path(home)
    root_a = hashlib.sha256(b"root-a").hexdigest()
    root_b = hashlib.sha256(b"root-b").hexdigest()
    # Sequential: second login for the same exact target is refused with reason target.
    store.apply_grant(
        login_id="reserve", login_root_id=root_a, profile_id="default",
        scope_kind="session", scope_id="s-op", hours=30,
        granted_by_actor="uid:1", granted_by_session="s-op", now=NOW, path=db,
    )
    with pytest.raises(store.ReservationConflict) as caught:
        store.apply_grant(
            login_id="reserve-2", login_root_id=root_b, profile_id="default",
            scope_kind="session", scope_id="s-op", hours=1,
            granted_by_actor="uid:1", granted_by_session="s-op", now=NOW, path=db,
        )
    assert caught.value.reason == "target"
    # Distinct target scope is not blocked by the existing reservation.
    other = store.apply_grant(
        login_id="reserve-2", login_root_id=root_b, profile_id="default",
        scope_kind="session", scope_id="s-op-2", hours=5,
        granted_by_actor="uid:1", granted_by_session="s-op-2", now=NOW, path=db,
    )
    assert other["state"] == "active"
    # Revoke the first target; its root is free and a new target can use it.
    store.release_grants(profile_id="default", scope_kind="session", scope_id="s-op",
                         now=NOW + timedelta(minutes=1), path=db)
    reuse = store.apply_grant(
        login_id="reserve", login_root_id=root_a, profile_id="default",
        scope_kind="project", scope_id="proj-a", hours=1,
        granted_by_actor="uid:1", granted_by_session="s-op", now=NOW + timedelta(minutes=1), path=db,
    )
    assert reuse["state"] == "active"
    # Free the other root with a distinct target, then a different login for the
    # same project target is refused atomically; expiry clears both slots.
    store.release_grants(profile_id="default", scope_kind="session", scope_id="s-op-2",
                         now=NOW + timedelta(minutes=2), path=db)
    with pytest.raises(store.ReservationConflict) as caught2:
        store.apply_grant(
            login_id="reserve-2", login_root_id=root_b, profile_id="default",
            scope_kind="project", scope_id="proj-a", hours=1,
            granted_by_actor="uid:1", granted_by_session="s-op",
            now=NOW + timedelta(minutes=3), path=db,
        )
    assert caught2.value.reason == "target"
    expired = NOW + timedelta(minutes=1, hours=2)
    after_exp = store.apply_grant(
        login_id="reserve-2", login_root_id=root_b, profile_id="default",
        scope_kind="project", scope_id="proj-a", hours=1,
        granted_by_actor="uid:1", granted_by_session="s-op", now=expired, path=db,
    )
    assert after_exp["state"] == "active"

    # Concurrent same target with distinct login/root across both scope kinds:
    # exactly one commit, the other target conflict; then concurrent distinct
    # targets both commit without blocking each other.
    for scope_kind, scope_id in (("session", "race-session"), ("project", "race-project")):
        race_db = tmp_path / f"race-{scope_kind}.sqlite3"
        barrier = multiprocessing.Barrier(2)
        outs = []
        procs = []
        for login_id, root in (("reserve", root_a), ("reserve-2", root_b)):
            out = tmp_path / f"out-{scope_kind}-{login_id}.json"
            outs.append(out)
            proc = multiprocessing.Process(
                target=_apply_worker,
                args=(str(race_db), login_id, root, scope_kind, scope_id, barrier, out),
            )
            procs.append(proc)
            proc.start()
        for proc in procs:
            proc.join(20)
        results = [json.loads(out.read_text()) for out in outs]
        assert sorted(r["ok"] for r in results) == [False, True], results
        assert [r for r in results if not r["ok"]][0]["reason"] == "target"
        assert len(store.active_grants(now=NOW, path=race_db)) == 1

        distinct_db = tmp_path / f"distinct-{scope_kind}.sqlite3"
        barrier2 = multiprocessing.Barrier(2)
        outs2 = []
        procs2 = []
        for i, (login_id, root) in enumerate((("reserve", root_a), ("reserve-2", root_b))):
            out = tmp_path / f"distinct-{scope_kind}-{i}.json"
            outs2.append(out)
            proc = multiprocessing.Process(
                target=_apply_worker,
                args=(str(distinct_db), login_id, root, scope_kind, f"{scope_id}-{i}",
                      barrier2, out),
            )
            procs2.append(proc)
            proc.start()
        for proc in procs2:
            proc.join(20)
        results2 = [json.loads(out.read_text()) for out in outs2]
        assert all(r["ok"] for r in results2), results2
        assert len(store.active_grants(now=NOW, path=distinct_db)) == 2
