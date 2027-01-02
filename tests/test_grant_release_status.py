"""R7 revision tests: release expired-tombstone safety and status history independence."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest

import reservation_store as store
from test_reservation_gateway import (
    NOW,
    World,
    _assert_no_private,
)
from test_reservations import _root

SAFE_ROOT = "a" * 64


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    monkeypatch.setattr(store, "utcnow", lambda: NOW)
    try:
        yield w
    finally:
        w.close()


def _raw_row(path: Path, grant_id: str) -> sqlite3.Row:
    db = sqlite3.connect(str(path))
    try:
        db.row_factory = sqlite3.Row
        return db.execute("SELECT * FROM grants WHERE id = ?", (grant_id,)).fetchone()
    finally:
        db.close()


def _apply(
    path: Path,
    *,
    login_id: str = "reserve",
    root_id: str = SAFE_ROOT,
    scope_kind: str = "session",
    scope_id: str = "s-op",
    hours: float = 30,
    now: object = NOW,
) -> dict:
    return store.apply_grant(
        login_id=login_id,
        login_root_id=root_id,
        profile_id="default",
        scope_kind=scope_kind,
        scope_id=scope_id,
        hours=hours,
        granted_by_actor="uid:1000",
        granted_by_session=scope_id,
        now=now,
        path=path,
    )


def test_release_only_genuinely_active_before_expiry_tombstones_untouched(
    tmp_path: Path,
) -> None:
    p = tmp_path / "res.sqlite3"
    expired = _apply(p, scope_id="s-expired", hours=1)
    active_other = _apply(
        p, login_id="reserve-2", root_id="b" * 64, scope_id="s-other", hours=30
    )
    expiry = NOW + timedelta(hours=1)
    # At exact expiry: not released, expired row deactivated without revoked_at.
    assert store.release_grants(
        profile_id="default", scope_kind="session", scope_id="s-expired",
        now=expiry, path=p,
    ) == []
    row = _raw_row(p, expired["id"])
    assert row["active"] == 0
    assert row["revoked_at"] is None
    assert row["expires_at"] == expiry.timestamp()
    # Scope preserved: unrelated active grant untouched at same call time.
    other_row = _raw_row(p, active_other["id"])
    assert other_row["active"] == 1 and other_row["revoked_at"] is None
    assert [g["id"] for g in store.active_grants(now=expiry, path=p)] == [active_other["id"]]
    status = store.status(now=expiry, path=p)
    expired_row = next(g for g in status["grants"] if g["id"] == expired["id"])
    assert expired_row["state"] == "expired" and expired_row["revoked_at"] is None
    # Later release still does not revive/relabel the expired tombstone.
    later = expiry + timedelta(hours=2)
    assert store.release_grants(
        profile_id="default", scope_kind="session", scope_id="s-expired",
        now=later, path=p,
    ) == []
    row2 = _raw_row(p, expired["id"])
    assert row2["active"] == 0 and row2["revoked_at"] is None
    # Wrong profile/scope never releases the unrelated active grant.
    assert store.release_grants(
        profile_id="other", scope_kind="session", scope_id="s-other", now=later, path=p
    ) == []
    assert store.release_grants(
        profile_id="default", scope_kind="project", scope_id="s-other", now=later, path=p
    ) == []
    assert _raw_row(p, active_other["id"])["active"] == 1
    # Strictly before expiry releases the genuine active grant with revoked_at.
    before = NOW + timedelta(hours=29, minutes=59)
    released = store.release_grants(
        profile_id="default", scope_kind="session", scope_id="s-other",
        now=before, path=p,
    )
    assert [r["id"] for r in released] == [active_other["id"]]
    rel_row = _raw_row(p, active_other["id"])
    assert rel_row["active"] == 0 and rel_row["revoked_at"] == before.timestamp()


def test_release_lock_contention_maps_to_reservation_busy(tmp_path: Path) -> None:
    p = tmp_path / "locked.sqlite3"
    _apply(p, hours=30)
    raw = sqlite3.connect(str(p), timeout=0.0, isolation_level=None)
    try:
        raw.execute("BEGIN IMMEDIATE")
        with pytest.raises(store.ReservationBusy):
            store.release_grants(
                profile_id="default", scope_kind="session", scope_id="s-op",
                now=NOW, path=p,
            )
        raw.execute("ROLLBACK")
    finally:
        raw.close()


def test_status_active_independent_of_history_limit(tmp_path: Path) -> None:
    p = tmp_path / "history.sqlite3"
    old = _apply(p, hours=1000)
    for i in range(55):
        t = NOW + timedelta(seconds=i + 1)
        _apply(p, login_id=f"tomb{i}", root_id=f"{i:064x}",
               scope_id=f"tomb-s-{i}", hours=1, now=t)
        store.release_grants(
            profile_id="default", scope_kind="session", scope_id=f"tomb-s-{i}",
            now=t + timedelta(seconds=1), path=p,
        )
    now = NOW + timedelta(minutes=10)
    status = store.status(now=now, path=p, limit=50)
    assert [x["id"] for x in status["active"]] == [old["id"]]
    assert all(x["id"] != old["id"] for x in status["grants"])
    limited = store.status(now=now, path=p, limit=1)
    assert [x["id"] for x in limited["active"]] == [old["id"]]
    assert len(limited["grants"]) == 1


@pytest.mark.asyncio
async def test_gateway_command_status_and_release_survive_history_overflow(
    world, monkeypatch
) -> None:
    world.register_plugin(monkeypatch)
    session = world.create_local(world.actor(), "owner-overflow")
    sid = session.session_id
    p = store.store_path(world.hermes_home)
    old = store.apply_grant(
        login_id="reserve",
        login_root_id=_root(world.reserve_dir),
        profile_id="default",
        scope_kind="session",
        scope_id=sid,
        hours=1000,
        granted_by_actor="uid:1000",
        granted_by_session=sid,
        now=NOW,
        path=p,
    )
    for i in range(55):
        t = NOW + timedelta(seconds=i + 1)
        store.apply_grant(
            login_id=f"tomb{i}",
            login_root_id=f"{i:064x}",
            profile_id="default",
            scope_kind="session",
            scope_id=f"tomb-{i}",
            hours=1,
            granted_by_actor="uid:1000",
            granted_by_session=f"tomb-{i}",
            now=t,
            path=p,
        )
        store.release_grants(
            profile_id="default", scope_kind="session", scope_id=f"tomb-{i}",
            now=t + timedelta(seconds=1), path=p,
        )
    monkeypatch.setattr(store, "utcnow", lambda: NOW + timedelta(minutes=10))
    out = await world.command(sid, "status")
    assert "Recorded reservations for this target:" in out
    assert "Account: Reserve" in out and "Action: recorded" in out
    _assert_no_private(out, world, sid)
    released = await world.command(sid, "release")
    assert "Reservation released" in released and "Account: Reserve" in released
    assert "Action: released" in released
    _assert_no_private(released, world, sid)
    assert store.active_grants(now=NOW + timedelta(minutes=11), path=p) == []
    row = _raw_row(p, old["id"])
    assert row["active"] == 0 and row["revoked_at"] is not None
    after = await world.command(sid, "status")
    assert "No recorded reservation for this target." in after


@pytest.mark.asyncio
async def test_gateway_command_release_at_and_after_expiry_no_false_success(
    world, monkeypatch
) -> None:
    world.register_plugin(monkeypatch)
    session = world.create_local(world.actor(), "owner-expiry")
    sid = session.session_id
    out = await world.command(sid, "apply reserve 1")
    assert "Reservation recorded" in out
    p = store.store_path(world.hermes_home)
    grant_id = store.active_grants(now=NOW, path=p)[0]["id"]
    # Exact expiry via actual slash command: no release, no tombstone mutation.
    monkeypatch.setattr(store, "utcnow", lambda: NOW + timedelta(hours=1))
    released = await world.command(sid, "release")
    assert "Reservation released" not in released
    assert "No recorded reservation for this target." in released
    row = _raw_row(p, grant_id)
    assert row["active"] == 0 and row["revoked_at"] is None
    status = await world.command(sid, "status")
    assert "No recorded reservation for this target." in status
    # Later expiry also stays a no-op success and does not mutate revoked_at.
    monkeypatch.setattr(store, "utcnow", lambda: NOW + timedelta(hours=3))
    released2 = await world.command(sid, "release")
    assert "Reservation released" not in released2
    assert "No recorded reservation for this target." in released2
    row2 = _raw_row(p, grant_id)
    assert row2["active"] == 0 and row2["revoked_at"] is None
