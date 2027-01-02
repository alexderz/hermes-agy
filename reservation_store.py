"""Profile-local explicit timed reservation store for Antigravity reserve logins.

This is a small, standalone plugin-owned store (standard library only). It does
not decide who may apply a grant, does not read host databases, and does not
touch credentials. The direct-operator command (``reservation_command.py``)
supplies a trusted scope and actor; the runtime supplies the session's trusted
profile/project/session identity on every turn.

Storage discipline: ``<HERMES_HOME>/plugin-data/hermes-agy/reservations.sqlite3``
with directory 0700 and database/lock 0600, WAL (falling back to DELETE when WAL
is unavailable), one ``flock`` per operation and ``BEGIN IMMEDIATE`` for every
write. A partial unique index enforces at most one active grant per reserve
login, so concurrent grants cannot both commit.

Grants are fixed from the moment they are applied (``granted_at + hours``);
expiry is evaluated against the caller's clock at use time, never by a timer.
Rows are retained after expiry/revocation as tombstones; only active,
unrevoked, unexpired rows are effective and exposed in ``authority_scope``.

The ``authority_scope`` mapping matches the immutable selector consumer
(``owner-trial/agy/login_accounts.py``):
``{"profile_id", "session_id", "project_id", "grants": [...]}`` where each
grant carries ``login_id``, ``login_root_id``, ``profile_id``, ``scope_kind``
(project|session), ``scope_id``, ISO ``granted_at``/``expires_at``, and
``revoked_at`` (None while active). All currently effective grants are
included so an exclusive reservation blocks foreign owners as well as the
granted scope.
"""

from __future__ import annotations

import fcntl
import math
import os
import re
import sqlite3
import stat
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Mapping

PLUGIN_DATA_NAME = "hermes-agy"
DB_FILENAME = "reservations.sqlite3"
LOCK_FILENAME = "reservations.lock"
DB_LABEL = f"plugin-data/{PLUGIN_DATA_NAME}/{DB_FILENAME}"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_UMASK_LOCK = threading.RLock()


class ReservationError(RuntimeError):
    """Base error for reservation operations."""


class ReservationInvalid(ReservationError):
    """A field or duration failed validation."""


class ReservationConflict(ReservationError):
    """A conflicting active grant owns the login/root or the exact target scope."""

    def __init__(self, message: str = "reservation_conflict", *, reason: str = "account") -> None:
        super().__init__(message)
        self.reason = reason


class ReservationBusy(ReservationError):
    """Another writer holds the store lease or a SQLite lock."""


class ReservationUnreadable(ReservationError):
    """The reservation store exists but cannot be read (corrupt/unreadable)."""


def utcnow() -> datetime:
    return datetime.now(UTC)


def _coerce_now(value: datetime | None) -> datetime:
    if value is None:
        return utcnow()
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _iso(value: float) -> str:
    return datetime.fromtimestamp(value, UTC).isoformat()


def _clean_id(value: Any, name: str, *, optional: bool = False) -> str:
    if value is None and optional:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise ReservationInvalid(f"{name} must be a non-empty string")
    text = value.strip()
    if not _SAFE_ID_RE.fullmatch(text):
        raise ReservationInvalid(f"{name} is not a safe identifier")
    return text


def _positive_hours(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReservationInvalid("hours must be a number")
    hours = float(value)
    if not math.isfinite(hours) or hours <= 0:
        raise ReservationInvalid("hours must be a positive finite number")
    return hours


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:
        raw = os.environ.get("HERMES_HOME") or ""
        return Path(raw) if raw else Path(os.path.expanduser("~")) / ".hermes"


def store_path(home: Path | str | None = None) -> Path:
    base = Path(home) if home is not None else _hermes_home()
    return base / "plugin-data" / PLUGIN_DATA_NAME / DB_FILENAME


def _no_follow_flags(extra: int) -> int:
    return extra | getattr(os, "O_NOFOLLOW", 0)


@contextmanager
def _private_umask() -> Iterator[None]:
    with _UMASK_LOCK:
        old = os.umask(0o077)
        try:
            yield
        finally:
            os.umask(old)


def _ensure_private_dir(path: Path) -> None:
    if path.is_symlink():
        raise ReservationInvalid("store directory must not be a symlink")
    try:
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise ReservationBusy(f"store directory unavailable: {type(exc).__name__}") from exc
    if path.is_symlink() or not path.is_dir():
        raise ReservationInvalid("store directory must be a real directory")
    try:
        os.chmod(path, 0o700)
    except OSError as exc:
        raise ReservationBusy(f"store directory not writable: {type(exc).__name__}") from exc


def _open_lock_file(path: Path) -> int:
    flags = _no_follow_flags(os.O_CREAT | os.O_RDWR)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise ReservationBusy(f"store lock unavailable: {type(exc).__name__}") from exc
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        pass
    return fd


@contextmanager
def _lock(lock_path: Path, *, blocking: bool = True) -> Iterator[None]:
    fd = _open_lock_file(lock_path)
    try:
        operation = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, operation)
        except BlockingIOError as exc:
            raise ReservationBusy("another writer holds the reservation store") from exc
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


def _connect(db_path: Path) -> sqlite3.Connection:
    with _private_umask():
        db = sqlite3.connect(str(db_path), timeout=0.0, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        os.chmod(db_path, 0o600)
    except OSError:
        pass
    try:
        db.execute("PRAGMA journal_mode=WAL")
    except sqlite3.Error:
        try:
            db.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.Error:
            pass
    db.execute("PRAGMA busy_timeout=0")
    db.execute(
        "CREATE TABLE IF NOT EXISTS grants ("
        "id TEXT PRIMARY KEY, "
        "login_id TEXT NOT NULL, "
        "login_root_id TEXT NOT NULL, "
        "profile_id TEXT NOT NULL, "
        "scope_kind TEXT NOT NULL CHECK (scope_kind IN ('project', 'session')), "
        "scope_id TEXT NOT NULL, "
        "granted_at REAL NOT NULL, "
        "expires_at REAL NOT NULL, "
        "revoked_at REAL, "
        "granted_by_actor TEXT NOT NULL, "
        "granted_by_session TEXT NOT NULL, "
        "created_via TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 1)"
    )
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS one_active_grant_per_login "
        "ON grants(login_id) WHERE active = 1"
    )
    # A renamed login (new login_id) pointing at the same physical gemini_dir
    # has the same login_root_id; the root slot is enforced independently.
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS one_active_grant_per_root "
        "ON grants(login_root_id) WHERE active = 1"
    )
    # At most one active grant per exact target scope (profile + kind + id),
    # across all login accounts: no ambiguous same-target reservations.
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS one_active_grant_per_target "
        "ON grants(profile_id, scope_kind, scope_id) WHERE active = 1"
    )
    return db


@contextmanager
def _write_store(
    path: Path | str | None,
    home: Path | str | None,
    *,
    blocking: bool = True,
) -> Iterator[sqlite3.Connection]:
    """Writer path: create dir/lock/db/schema, take the exclusive flock."""
    db_path = Path(path) if path is not None else store_path(home)
    lock_path = db_path.with_name(LOCK_FILENAME)
    _ensure_private_dir(db_path.parent)
    with _lock(lock_path, blocking=blocking):
        with _private_umask():
            db = _connect(db_path)
        try:
            yield db
        finally:
            db.close()


def _read_grants(
    path: Path | str | None,
    home: Path | str | None,
    query: str,
    params: tuple[Any, ...],
) -> list[sqlite3.Row]:
    """Read committed rows without creating, chmodding, locking or initializing.

    A genuinely missing store (or a database with no grants table) is absence
    and returns no rows. Any other SQLite failure is distinct: a busy/locked
    database raises :class:`ReservationBusy`; corrupt/unreadable state raises
    :class:`ReservationUnreadable`. Uses ``mode=ro`` (never ``immutable=1``)
    so committed WAL rows are visible while writers overlap.
    """
    db_path = Path(path) if path is not None else store_path(home)
    try:
        info = os.lstat(db_path)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise ReservationUnreadable("reservation store is unreadable") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ReservationUnreadable("reservation store is not a regular file")
    if info.st_size == 0:
        raise ReservationUnreadable("reservation store is empty or corrupt")
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        with _private_umask():
            db = sqlite3.connect(uri, uri=True, timeout=0.0, isolation_level=None)
    except sqlite3.Error as exc:
        message = str(exc).lower()
        if "locked" in message or "busy" in message:
            raise ReservationBusy("reservation store is locked by a writer") from exc
        raise ReservationUnreadable("reservation store is unreadable") from exc
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='grants'"
        ).fetchone()
        if table is None:
            return []
        return db.execute(query, params).fetchall()
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if "locked" in message or "busy" in message:
            raise ReservationBusy("reservation store is locked by a writer") from exc
        raise ReservationUnreadable("reservation store is unreadable") from exc
    except sqlite3.DatabaseError as exc:
        raise ReservationUnreadable("reservation store is unreadable") from exc
    finally:
        db.close()


def _grant_dict(row: Mapping[str, Any], now_epoch: float) -> dict[str, Any]:
    revoked = row["revoked_at"]
    expires = float(row["expires_at"])
    if revoked is not None:
        state = "revoked"
    elif expires <= now_epoch:
        state = "expired"
    else:
        state = "active"
    return {
        "id": str(row["id"]),
        "login_id": str(row["login_id"]),
        "login_root_id": str(row["login_root_id"]),
        "profile_id": str(row["profile_id"]),
        "scope_kind": str(row["scope_kind"]),
        "scope_id": str(row["scope_id"]),
        "granted_at": _iso(float(row["granted_at"])),
        "expires_at": _iso(expires),
        "revoked_at": None if revoked is None else _iso(float(revoked)),
        "granted_by_actor": str(row["granted_by_actor"]),
        "granted_by_session": str(row["granted_by_session"]),
        "created_via": str(row["created_via"]),
        "state": state,
    }


def apply_grant(
    *,
    login_id: str,
    login_root_id: str,
    profile_id: str,
    scope_kind: str,
    scope_id: str,
    hours: Any,
    granted_by_actor: str,
    granted_by_session: str,
    created_via: str = "direct-operator-command",
    now: datetime | None = None,
    path: Path | str | None = None,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Create one fixed-expiry grant; refuse a conflicting active grant for the login."""
    login = _clean_id(login_id, "login_id")
    root = _clean_id(login_root_id, "login_root_id")
    profile = _clean_id(profile_id, "profile_id")
    if scope_kind not in ("project", "session"):
        raise ReservationInvalid("scope_kind must be project or session")
    scope = _clean_id(scope_id, "scope_id")
    actor = _clean_id(granted_by_actor, "granted_by_actor")
    session = _clean_id(granted_by_session, "granted_by_session")
    via = _clean_id(created_via, "created_via")
    duration = _positive_hours(hours)
    now_dt = _coerce_now(now)
    now_epoch = now_dt.timestamp()
    expires_epoch = (now_dt + timedelta(hours=duration)).timestamp()
    grant_id = "gr_" + uuid.uuid4().hex[:16]
    with _write_store(path, home) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            raise ReservationBusy("reservation store is busy") from exc
        try:
            # Expired active rows stop occupying the login, root and target slots;
            # they remain as tombstones. This runs inside the same writer transaction.
            db.execute(
                "UPDATE grants SET active = 0 WHERE active = 1 AND expires_at <= ? "
                "AND (login_id = ? OR login_root_id = ? OR "
                "(profile_id = ? AND scope_kind = ? AND scope_id = ?))",
                (now_epoch, login, root, profile, scope_kind, scope),
            )
            # Atomic no-ambiguous-target check under the writer transaction: a
            # second simultaneous reservation of the same profile+scope is refused
            # even when it names a different reserve login/root.
            target_row = db.execute(
                "SELECT login_id, login_root_id FROM grants WHERE profile_id = ? "
                "AND scope_kind = ? AND scope_id = ? AND active = 1 LIMIT 1",
                (profile, scope_kind, scope),
            ).fetchone()
            if target_row is not None:
                reason = "account" if (
                    target_row["login_id"] == login and target_row["login_root_id"] == root
                ) else "target"
                raise ReservationConflict("reservation_conflict", reason=reason)
            account_row = db.execute(
                "SELECT 1 FROM grants WHERE active = 1 AND (login_id = ? OR login_root_id = ?) LIMIT 1",
                (login, root),
            ).fetchone()
            if account_row is not None:
                raise ReservationConflict("reservation_conflict", reason="account")
            db.execute(
                "INSERT INTO grants (id, login_id, login_root_id, profile_id, scope_kind, scope_id, "
                "granted_at, expires_at, revoked_at, granted_by_actor, granted_by_session, created_via, active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 1)",
                (grant_id, login, root, profile, scope_kind, scope, now_epoch, expires_epoch, actor, session, via),
            )
            db.execute("COMMIT")
        except ReservationConflict:
            db.execute("ROLLBACK")
            raise
        except sqlite3.IntegrityError as exc:
            db.execute("ROLLBACK")
            message = str(exc).lower()
            reason = "target" if (
                "scope_kind" in message or "scope_id" in message or "profile_id" in message
            ) else "account"
            raise ReservationConflict("reservation_conflict", reason=reason) from exc
        except Exception:
            db.execute("ROLLBACK")
            raise
        row = db.execute("SELECT * FROM grants WHERE id = ?", (grant_id,)).fetchone()
    return _grant_dict(row, now_epoch) if row is not None else {}


def release_grants(
    *,
    profile_id: str,
    scope_kind: str | None = None,
    scope_id: str | None = None,
    grant_id: str | None = None,
    now: datetime | None = None,
    path: Path | str | None = None,
    home: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Revoke matching active grants early; return the rows revoked."""
    profile = _clean_id(profile_id, "profile_id")
    if scope_kind is not None and scope_kind not in ("project", "session"):
        raise ReservationInvalid("scope_kind must be project or session")
    wanted_scope = _clean_id(scope_id, "scope_id") if scope_id is not None else None
    wanted_grant = _clean_id(grant_id, "grant_id") if grant_id is not None else None
    now_dt = _coerce_now(now)
    now_epoch = now_dt.timestamp()
    with _write_store(path, home) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            raise ReservationBusy("reservation store is busy") from exc
        try:
            clauses = ["profile_id = ?", "active = 1", "revoked_at IS NULL"]
            params: list[Any] = [profile]
            if wanted_grant is not None:
                clauses.append("id = ?")
                params.append(wanted_grant)
            if scope_kind is not None:
                clauses.append("scope_kind = ?")
                params.append(scope_kind)
            if wanted_scope is not None:
                clauses.append("scope_id = ?")
                params.append(wanted_scope)
            # Expired active rows stop occupying unique slots as tombstones:
            # deactivate without setting revoked_at, and never report them as
            # released. Only genuinely active (strictly unexpired) rows are
            # revoked and returned below.
            db.execute(
                "UPDATE grants SET active = 0 WHERE "
                + " AND ".join(clauses)
                + " AND expires_at <= ?",
                [*params, now_epoch],
            )
            rows = db.execute(
                "SELECT * FROM grants WHERE "
                + " AND ".join(clauses)
                + " AND expires_at > ?",
                [*params, now_epoch],
            ).fetchall()
            if rows:
                ids = [row["id"] for row in rows]
                placeholders = ",".join("?" for _ in ids)
                db.execute(
                    f"UPDATE grants SET active = 0, revoked_at = ? "
                    f"WHERE id IN ({placeholders}) AND active = 1 "
                    "AND revoked_at IS NULL AND expires_at > ?",
                    [now_epoch, *ids, now_epoch],
                )
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    return [_grant_dict(row, now_epoch) for row in rows]


def active_grants(
    *,
    profile_id: str | None = None,
    now: datetime | None = None,
    path: Path | str | None = None,
    home: Path | str | None = None,
) -> list[dict[str, Any]]:
    now_dt = _coerce_now(now)
    now_epoch = now_dt.timestamp()
    if profile_id is None:
        rows = _read_grants(
            path, home,
            "SELECT * FROM grants WHERE active = 1 AND revoked_at IS NULL AND expires_at > ? "
            "ORDER BY granted_at DESC",
            (now_epoch,),
        )
    else:
        rows = _read_grants(
            path, home,
            "SELECT * FROM grants WHERE profile_id = ? AND active = 1 AND revoked_at IS NULL "
            "AND expires_at > ? ORDER BY granted_at DESC",
            (_clean_id(profile_id, "profile_id"), now_epoch),
        )
    return [_grant_dict(row, now_epoch) for row in rows]


def status(
    *,
    now: datetime | None = None,
    limit: int = 50,
    path: Path | str | None = None,
    home: Path | str | None = None,
) -> dict[str, Any]:
    now_dt = _coerce_now(now)
    now_epoch = now_dt.timestamp()
    if type(limit) is not int or limit < 1:
        limit = 50
    rows = _read_grants(
        path, home,
        "SELECT * FROM grants ORDER BY granted_at DESC, rowid DESC LIMIT ?", (limit,)
    )
    grants = [_grant_dict(row, now_epoch) for row in rows]
    active = active_grants(now=now_dt, path=path, home=home)
    return {
        "now": _iso(now_epoch),
        "active": active,
        "grants": grants,
    }


SNAPSHOT_LEASE_SECONDS = 60.0


def authority_scope(
    *,
    profile_id: str,
    project_id: str | None,
    session_id: str,
    now: datetime | None = None,
    lease_seconds: float = SNAPSHOT_LEASE_SECONDS,
    path: Path | str | None = None,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Build one fresh authoritative snapshot for the hardened selector.

    The host must supply this work's own profile and stable session id
    (non-empty) and an explicit project membership: a non-empty project id, or
    ``None`` meaning membership is **verified absent** (project-less single
    session work). An empty/whitespace/malformed project value fails closed;
    omitting the argument is a Python TypeError, never treated as absent.
    ``valid_until`` is a
    fresh snapshot lease computed from ``now`` (default 60 seconds), so the
    caller must re-issue the snapshot for each turn/decision. ``grants`` is
    always an explicit list. No ``cross_account_permission`` is ever emitted
    here: automatic cross-account use is a separate host/operator permission
    and is never synthesized from role, quota or an exclusive grant.

    Active rows are never filtered out or renamed because their stored
    ``login_id`` no longer matches configured accounts: the original stored
    ``login_id`` and stable ``login_root_id`` are preserved unchanged. A
    stale/renamed row on the same configured directory is a barrier only (the
    selector matches grants by root identity and will not authorize the
    renamed login from an old name); use explicit release/expiry and a new
    grant for the current login id to authorize work. This store never
    migrates or duplicates an active grant automatically.

    All active rows in this profile-local store are included, not only grants
    covering the caller: the hardened consumer uses any active grant on a
    reserve login (matched by login_root_id) to mark that login exclusive,
    denying foreign owners even when they are outside the granted
    project/session.
    """
    profile = profile_id.strip() if isinstance(profile_id, str) else ""
    session = session_id.strip() if isinstance(session_id, str) else ""
    if not profile or not session:
        raise ReservationInvalid(
            "authoritative snapshot identity requires non-empty profile_id and session_id"
        )
    if project_id is None:
        project: str | None = None  # explicit verified absent membership
    elif isinstance(project_id, str) and project_id.strip():
        project = project_id.strip()
    else:
        raise ReservationInvalid(
            "authoritative snapshot project_id must be None (verified absent) or a non-empty string"
        )
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
        raise ReservationInvalid("snapshot lease must be a positive number of seconds")
    lease = float(lease_seconds)
    if not math.isfinite(lease) or lease <= 0:
        raise ReservationInvalid("snapshot lease must be a positive number of seconds")
    now_dt = _coerce_now(now)
    grants = active_grants(now=now_dt, path=path, home=home)
    return {
        "profile_id": profile,
        "session_id": session,
        "project_id": project,
        "valid_until": _iso((now_dt + timedelta(seconds=lease)).timestamp()),
        "grants": [
            {
                "login_id": item["login_id"],
                "login_root_id": item["login_root_id"],
                "profile_id": item["profile_id"],
                "scope_kind": item["scope_kind"],
                "scope_id": item["scope_id"],
                "granted_at": item["granted_at"],
                "expires_at": item["expires_at"],
                "revoked_at": item["revoked_at"],
            }
            for item in grants
        ],
    }
