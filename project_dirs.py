"""Additional workspace directories from a read-only ``projects.db`` snapshot.

Adapted from hermes-agent plugins/t3-provider/project_sync.py (MIT).

The live database is never opened. Bytes are copied from an ``O_NOFOLLOW``
file descriptor into a private ``0700`` temp directory (failing closed when
``os.O_NOFOLLOW`` is unavailable), and SQLite is connected only to that copy
with ``mode=ro``. A relative or empty database path is discarded before
``realpath`` so it cannot pick up the process cwd.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import stat
import tempfile
from pathlib import Path
from typing import Sequence

from hermes_constants import get_hermes_home

__all__ = [
    "MAX_TRACKED_FOLDERS",
    "additional_directories",
    "attachment_cache_directories",
    "dirs_fingerprint",
    "is_within_root",
    "normalize_strict_abs_path",
]

_CACHE_PARTS = (
    ("cache", "documents", "native-inputs"),
    ("cache", "images"),
    ("cache", "audio"),
    ("cache", "videos"),
)

MAX_TRACKED_FOLDERS = 128
_SNAPSHOT_ATTEMPTS = 3

_PROJECT_SQL = """
SELECT p.id, p.slug, f.path, f.is_primary
FROM projects AS p
JOIN project_folders AS f ON f.project_id = p.id
WHERE COALESCE(p.archived, 0) = 0
"""


class _Folder:
    def __init__(self, path: str, is_primary: bool) -> None:
        self.path = path
        self.is_primary = is_primary


class _Project:
    def __init__(self, project_id: str, slug: str) -> None:
        self.project_id = project_id
        self.slug = slug
        self.folders: list[_Folder] = []


def normalize_strict_abs_path(path: str | None) -> str:
    """User-expanded absolute path, or ``""`` when the input is relative or empty.

    Relative database paths must not become the process cwd through ``abspath``.
    """
    if not isinstance(path, str) or not path.strip():
        return ""
    expanded = os.path.expanduser(path.strip())
    if not os.path.isabs(expanded):
        return ""
    normalized = os.path.normpath(expanded)
    if normalized != os.sep:
        normalized = normalized.rstrip("/\\")
    return normalized or os.sep


def is_within_root(path: str, root: str) -> bool:
    """True when ``path`` is ``root`` or a descendant, on a path boundary.

    ``/srv/app`` does not contain ``/srv/app-secret``.
    """
    if not path or not root:
        return False
    try:
        Path(path).relative_to(root)
    except ValueError:
        return False
    return True


def dirs_fingerprint(dirs: Sequence[str]) -> str:
    """SHA-256 of the ordered realpaths. The digest is not a secret."""
    parts: list[str] = []
    for item in dirs:
        if not isinstance(item, str):
            continue
        try:
            parts.append(os.path.realpath(item))
        except OSError:
            parts.append(item)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def attachment_cache_directories(hermes_home: str | None = None) -> list[str]:
    """Existing inbound cache directories under the Hermes home.

    Only the four inbound folders qualify, and only when every component from
    the home through that folder is a real directory. A symlink on the chain
    is skipped. The home directory and ``cache`` itself are never returned.
    """
    try:
        raw_home = hermes_home if isinstance(hermes_home, str) and hermes_home.strip() else get_hermes_home()
    except OSError:
        return []
    home = normalize_strict_abs_path(str(raw_home) if raw_home is not None else None)
    if not home or not _is_real_dir(home):
        return []
    try:
        real_home = os.path.realpath(home)
    except OSError:
        return []
    if not real_home:
        return []
    selected: list[str] = []
    for parts in _CACHE_PARTS:
        path = home
        rejected = False
        for part in parts:
            path = os.path.join(path, part)
            if not _is_real_dir(path):
                rejected = True
                break
        if rejected:
            continue
        try:
            resolved = os.path.realpath(path)
        except OSError:
            continue
        if not resolved or resolved == real_home or not is_within_root(resolved, real_home):
            continue
        try:
            cache_real = os.path.realpath(os.path.join(home, "cache"))
        except OSError:
            cache_real = ""
        if cache_real and resolved == cache_real:
            continue
        if resolved not in selected:
            selected.append(resolved)
    return selected


def _is_real_dir(path: str) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)


def additional_directories(cwd: str) -> list[str]:
    """Sibling directories of the one project that owns ``cwd``.

    Missing data, a symlink, a non-regular file, or three inconsistent
    snapshots yield ``[]``. Ancestors, ``cwd``, ``/``, and the home directory
    are omitted. The list is capped at ``MAX_TRACKED_FOLDERS``.
    """
    try:
        return _additional_directories(cwd)
    except (OSError, sqlite3.Error, ValueError):
        return []


def _additional_directories(cwd: str) -> list[str]:
    cwd_forms = _cwd_forms(cwd)
    if not cwd_forms:
        return []
    db_path = Path(get_hermes_home()) / "projects.db"
    if _lstat_kind(str(db_path)) == "missing":
        return []
    for _attempt in range(_SNAPSHOT_ATTEMPTS):
        root = tempfile.mkdtemp(prefix="hermes-agy-proj-")
        try:
            os.chmod(root, 0o700)
            status = _snapshot_into(db_path, Path(root))
            if status == "mismatch":
                continue
            if status != "ok":
                return []
            rows = _query_rows(Path(root) / "projects.db")
            if rows is None:
                return []
            return _directories_for(rows, cwd_forms)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return []


def _cwd_forms(cwd: str) -> list[str]:
    norm = normalize_strict_abs_path(cwd if isinstance(cwd, str) else None)
    if norm == "":
        return []
    forms = [norm]
    try:
        resolved = os.path.realpath(norm)
    except OSError:
        return forms
    if resolved and resolved not in forms:
        forms.append(resolved)
    return forms


def _lstat_kind(path: str) -> str:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "reject"
    return "present"


def _snapshot_into(db_path: Path, root: Path) -> str:
    main = _copy_nofollow(str(db_path), str(root / "projects.db"))
    if main != "ok":
        return main
    for suffix in ("-wal", "-journal"):
        sidecar = str(db_path) + suffix
        kind = _lstat_kind(sidecar)
        if kind == "missing":
            continue
        if kind == "reject":
            return "reject"
        copied = _copy_nofollow(sidecar, str(root / f"projects.db{suffix}"))
        if copied == "missing":
            return "mismatch"
        if copied != "ok":
            return copied
    return "ok"


def _copy_nofollow(src: str, dst: str) -> str:
    """Copy ``src`` from one ``O_RDONLY | O_NOFOLLOW`` descriptor.

    Fails closed when ``os.O_NOFOLLOW`` is unavailable so pathname opens can
    never race against a symlink swap. The descriptor is never reopened by path
    for the byte copy. A second no-follow open compares
    ``(st_size, st_mtime_ns, st_ino)``.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:
        return "reject"
    fd = -1
    try:
        fd = os.open(src, os.O_RDONLY | nofollow)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "reject"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "reject"
        before = (st.st_size, st.st_mtime_ns, st.st_ino)
        with os.fdopen(fd, "rb") as src_file:
            fd = -1
            with open(dst, "wb") as dst_file:
                shutil.copyfileobj(src_file, dst_file)
    except OSError:
        return "reject"
    finally:
        if fd >= 0:
            os.close(fd)
    return _post_signature(src, before)


def _post_signature(src: str, before: tuple[int, int, int]) -> str:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:
        return "reject"
    fd = -1
    try:
        fd = os.open(src, os.O_RDONLY | nofollow)
        st = os.fstat(fd)
    except OSError:
        return "mismatch"
    finally:
        if fd >= 0:
            os.close(fd)
    if not stat.S_ISREG(st.st_mode):
        return "reject"
    after = (st.st_size, st.st_mtime_ns, st.st_ino)
    if before != after:
        return "mismatch"
    return "ok"


def _query_rows(tmp_db: Path) -> list[tuple] | None:
    # Read-only URI on the temp copy. Never open the live projects.db.
    uri = f"file:{tmp_db}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            pass
        return list(conn.execute(_PROJECT_SQL).fetchall())
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _directories_for(rows: Sequence[tuple], cwd_forms: Sequence[str]) -> list[str]:
    chosen = _select_project(_group_projects(rows), cwd_forms)
    if chosen is None:
        return []
    home_forms = _home_forms()
    seen: set[str] = set()
    selected: list[str] = []
    for folder in chosen.folders:
        # Discard "" before realpath. A relative row must not adopt the cwd.
        norm = normalize_strict_abs_path(folder.path)
        if norm == "":
            continue
        try:
            resolved = os.path.realpath(norm)
        except OSError:
            continue
        if not resolved or not os.path.isdir(resolved):
            continue
        if resolved in seen or norm in seen:
            continue
        if _excluded(norm, resolved, cwd_forms, home_forms):
            continue
        seen.add(resolved)
        seen.add(norm)
        selected.append(resolved)
        if len(selected) >= MAX_TRACKED_FOLDERS:
            break
    return selected


def _group_projects(rows: Sequence[tuple]) -> list[_Project]:
    grouped: dict[str, _Project] = {}
    order: list[str] = []
    for row in rows:
        if len(row) < 4:
            continue
        project_id, slug, raw_path, is_primary = row[0], row[1], row[2], row[3]
        # Empty and relative paths are dropped before realpath.
        norm = normalize_strict_abs_path(raw_path if isinstance(raw_path, str) else None)
        if norm == "":
            continue
        key = str(project_id)
        project = grouped.get(key)
        if project is None:
            project = _Project(key, slug.strip() if isinstance(slug, str) else "")
            grouped[key] = project
            order.append(key)
        project.folders.append(_Folder(norm, bool(is_primary)))
    return [grouped[key] for key in order]


def _select_project(projects: Sequence[_Project], cwd_forms: Sequence[str]) -> _Project | None:
    best: tuple[int, int, str] | None = None
    chosen: _Project | None = None
    for project in projects:
        for folder in project.folders:
            length = _match_length(folder.path, cwd_forms)
            if length is None:
                continue
            rank = (-length, 0 if folder.is_primary else 1, project.slug)
            if best is None or rank < best:
                best = rank
                chosen = project
    return chosen


def _match_length(norm: str, cwd_forms: Sequence[str]) -> int | None:
    if norm == "":
        return None
    forms = [norm]
    try:
        resolved = os.path.realpath(norm)
    except OSError:
        resolved = ""
    if resolved and resolved not in forms:
        forms.append(resolved)
    best: int | None = None
    for form in forms:
        for cwd_form in cwd_forms:
            if not is_within_root(cwd_form, form):
                continue
            length = len(form)
            if best is None or length > best:
                best = length
    return best


def _excluded(norm: str, resolved: str, cwd_forms: Sequence[str], home_forms: set[str]) -> bool:
    forms = {form for form in (norm, resolved) if form}
    if forms & set(cwd_forms):
        return True
    if os.sep in forms:
        return True
    if forms & home_forms:
        return True
    for form in forms:
        for cwd_form in cwd_forms:
            if form != cwd_form and is_within_root(cwd_form, form):
                return True
    return False


def _home_forms() -> set[str]:
    try:
        expanded = os.path.expanduser("~")
    except OSError:
        return set()
    forms: set[str] = set()
    norm = normalize_strict_abs_path(expanded if isinstance(expanded, str) else None)
    if norm:
        forms.add(norm)
    try:
        resolved = os.path.realpath(expanded)
    except OSError:
        resolved = ""
    if resolved:
        forms.add(resolved)
    return forms
