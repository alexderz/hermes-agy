"""Read-only projects.db snapshot tests. The live database is never opened."""

from __future__ import annotations

import builtins
import os
import sqlite3
import stat
from pathlib import Path

import pytest

import project_dirs
from fakes import write_projects_db
from project_dirs import (
    MAX_TRACKED_FOLDERS,
    additional_directories,
    attachment_cache_directories,
    dirs_fingerprint,
    is_within_root,
    normalize_strict_abs_path,
)

_ROOT = Path(__file__).resolve().parents[1]
_NOFOLLOW = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)


def test_attribution_header() -> None:
    text = (_ROOT / "project_dirs.py").read_text(encoding="utf-8")
    assert "Adapted from hermes-agent plugins/t3-provider/project_sync.py (MIT)" in text
    assert MAX_TRACKED_FOLDERS == 128


def test_normalize_and_prefix_trap() -> None:
    assert normalize_strict_abs_path("") == ""
    assert normalize_strict_abs_path("   ") == ""
    assert normalize_strict_abs_path("relative/path") == ""
    assert normalize_strict_abs_path("/tmp/foo/../bar/") == "/tmp/bar"
    assert normalize_strict_abs_path("/") == "/"
    assert is_within_root("/srv/app-secret", "/srv/app") is False
    assert is_within_root("/srv/app/src", "/srv/app") is True
    assert is_within_root("/srv/app", "/srv/app") is True
    assert is_within_root("", "/srv/app") is False


def test_fingerprint_is_order_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    left = dirs_fingerprint([str(first), str(second)])
    right = dirs_fingerprint([str(second), str(first)])
    assert left != right
    assert left == dirs_fingerprint([str(first), str(second)])


def test_relative_cwd_and_missing_db(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "empty-home"))
    assert additional_directories("relative/cwd") == []
    assert additional_directories("") == []
    work = tmp_path / "work"
    work.mkdir()
    assert additional_directories(str(work)) == []


def _project(project_id: str, slug: str, folders: list[dict], **extra) -> dict:
    body = {"id": project_id, "slug": slug, "folders": folders}
    body.update(extra)
    return body


def test_snapshot_mode_uri_and_nofollow(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    db_path = write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
            {"path": ""},
            {"path": "relative/nope"},
        ]),
    ])
    (home / "projects.db-wal").write_bytes(b"")
    journal = tmp_path / "journal-bytes"
    journal.write_bytes(b"journal")
    os.symlink(journal, home / "projects.db-journal")
    monkeypatch.setenv("HERMES_HOME", str(home))

    opened: list[tuple[str, int]] = []
    real_open = os.open

    def _spy_open(path, flags, *args, **kwargs):
        opened.append((os.fspath(path), flags))
        return real_open(path, flags, *args, **kwargs)

    uris: list[tuple[str, dict]] = []
    real_connect = sqlite3.connect

    def _spy_connect(database, *args, **kwargs):
        uris.append((database, kwargs))
        return real_connect(database, *args, **kwargs)

    created: list[str] = []
    modes: list[int] = []
    real_mkdtemp = project_dirs.tempfile.mkdtemp
    real_rmtree = project_dirs.shutil.rmtree
    real_realpath = os.path.realpath
    real_builtin_open = builtins.open

    def _loose_mkdtemp(*args, **kwargs):
        assert kwargs.get("prefix") == "hermes-agy-proj-"
        path = real_mkdtemp(*args, **kwargs)
        os.chmod(path, 0o755)
        created.append(path)
        return path

    def _spy_rmtree(path, *args, **kwargs):
        modes.append(os.stat(path).st_mode & 0o777)
        return real_rmtree(path, *args, **kwargs)

    def _guard_realpath(path):
        if path == "" or (isinstance(path, str) and not os.path.isabs(path)):
            raise AssertionError(f"realpath called on {path!r}")
        return real_realpath(path)

    def _guard_open(file, mode="r", *args, **kwargs):
        name = os.fspath(file) if not isinstance(file, int) else ""
        if name == str(db_path) and "r" in str(mode) and "w" not in str(mode):
            raise AssertionError("reopened live database by path")
        return real_builtin_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(project_dirs.os, "open", _spy_open)
    monkeypatch.setattr(project_dirs.os.path, "realpath", _guard_realpath)
    monkeypatch.setattr(project_dirs.sqlite3, "connect", _spy_connect)
    monkeypatch.setattr(project_dirs.tempfile, "mkdtemp", _loose_mkdtemp)
    monkeypatch.setattr(project_dirs.shutil, "rmtree", _spy_rmtree)
    monkeypatch.setattr(builtins, "open", _guard_open)

    before = db_path.stat().st_mtime_ns
    # Journal is a symlink, so the snapshot must reject it.
    assert additional_directories(str(work)) == []
    assert before == db_path.stat().st_mtime_ns
    live_opens = [flags for path, flags in opened if path == str(db_path)]
    wal_opens = [flags for path, flags in opened if path == str(home / "projects.db-wal")]
    journal_opens = [flags for path, flags in opened if path == str(home / "projects.db-journal")]
    assert live_opens
    assert wal_opens
    assert journal_opens
    assert set(live_opens + wal_opens + journal_opens) == {_NOFOLLOW}
    assert created
    assert modes
    assert set(modes) == {0o700}
    assert all(not os.path.exists(path) for path in created)
    assert uris == []


def test_happy_path_uri_and_mode(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    db_path = write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    uris: list[str] = []
    real_connect = sqlite3.connect

    def _spy_connect(database, *args, **kwargs):
        assert kwargs.get("uri") is True
        uris.append(database)
        return real_connect(database, *args, **kwargs)

    created: list[str] = []
    modes: list[int] = []
    real_mkdtemp = project_dirs.tempfile.mkdtemp
    real_rmtree = project_dirs.shutil.rmtree

    def _loose_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        os.chmod(path, 0o755)
        created.append(path)
        return path

    def _spy_rmtree(path, *args, **kwargs):
        modes.append(os.stat(path).st_mode & 0o777)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(project_dirs.sqlite3, "connect", _spy_connect)
    monkeypatch.setattr(project_dirs.tempfile, "mkdtemp", _loose_mkdtemp)
    monkeypatch.setattr(project_dirs.shutil, "rmtree", _spy_rmtree)
    found = additional_directories(str(work))
    assert found == [os.path.realpath(sibling)]
    assert len(uris) == 1
    uri = uris[0]
    assert uri.startswith("file:")
    assert "mode=ro" in uri
    connected = uri[len("file:") :].split("?", 1)[0]
    assert os.path.abspath(connected) != os.path.abspath(db_path)
    assert modes == [0o700]
    assert created and not os.path.exists(created[0])
    assert not (home / "projects.db-wal").exists()


def test_symlink_database_is_rejected(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    real_home = tmp_path / "real-home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    write_projects_db(real_home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
        ]),
    ])
    os.symlink(real_home / "projects.db", home / "projects.db")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert additional_directories(str(work)) == []


def test_wal_symlink_is_rejected(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
        ]),
    ])
    other = tmp_path / "other-wal"
    other.write_bytes(b"wal")
    os.symlink(other, home / "projects.db-wal")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert additional_directories(str(work)) == []


def test_non_regular_and_corrupt_db(monkeypatch, tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    directory_home = tmp_path / "dir-home"
    (directory_home / "projects.db").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(directory_home))
    assert additional_directories(str(work)) == []
    corrupt = tmp_path / "corrupt-home"
    corrupt.mkdir()
    (corrupt / "projects.db").write_bytes(b"this is not a database")
    monkeypatch.setenv("HERMES_HOME", str(corrupt))
    assert additional_directories(str(work)) == []


def test_empty_path_discarded_before_realpath(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": ""},
            {"path": "   "},
            {"path": "relative/child"},
            {"path": str(sibling)},
            {"path": str(sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    real_realpath = os.path.realpath

    def _guard(path):
        if path == "" or (isinstance(path, str) and not os.path.isabs(path)):
            raise AssertionError(f"realpath called on {path!r}")
        return real_realpath(path)

    monkeypatch.setattr(project_dirs.os.path, "realpath", _guard)
    assert additional_directories(str(work)) == [os.path.realpath(str(sibling))]


def test_prefix_trap_ancestor_home_and_second_project(monkeypatch, tmp_path: Path) -> None:
    base = tmp_path / "srv"
    app = base / "app"
    secret = base / "app-secret"
    child = app / "child"
    other_project = tmp_path / "other-project"
    other_sibling = tmp_path / "other-sibling"
    for path in (child, secret, other_project, other_sibling):
        path.mkdir(parents=True)
    home_path = os.path.realpath(os.path.expanduser("~"))
    write_projects_db(tmp_path / "home", [
        _project("app", "zeta", [
            {"path": str(app), "is_primary": True},
            {"path": str(secret)},
            {"path": str(base)},
            {"path": "/"},
            {"path": home_path},
            {"path": str(child)},
        ]),
        _project("other", "other", [
            {"path": str(other_project), "is_primary": True},
            {"path": str(other_sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    assert additional_directories(str(child)) == [os.path.realpath(str(secret))]
    secret_home = tmp_path / "secret-home"
    write_projects_db(secret_home, [
        _project("app", "zeta", [
            {"path": str(app), "is_primary": True},
            {"path": str(secret)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(secret_home))
    assert additional_directories(str(secret)) == [os.path.realpath(str(app))]
    lonely = tmp_path / "lonely-home"
    write_projects_db(lonely, [
        _project("only-app", "only", [{"path": str(app), "is_primary": True}]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(lonely))
    assert additional_directories(str(secret)) == []


def test_realpath_containment(monkeypatch, tmp_path: Path) -> None:
    real_app = tmp_path / "real-app"
    child = real_app / "child"
    link = tmp_path / "link-app"
    secret = tmp_path / "link-app-secret"
    child.mkdir(parents=True)
    secret.mkdir()
    link.symlink_to(real_app)
    write_projects_db(tmp_path / "home", [
        _project("p", "app", [
            {"path": str(link), "is_primary": True},
            {"path": str(secret)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    assert additional_directories(str(child)) == [os.path.realpath(str(secret))]


def test_ownership_rank(monkeypatch, tmp_path: Path) -> None:
    base = tmp_path / "base"
    app = base / "app"
    src = app / "src"
    long_sibling = tmp_path / "long-sibling"
    short_sibling = tmp_path / "short-sibling"
    for path in (src, long_sibling, short_sibling):
        path.mkdir(parents=True)
    home = tmp_path / "home"
    write_projects_db(home, [
        _project("short", "z", [
            {"path": str(base), "is_primary": True},
            {"path": str(short_sibling)},
        ]),
        _project("long", "a", [
            {"path": str(app)},
            {"path": str(long_sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert additional_directories(str(src)) == [os.path.realpath(str(long_sibling))]

    work = tmp_path / "tie"
    primary_sibling = tmp_path / "primary-sibling"
    other_sibling = tmp_path / "other-sibling"
    work.mkdir()
    primary_sibling.mkdir()
    other_sibling.mkdir()
    tie_home = tmp_path / "tie-home"
    write_projects_db(tie_home, [
        _project("m", "m", [
            {"path": str(work), "is_primary": True},
            {"path": str(primary_sibling)},
        ]),
        _project("a", "a", [
            {"path": str(work)},
            {"path": str(other_sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(tie_home))
    assert additional_directories(str(work)) == [os.path.realpath(str(primary_sibling))]

    alpha_sibling = tmp_path / "alpha-sibling"
    beta_sibling = tmp_path / "beta-sibling"
    alpha_sibling.mkdir()
    beta_sibling.mkdir()
    slug_home = tmp_path / "slug-home"
    write_projects_db(slug_home, [
        _project("b", "beta", [
            {"path": str(work), "is_primary": True},
            {"path": str(beta_sibling)},
        ]),
        _project("a", "alpha", [
            {"path": str(work), "is_primary": True},
            {"path": str(alpha_sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(slug_home))
    assert additional_directories(str(work)) == [os.path.realpath(str(alpha_sibling))]


def test_cap_and_archived(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "cap"
    cwd = root / "cwd"
    cwd.mkdir(parents=True)
    extras = []
    for index in range(130):
        path = root / f"d{index:03d}"
        path.mkdir()
        extras.append(str(path))
    skipped = tmp_path / "not-a-dir"
    skipped.write_text("file", encoding="utf-8")
    folders = [{"path": str(cwd), "is_primary": True}, {"path": str(skipped)}]
    folders.extend({"path": path} for path in extras)
    write_projects_db(tmp_path / "home", [_project("p", "app", folders)])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    found = additional_directories(str(cwd))
    assert found == [os.path.realpath(path) for path in extras[:128]]
    assert len(found) == MAX_TRACKED_FOLDERS

    archived_cwd = tmp_path / "archived-cwd"
    archived_sibling = tmp_path / "archived-sibling"
    archived_cwd.mkdir()
    archived_sibling.mkdir()
    write_projects_db(tmp_path / "archived-home", [
        _project(
            "old",
            "old",
            [
                {"path": str(archived_cwd), "is_primary": True},
                {"path": str(archived_sibling)},
            ],
            archived=1,
        ),
    ])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "archived-home"))
    assert additional_directories(str(archived_cwd)) == []


def test_three_signature_mismatches_return_empty(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    db_path = write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = {"n": 0}
    real_copy = project_dirs.shutil.copyfileobj

    def _tamper(src, dst, length=0):
        real_copy(src, dst, length)
        calls["n"] += 1
        with open(db_path, "ab") as handle:
            handle.write(b"x")

    monkeypatch.setattr(project_dirs.shutil, "copyfileobj", _tamper)
    assert additional_directories(str(work)) == []
    assert calls["n"] == 3


def test_attachment_cache_directories_keep_only_real_inbound_dirs(tmp_path: Path) -> None:
    home = tmp_path / "hh"
    native = home / "cache" / "documents" / "native-inputs"
    images = home / "cache" / "images"
    audio = home / "cache" / "audio"
    videos = home / "cache" / "videos"
    for path in (native, images, audio, videos):
        path.mkdir(parents=True)
    (home / "cache" / "image_cache").mkdir()
    found = attachment_cache_directories(str(home))
    assert found == [os.path.realpath(str(path)) for path in (native, images, audio, videos)]
    assert os.path.realpath(str(home)) not in found
    assert os.path.realpath(str(home / "cache")) not in found
    assert attachment_cache_directories(str(tmp_path / "missing")) == []

    linked_home = tmp_path / "linked-home"
    linked_home.mkdir()
    cache = linked_home / "cache"
    cache.symlink_to(home / "cache")
    assert attachment_cache_directories(str(linked_home)) == []

    escaped = tmp_path / "escaped-images"
    escaped.mkdir()
    leaf_home = tmp_path / "leaf-home"
    (leaf_home / "cache").mkdir(parents=True)
    (leaf_home / "cache" / "images").symlink_to(escaped)
    assert attachment_cache_directories(str(leaf_home)) == []


def test_snapshot_fails_closed_when_o_nofollow_is_absent(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sibling = tmp_path / "sibling"
    work.mkdir()
    sibling.mkdir()
    db_path = write_projects_db(home, [
        _project("p", "app", [
            {"path": str(work), "is_primary": True},
            {"path": str(sibling)},
        ]),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delattr(project_dirs.os, "O_NOFOLLOW", raising=False)

    opened: list[tuple[str, int]] = []
    real_open = os.open

    def _spy_open(path, flags, *args, **kwargs):
        opened.append((os.fspath(path), flags))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(project_dirs.os, "open", _spy_open)
    assert additional_directories(str(work)) == []
    assert [path for path, _flags in opened if path == str(db_path)] == []


def test_copy_nofollow_rejects_interleaved_symlink_swap(monkeypatch, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside-secret-content")
    regular = tmp_path / "regular.db"
    regular.write_bytes(b"regular-db-content")
    target = tmp_path / "projects.db"
    target.write_bytes(b"regular-db-content")

    # 1. With O_NOFOLLOW absent, an attacker attempting an interleaved swap
    # (regular file on lstat, symlink on open) fails closed without ever opening.
    dst_no_flag = tmp_path / "copied-no-flag.db"
    monkeypatch.delattr(project_dirs.os, "O_NOFOLLOW", raising=False)
    real_lstat = os.lstat
    real_open = os.open
    open_called = False

    def _interleaved_open(path, flags, *args, **kwargs):
        nonlocal open_called
        if os.fspath(path) == str(target):
            open_called = True
            target.unlink()
            target.symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)

    def _interleaved_lstat(path, *args, **kwargs):
        if os.fspath(path) == str(target) and target.is_symlink():
            target.unlink()
            target.write_bytes(regular.read_bytes())
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(project_dirs.os, "open", _interleaved_open)
    monkeypatch.setattr(project_dirs.os, "lstat", _interleaved_lstat)
    assert project_dirs._copy_nofollow(str(target), str(dst_no_flag)) == "reject"
    assert open_called is False
    assert not dst_no_flag.exists()

    # 2. With O_NOFOLLOW enabled, swapping a symlink in before either open is rejected.
    monkeypatch.undo()
    if getattr(os, "O_NOFOLLOW", 0):
        target.unlink()
        target.write_bytes(regular.read_bytes())
        dst_with_flag = tmp_path / "copied-with-flag.db"
        real_open2 = os.open

        def _swap_before_open(path, flags, *args, **kwargs):
            if os.fspath(path) == str(target):
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(outside)
            return real_open2(path, flags, *args, **kwargs)

        monkeypatch.setattr(project_dirs.os, "open", _swap_before_open)
        assert project_dirs._copy_nofollow(str(target), str(dst_with_flag)) == "reject"
        assert not dst_with_flag.exists()
