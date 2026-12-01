"""Offline stand-ins for hermes-agy leaf-module tests.

Nothing here spawns ``agy``, opens a credential file, or touches a live
``projects.db``.
"""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
from pathlib import Path
from typing import Any


class StdioPeer:
    """Pipe pair plus a daemon reader that records each NDJSON line the client writes."""

    def __init__(self) -> None:
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self.stdin = os.fdopen(in_w, "wb", buffering=0)
        self.stdout = os.fdopen(out_r, "rb", buffering=0)
        self._peer_in = in_r
        self._peer_out = os.fdopen(out_w, "wb", buffering=0)
        self.lines: list[str] = []
        self.queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, name="agy-fake-peer", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        buf = bytearray()
        try:
            while True:
                try:
                    chunk = os.read(self._peer_in, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while b"\n" in buf:
                    line, _, rest = buf.partition(b"\n")
                    del buf[: len(line) + 1]
                    text = line.decode("utf-8", "replace")
                    with self._lock:
                        self.lines.append(text)
                    self.queue.put(text)
        finally:
            self.queue.put(None)

    def send(self, message: dict) -> None:
        self.send_bytes((json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8"))

    def send_bytes(self, payload: bytes) -> None:
        self._peer_out.write(payload)
        self._peer_out.flush()

    def close_stdout(self) -> None:
        try:
            self._peer_out.close()
        except OSError:
            pass

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self.lines)

    def close(self) -> None:
        self.close_stdout()
        for handle in (self.stdin, self.stdout):
            try:
                handle.close()
            except OSError:
                pass
        try:
            os.close(self._peer_in)
        except OSError:
            pass


def write_projects_db(home: Path, projects: list[dict]) -> Path:
    """Create a minimal ``projects`` / ``project_folders`` database under ``home``."""
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / "projects.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE projects (
                id TEXT PRIMARY KEY,
                slug TEXT NOT NULL,
                name TEXT NOT NULL,
                primary_path TEXT,
                archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE project_folders (
                project_id TEXT NOT NULL,
                path TEXT NOT NULL,
                label TEXT,
                is_primary INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        for project in projects:
            conn.execute(
                "INSERT INTO projects (id, slug, name, primary_path, archived) VALUES (?, ?, ?, ?, ?)",
                (
                    project["id"],
                    project["slug"],
                    project.get("name", project["slug"]),
                    project.get("primary_path"),
                    project.get("archived", 0),
                ),
            )
            for folder in project.get("folders", []):
                conn.execute(
                    "INSERT INTO project_folders (project_id, path, label, is_primary) VALUES (?, ?, ?, ?)",
                    (
                        project["id"],
                        folder["path"],
                        folder.get("label"),
                        1 if folder.get("is_primary") else 0,
                    ),
                )
        conn.commit()
    finally:
        conn.close()
    return db_path


class FallbackAgent:
    """Enough of an agent for ``activate_delegated_runtime_fallback`` to call."""

    def __init__(self) -> None:
        self.provider = "custom"
        self.model = "m1"
        self.api_mode = "custom_delegated"
        self.log_prefix = ""
        self.api_key = "test-key"
        self._anthropic_api_key = None
        self.reasons: list[Any] = []
        self.statuses: list[str] = []

    def _has_pending_fallback(self) -> bool:
        return True

    def _buffer_diagnostic_status(self, message: str) -> None:
        self.statuses.append(message)

    def _try_activate_fallback(self, *, reason: Any = None) -> bool:
        self.reasons.append(reason)
        return True
