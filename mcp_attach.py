"""Build the ``mcpServers`` list for ``session/new``.

Index ``0`` is always the ``hermes-tools`` server: bridge socket and bootstrap
values live only in its ``env``. User ``mcp_servers`` from ``config.yaml`` follow,
already interpolated and fingerprinted by ``session_config``. Neither set is
written to logs.

``attachment_secrets`` returns the bridge secrets first, then the forwarded
user credentials, so history seeding can scrub every one of them.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, TypedDict

from agent.transports.delegated_mcp_uds import (
    acquire_listener,
    bridge_path,
    register_child,
    release_listener,
)
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from hermes_constants import get_hermes_home

try:
    from .session_config import ForwardedMcpConfig, load_forwarded_mcp_servers
except ImportError:  # Loaded as a top-level module (tests, flat plugin dir).
    from session_config import ForwardedMcpConfig, load_forwarded_mcp_servers

__all__ = ["Attachment", "attachment", "attachment_secrets", "release_acquired"]

_SOCKET_ENV = "HERMES_DELEGATED_MCP_SOCKET"
_BOOTSTRAP_ENV = "HERMES_DELEGATED_MCP_BOOTSTRAP"
_SECRET_NAMES = frozenset({_SOCKET_ENV, _BOOTSTRAP_ENV})


def _discover_root() -> str:
    filename = Path(acquire_listener.__code__.co_filename).resolve()
    # agent/transports/<module>.py -> Hermes checkout root.
    return str(filename.parents[2])


_DEFAULT_HERMES_ROOT = _discover_root()


class Attachment(TypedDict):
    degraded: bool
    entry: dict
    entries: list[dict]
    mcp_fingerprint: str
    forwarded_secrets: tuple[str, ...]
    add_dirs_argv: list[str]
    listener_acquired: bool


def attachment(
    agent: Any,
    *,
    add_dirs: tuple[str, ...] | list[str] = (),
    hermes_python: str | None = None,
    hermes_root: str | None = None,
) -> Attachment:
    """Return the ``mcpServers`` list, degraded when no listener is held.

    A ``True`` acquire that then fails in ``register_child`` or ``bridge_path``
    releases that acquire before the exception propagates.
    """
    command = hermes_python or sys.executable
    root = hermes_root if hermes_root is not None else _DEFAULT_HERMES_ROOT
    argv = _add_dirs_argv(add_dirs)
    forwarded = _forwarded()
    if not acquire_listener():
        entry = _entry(command, _base_env(root))
        return _attachment(
            entry=entry,
            argv=argv,
            listener_acquired=False,
            forwarded=forwarded,
        )
    try:
        secret = register_child(agent)
        socket_path = str(bridge_path())
        env = [
            _item(_SOCKET_ENV, socket_path),
            _item(_BOOTSTRAP_ENV, str(secret)),
            *_base_env(root),
        ]
        return _attachment(
            entry=_entry(command, env),
            argv=argv,
            listener_acquired=True,
            forwarded=forwarded,
        )
    except Exception:
        release_listener()
        raise


def release_acquired(att: Attachment) -> None:
    """Release one acquire when ``listener_acquired`` is set, then clear the flag."""
    if not att.get("listener_acquired"):
        return
    att["listener_acquired"] = False
    release_listener()


def attachment_secrets(att: Attachment) -> tuple[str, ...]:
    """Bridge secrets first, then forwarded user credentials, deduplicated.

    Callers pass the tuple into history seeding. Do not log the return value.
    """
    env = att.get("entry", {}).get("env") if isinstance(att, dict) else None
    values: list[str] = []
    if isinstance(env, list):
        for item in env:
            if not isinstance(item, dict) or item.get("name") not in _SECRET_NAMES:
                continue
            value = item.get("value")
            if isinstance(value, str) and value:
                values.append(value)
    forwarded = att.get("forwarded_secrets") if isinstance(att, dict) else None
    for value in forwarded or ():
        if isinstance(value, str) and value and value not in values:
            values.append(value)
    return tuple(values)


def _forwarded() -> ForwardedMcpConfig:
    """User MCP servers; an unreadable config is already empty, never fatal."""
    try:
        return load_forwarded_mcp_servers()
    except (Exception, SystemExit):
        return ForwardedMcpConfig(entries=(), fingerprint="", secrets=())


def _attachment(
    *,
    entry: dict,
    argv: list[str],
    listener_acquired: bool,
    forwarded: ForwardedMcpConfig,
) -> Attachment:
    return Attachment(
        degraded=not listener_acquired,
        entry=entry,
        entries=[entry, *[dict(item) for item in forwarded.entries]],
        mcp_fingerprint=forwarded.fingerprint,
        forwarded_secrets=forwarded.secrets,
        add_dirs_argv=argv,
        listener_acquired=listener_acquired,
    )


def _base_env(root: str) -> list[dict[str, str]]:
    return [
        _item("HERMES_HOME", str(get_hermes_home())),
        _item("PYTHONPATH", str(root)),
    ]


def _entry(command: str, env: list[dict[str, str]]) -> dict:
    return {
        "name": HERMES_TOOLS_MCP_SERVER_NAME,
        "command": command,
        "args": ["-m", "agent.transports.hermes_tools_mcp_server"],
        "env": env,
    }


def _item(name: str, value: str) -> dict[str, str]:
    return {"name": name, "value": value}


def _add_dirs_argv(add_dirs: tuple[str, ...] | list[str]) -> list[str]:
    argv: list[str] = []
    for directory in add_dirs:
        argv.extend(["--add-dir", str(directory)])
    return argv
