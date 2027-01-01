"""Build the ``mcpServers`` list for ``session/new``.

Index ``0`` is always the ``hermes-tools`` server: bridge socket and bootstrap
values live only in its ``env``. User ``mcp_servers`` from ``config.yaml`` follow,
already interpolated and fingerprinted by ``session_config``. Neither set is
written to logs.

``attachment_secrets`` returns the bridge secrets first, then the forwarded
user credentials, so history seeding can scrub every one of them.
"""

from __future__ import annotations

import logging
import sys
import threading
import types
from pathlib import Path
from typing import Any, Sequence, TypedDict

from agent.transports.delegated_mcp_uds import (
    acquire_listener,
    bridge_path,
    register_child,
    release_listener,
    unregister_child,
)
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from hermes_constants import get_hermes_home

try:
    from .session_config import (
        ForwardedMcpConfig,
        load_forwarded_mcp_servers,
        mcp_servers_fingerprint,
    )
except ImportError:  # Loaded as a top-level module (tests, flat plugin dir).
    from session_config import (
        ForwardedMcpConfig,
        load_forwarded_mcp_servers,
        mcp_servers_fingerprint,
    )

logger = logging.getLogger(__name__)

__all__ = [
    "Attachment",
    "attachment",
    "attachment_secrets",
    "register_child_registration",
    "release_acquired",
    "release_child_registration",
]

_SOCKET_ENV = "HERMES_DELEGATED_MCP_SOCKET"
_BOOTSTRAP_ENV = "HERMES_DELEGATED_MCP_BOOTSTRAP"
_SECRET_NAMES = frozenset({_SOCKET_ENV, _BOOTSTRAP_ENV})
_CHILD_REG_MODULE = "_hermes_agy_child_registrations"


def _child_reg_state() -> types.ModuleType:
    """Return the process-shared registration coordinator that survives reloads."""
    state = sys.modules.get(_CHILD_REG_MODULE)
    if state is None:
        fresh = types.ModuleType(_CHILD_REG_MODULE)
        fresh.lock = threading.Lock()  # type: ignore[attr-defined]
        fresh.counts = {}  # type: ignore[attr-defined]
        state = sys.modules.setdefault(_CHILD_REG_MODULE, fresh)
    return state


def register_child_registration(agent: Any, *, register_fn: Any = None) -> str:
    """Register ``agent`` on the UDS bridge and increment its cross-reload count."""
    fn = register_child if register_fn is None else register_fn
    state = _child_reg_state()
    with state.lock:
        secret = fn(agent)
        key = id(agent)
        entry = state.counts.get(key)
        if entry is not None and entry[0] is agent:
            state.counts[key] = (agent, entry[1] + 1)
        else:
            state.counts[key] = (agent, 1)
    return secret


def release_child_registration(agent: Any, *, unregister_fn: Any = None) -> None:
    """Decrement ``agent``'s cross-reload count and unregister only at zero."""
    fn = unregister_child if unregister_fn is None else unregister_fn
    state = _child_reg_state()
    with state.lock:
        key = id(agent)
        entry = state.counts.get(key)
        if entry is None or entry[0] is not agent:
            fn(agent)
            return
        remaining = entry[1] - 1
        if remaining > 0:
            state.counts[key] = (agent, remaining)
            return
        state.counts.pop(key, None)
        fn(agent)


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
    add_dirs: Sequence[str] = (),
    forwarded_mcp: ForwardedMcpConfig | None = None,
    include_forwarded_mcp: bool = False,
    hermes_python: str | None = None,
    hermes_root: str | None = None,
    background_review: bool = False,
) -> Attachment:
    """Return the ``mcpServers`` list, degraded when no listener is held.

    Forwarded user servers are opt-in: ``forwarded_mcp`` is used as given, else
    ``include_forwarded_mcp`` reads the host ``config.yaml``, else nothing is
    forwarded. The default therefore never touches host ``config.yaml`` or its
    secrets, so a caller (or a test) cannot pick up live MCP credentials by
    accident. ``background_review=True`` appends ``--background-review`` to the
    ``hermes-tools`` entry and drops all forwarded servers.

    A ``True`` acquire that then fails in ``register_child`` or ``bridge_path``
    releases that acquire before the exception propagates.
    """
    command = hermes_python or sys.executable
    root = hermes_root if hermes_root is not None else _DEFAULT_HERMES_ROOT
    argv = _add_dirs_argv(add_dirs)
    if background_review:
        forwarded = ForwardedMcpConfig(entries=(), fingerprint="", secrets=())
    else:
        forwarded = _forwarded(forwarded_mcp, include_forwarded_mcp)
    if not acquire_listener():
        entry = _entry(command, _base_env(root), background_review=background_review)
        return _attachment(
            entry=entry,
            argv=argv,
            listener_acquired=False,
            forwarded=forwarded,
        )
    registered = False
    try:
        secret = register_child_registration(agent)
        registered = True
        socket_path = str(bridge_path())
        env = [
            _item(_SOCKET_ENV, socket_path),
            _item(_BOOTSTRAP_ENV, str(secret)),
            *_base_env(root),
        ]
        return _attachment(
            entry=_entry(command, env, background_review=background_review),
            argv=argv,
            listener_acquired=True,
            forwarded=forwarded,
        )
    except Exception:
        if registered:
            try:
                release_child_registration(agent, unregister_fn=unregister_child)
            except Exception:
                pass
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


def _forwarded(
    forwarded_mcp: ForwardedMcpConfig | None, include_forwarded_mcp: bool
) -> ForwardedMcpConfig:
    """Explicit servers, else opt-in host lookup, else nothing.

    The empty default is what keeps a v0.1.2 caller from inheriting live
    ``config.yaml`` MCP servers and their credentials.
    """
    if forwarded_mcp is not None:
        return _sanitize_forwarded(forwarded_mcp)
    if not include_forwarded_mcp:
        return ForwardedMcpConfig(entries=(), fingerprint="", secrets=())
    try:
        return _sanitize_forwarded(load_forwarded_mcp_servers())
    except (Exception, SystemExit):
        return ForwardedMcpConfig(entries=(), fingerprint="", secrets=())


def _entry_secret_values(entry: Any) -> set[str]:
    values: set[str] = set()

    def _add(value: Any) -> None:
        if isinstance(value, str) and value:
            values.add(value)

    if not isinstance(entry, dict):
        return values
    _add(entry.get("url"))
    _add(entry.get("command"))
    args = entry.get("args")
    if isinstance(args, (list, tuple)):
        for item in args:
            _add(item)
    for field in ("env", "headers"):
        pairs = entry.get(field)
        if isinstance(pairs, (list, tuple)):
            for pair in pairs:
                if isinstance(pair, dict):
                    _add(pair.get("value"))
    return values


def _sanitize_forwarded(forwarded: ForwardedMcpConfig) -> ForwardedMcpConfig:
    """Defense-in-depth: never pass a user server named hermes-tools to agy."""
    reserved = HERMES_TOOLS_MCP_SERVER_NAME.lower()
    kept: list[dict] = []
    dropped: list[dict] = []
    for entry in forwarded.entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.strip().lower() == reserved:
            dropped.append(entry)
        else:
            kept.append(entry)
    if not dropped:
        return forwarded
    for entry in dropped:
        name = entry.get("name") if isinstance(entry, dict) else ""
        logger.debug("dropping forwarded MCP server %s: reserved hermes-tools name", name)
    dropped_values: set[str] = set()
    for entry in dropped:
        dropped_values |= _entry_secret_values(entry)
    kept_values: set[str] = set()
    for entry in kept:
        kept_values |= _entry_secret_values(entry)
    secrets = tuple(
        value
        for value in forwarded.secrets
        if value not in dropped_values or value in kept_values
    )
    entries = tuple(kept)
    return ForwardedMcpConfig(
        entries=entries,
        fingerprint=mcp_servers_fingerprint(entries),
        secrets=secrets,
    )


def _attachment(
    *,
    entry: dict,
    argv: list[str],
    listener_acquired: bool,
    forwarded: ForwardedMcpConfig,
) -> Attachment:
    forwarded = _sanitize_forwarded(forwarded)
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


def _entry(
    command: str,
    env: list[dict[str, str]],
    *,
    background_review: bool = False,
) -> dict:
    args = ["-m", "agent.transports.hermes_tools_mcp_server"]
    if background_review:
        args.append("--background-review")
    return {
        "name": HERMES_TOOLS_MCP_SERVER_NAME,
        "command": command,
        "args": args,
        "env": env,
    }


def _item(name: str, value: str) -> dict[str, str]:
    return {"name": name, "value": value}


def _add_dirs_argv(add_dirs: Sequence[str]) -> list[str]:
    argv: list[str] = []
    for directory in add_dirs:
        argv.extend(["--add-dir", str(directory)])
    return argv
