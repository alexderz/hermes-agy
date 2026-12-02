"""Single-user admission and ACP permission decisions.

The December 2026 Antigravity Terms of Service permit wrapping the unmodified
``agy acp`` harness with a third-party UI, calling it as a subagent, and
running the CLI headless. Every single-user Hermes caller is admitted.
Ephemeral turns are reaped by the runtime after the turn.

Shell commands go through the command guard only. Other tools use the
session approval gate with an empty rule key and a redacted JSON reason.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from agent.delegated_mcp_scope import derive_caller_kind
from agent.redact import redact_sensitive_text
from gateway.session_finite import finite_turn_required
from tools.approval import (
    check_all_command_guards,
    is_approval_bypass_active,
    request_tool_approval,
)

try:
    from .errors import CallerKindRefusedError
except ImportError:
    from errors import CallerKindRefusedError

__all__ = [
    "LOCAL_SURFACES",
    "admit",
    "decide",
    "get_surface_fn",
    "is_ephemeral_turn",
    "resolve_agent_approval_callback",
    "set_surface_fn",
]

# Local UI surfaces named by the terms, including the Hermes Webapp.
LOCAL_SURFACES = frozenset({"cli", "tui", "desktop", "gui", "acp", "local", "web"})
_TRUTHY = frozenset({"1", "true", "yes"})
_EPHEMERAL_KINDS = frozenset({"oneshot", "fork", "cron"})
_CANCELLED = {"outcome": {"outcome": "cancelled"}}

_SURFACE_FN: Callable[[], Any] | None = None


def set_surface_fn(fn: Callable[[], Any] | None) -> None:
    """Store the register-time ``ctx.session_surface`` callable. Do not call it here."""
    global _SURFACE_FN
    _SURFACE_FN = fn


def get_surface_fn() -> Callable[[], Any] | None:
    """Return the stored surface callable, or ``None`` before register and after unload."""
    return _SURFACE_FN


def resolve_agent_approval_callback(agent: Any) -> Any | None:
    """The agent's own approval callback, or ``None`` when it has none.

    Passing this into ``decide`` adds explicit callback support on top of the
    CLI callback ``tools.thread_context`` already replays onto the permission
    worker thread. A read of a public attribute, so no private import is needed.
    """
    cb = getattr(agent, "approval_callback", None)
    return cb if callable(cb) else None


def admit(agent: Any, *, on_refuse_close: Callable[[Any], None] | None = None) -> None:
    """Admit every single-user Hermes caller. Does not raise.

    ``operator``, ``subagent``, ``fork``, ``oneshot``, and ``cron`` are
    admitted on every surface, including ``LOCAL_SURFACES`` and messaging.
    ``on_refuse_close`` stays in the signature so a monkeypatched ``admit``
    can still reap a child before raising ``CallerKindRefusedError``.
    Headless and other non-persistent turns are reaped after the turn by
    ``is_ephemeral_turn``, not refused here.
    """
    del agent, on_refuse_close


def is_ephemeral_turn(agent: Any) -> bool:
    """True when this turn must not keep a long-lived ``agy acp`` process.

    A blank session id, a fork, a oneshot, cron, a single-query env flag, or
    a finite gateway turn is ephemeral. A subagent with a real session id is
    not: Hermes closes that session when the subagent ends.
    """
    if not str(getattr(agent, "session_id", "") or "").strip():
        return True
    if bool(getattr(agent, "_persist_disabled", False)):
        return True
    if bool(getattr(agent, "_oneshot_session", False)):
        return True
    flag = str(os.environ.get("HERMES_SINGLE_QUERY_SESSION", "")).strip().lower()
    if flag in _TRUTHY:
        return True
    if finite_turn_required() is True:
        return True
    return derive_caller_kind(agent) in _EPHEMERAL_KINDS


def decide(
    tool_name: str,
    reason: str,
    options: Any,
    *,
    kind: str | None = None,
    command: str | None = None,
    raw_input: Any = None,
    args: Any = None,
    cancel: Any = None,
    approval_callback: Any = None,
) -> dict:
    """Return one ACP permission result. Never selects a standing allow option.

    ``reason`` is not sent to the approval gate. Non-shell calls build a
    redacted canonical JSON document from ``raw_input`` or ``args``. An explicit
    ``approval_callback`` is forwarded to both guards; ``None`` keeps the v0.1.2
    behaviour of letting the propagated CLI callback decide.
    """
    del reason
    if cancel is not None and callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        return dict(_CANCELLED)
    if _is_shell(kind, command, raw_input, args):
        command_text = _command_text(command, raw_input, args)
        res = check_all_command_guards(
            command_text,
            "local",
            approval_callback=approval_callback,
            has_host_access=True,
        )
        approved = isinstance(res, dict) and res.get("approved") is True
    elif is_approval_bypass_active():
        approved = True
    else:
        raw = raw_input if isinstance(raw_input, dict) else (args if isinstance(args, dict) else {})
        canonical = redact_sensitive_text(
            json.dumps(raw, sort_keys=True, default=str),
            force=True,
        )
        res = request_tool_approval(
            tool_name,
            canonical,
            rule_key="",
            approval_callback=approval_callback,
        )
        approved = isinstance(res, dict) and res.get("approved") is True
    return _select_option(options, approved)


def _is_shell(kind: Any, command: Any, raw_input: Any, args: Any) -> bool:
    if str(kind or "").strip().lower() == "execute":
        return True
    if command not in (None, ""):
        return True
    for blob in (raw_input, args):
        if isinstance(blob, dict) and ("CommandLine" in blob or "command" in blob):
            return True
    return False


def _command_text(command: Any, raw_input: Any, args: Any) -> str:
    for blob in (raw_input, args):
        if isinstance(blob, dict) and blob.get("CommandLine") not in (None, ""):
            return str(blob.get("CommandLine"))
    if command not in (None, ""):
        return str(command)
    for blob in (raw_input, args):
        if isinstance(blob, dict) and blob.get("command") not in (None, ""):
            return str(blob.get("command"))
    return ""


def _select_option(options: Any, approved: bool) -> dict:
    if not isinstance(options, list):
        return dict(_CANCELLED)
    want = "allow_once" if approved else "reject_once"
    chosen = _find_kind(options, want)
    if chosen is None:
        chosen = _find_kind(options, "reject_once")
    if chosen is None:
        return dict(_CANCELLED)
    option_id = chosen.get("optionId", chosen.get("id"))
    return {"outcome": {"outcome": "selected", "optionId": option_id}}


def _find_kind(options: list, kind: str) -> dict | None:
    for option in options:
        if isinstance(option, dict) and option.get("kind") == kind:
            return option
    return None
