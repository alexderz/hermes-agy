"""Interactive oauth-personal admission and ACP permission decisions.

Shell commands go through the command guard only. Other tools use the
session approval gate with an empty rule key and a redacted JSON reason.
A refusal reaps a live child before it raises.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, NoReturn

from agent.delegated_mcp_scope import derive_caller_kind
from agent.redact import redact_sensitive_text
from gateway.session_finite import finite_turn_required
from hermes_cli.plugin_session import session_source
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
    "set_surface_fn",
]

LOCAL_SURFACES = frozenset({"cli", "tui", "desktop", "gui", "acp", "local"})
_EMPTY_OK_SOURCES = frozenset({"", "cli", "tui", "gui", "desktop", "acp"})
_TRUTHY = frozenset({"1", "true", "yes"})
_CANCELLED = {"outcome": {"outcome": "cancelled"}}

_SURFACE_FN: Callable[[], Any] | None = None


class _SurfaceUnavailable(Exception):
    """The stored surface callable raised. Admission fails closed."""


def set_surface_fn(fn: Callable[[], Any] | None) -> None:
    """Store the register-time ``ctx.session_surface`` callable. Do not call it here."""
    global _SURFACE_FN
    _SURFACE_FN = fn


def get_surface_fn() -> Callable[[], Any] | None:
    """Return the stored surface callable, or ``None`` before register and after unload."""
    return _SURFACE_FN


def admit(agent: Any, *, on_refuse_close: Callable[[Any], None] | None = None) -> None:
    """Fail closed unless this turn is an interactive local operator.

    ``cron``, ``subagent``, ``fork``, and ``oneshot`` are refused. An operator
    is still refused as ``oneshot`` when the single-query env flag or
    ``finite_turn_required()`` says the turn cannot wait, and as
    ``non_local_surface`` when the surface and session source are not local.
    """
    kind = derive_caller_kind(agent)
    if kind != "operator":
        _refuse(agent, kind or "oneshot", on_refuse_close)
    flag = os.environ.get("HERMES_SINGLE_QUERY_SESSION", "")
    if str(flag).strip().lower() in _TRUTHY:
        _refuse(agent, "oneshot", on_refuse_close)
    if finite_turn_required() is True:
        _refuse(agent, "oneshot", on_refuse_close)
    try:
        surface = _surface(agent)
    except _SurfaceUnavailable:
        _refuse(agent, "non_local_surface", on_refuse_close)
    source = _normalize(session_source())
    if surface in LOCAL_SURFACES or (surface == "" and source in _EMPTY_OK_SOURCES):
        return
    _refuse(agent, "non_local_surface", on_refuse_close)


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
) -> dict:
    """Return one ACP permission result. Never selects a standing allow option.

    ``reason`` is not sent to the approval gate. Non-shell calls build a
    redacted canonical JSON document from ``raw_input`` or ``args``.
    """
    del reason
    if cancel is not None and callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        return dict(_CANCELLED)
    if _is_shell(kind, command, raw_input, args):
        command_text = _command_text(command, raw_input, args)
        res = check_all_command_guards(
            command_text,
            "local",
            approval_callback=None,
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
            approval_callback=None,
        )
        approved = isinstance(res, dict) and res.get("approved") is True
    return _select_option(options, approved)


def _refuse(agent: Any, kind: str, on_refuse_close: Callable[[Any], None] | None) -> NoReturn:
    _reap_if_live(agent, on_refuse_close)
    raise CallerKindRefusedError(kind)


def _reap_if_live(agent: Any, on_refuse_close: Callable[[Any], None] | None) -> None:
    try:
        from .session_proc import close_session, has_live
    except ImportError:
        from session_proc import close_session, has_live
    if not has_live(agent):
        return
    closer = on_refuse_close or close_session
    closer(agent)


def _surface(agent: Any) -> str:
    raw: Any = ""
    fn = _SURFACE_FN
    if fn is not None:
        try:
            raw = fn()
        except Exception:
            raise _SurfaceUnavailable() from None
    if _normalize(raw) == "":
        raw = getattr(agent, "platform", "") or ""
    return _normalize(raw)


def _normalize(value: Any) -> str:
    if not isinstance(value, str):
        value = "" if value is None else str(value)
    return value.strip().lower()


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
