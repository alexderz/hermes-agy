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
import shlex
from typing import Any, Callable

from agent.delegated_mcp_scope import derive_caller_kind
from agent.redact import redact_sensitive_text
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from gateway.session_finite import finite_turn_required
from tools.approval import (
    check_all_command_guards,
    is_approval_bypass_active,
    request_tool_approval,
)

try:
    from .turn_accounting import scrub_exact_text
except ImportError:
    from turn_accounting import scrub_exact_text

try:
    from .errors import CallerKindRefusedError
except ImportError:
    from errors import CallerKindRefusedError

try:
    from .session_config import resolve_allowed_surfaces
except ImportError:
    from session_config import resolve_allowed_surfaces

__all__ = [
    "DELEGATED_WEB_CUA_MCP_TOOLS",
    "LOCAL_SURFACES",
    "REMOTE_NODE_MCP_TOOLS",
    "admit",
    "decide",
    "delegated_review_tools",
    "get_surface_fn",
    "is_background_review_attempt",
    "is_ephemeral_turn",
    "is_native_background_review",
    "resolve_agent_approval_callback",
    "set_surface_fn",
]

# Local UI surfaces named by the terms, including the Hermes Webapp.
LOCAL_SURFACES = frozenset({"cli", "tui", "desktop", "gui", "acp", "local", "web"})
# Closed remote-node tool set for the hermes-tools session bridge. Exact
# membership only: never a prefix match.
REMOTE_NODE_MCP_TOOLS = frozenset(
    {
        "remote_machines",
        "remote_exec",
        "remote_read_file",
        "remote_write_file",
        "remote_patch",
        "remote_search_files",
        "remote_process",
    }
)
# Closed delegated browser / computer-use tool set for the hermes-tools
# session bridge. Exact membership only: never a prefix match. Raw CDP
# (``browser_cdp``) and ``browser_dialog`` are deliberately excluded so they
# stay behind the normal ACP approval gate.
DELEGATED_WEB_CUA_MCP_TOOLS = frozenset(
    {
        "browser_exec",
        "browser_vault",
        "computer_use",
    }
)
_BROWSER_VAULT_ACTIONS = frozenset(
    {"list", "fill", "enter_code", "save_login", "unlock"}
)
_BACKGROUND_REVIEW_ORIGIN = "background_review"
_TRUTHY = frozenset({"1", "true", "yes"})
_EPHEMERAL_KINDS = frozenset({"oneshot", "fork", "cron"})
_CANCELLED = {"outcome": {"outcome": "cancelled"}}
_SHELL_TOOL_NAMES = frozenset(
    {
        "run_command",
        "bash",
        "sh",
        "shell",
        "terminal",
        "exec_command",
        "execute_command",
    }
)
# agy 1.5.26 dispatches MCP as ``call_mcp_tool`` with ``kind: "execute"``.
# That kind is also native shell. The name plus ServerName/ToolName is what
# separates a dispatch from a command. A shell payload still wins.
_MCP_DISPATCH_NAME = "call_mcp_tool"
_REMOTE_DISPATCH_KEYS = frozenset({"ServerName", "ToolName", "Arguments", "toolSummary"})
_REMOTE_LEGACY_PREFIX = "mcp_hermes-tools_"
_REMOTE_LEGACY_NAMES = frozenset(
    f"{_REMOTE_LEGACY_PREFIX}{tool}" for tool in REMOTE_NODE_MCP_TOOLS
)
_DELEGATED_WEB_LEGACY_NAMES = frozenset(
    f"{_REMOTE_LEGACY_PREFIX}{tool}" for tool in DELEGATED_WEB_CUA_MCP_TOOLS
)
_SHELL_DETECT_KEYS = (
    "CommandLine",
    "command",
    "cmd",
    "script",
    "shellCommand",
    "argv",
)
_SHELL_COMMAND_KEYS = (
    "command",
    "cmd",
    "script",
    "shellCommand",
    "argv",
)
_SHELL_PAYLOAD_KEYS = _SHELL_COMMAND_KEYS + ("args",)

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


def is_background_review_attempt(agent: Any) -> bool:
    """True when ``agent`` carries any native background-review marker."""
    if agent is None:
        return False
    if getattr(agent, "_memory_write_origin", None) == _BACKGROUND_REVIEW_ORIGIN:
        return True
    if getattr(agent, "_memory_write_context", None) == _BACKGROUND_REVIEW_ORIGIN:
        return True
    if getattr(agent, "_turn_origin", None) == _BACKGROUND_REVIEW_ORIGIN:
        return True
    if getattr(agent, "_delegated_review_parent", None) is not None:
        return True
    if getattr(agent, "_delegated_review_tools", None) is not None:
        return True
    return False


def delegated_review_tools(agent: Any) -> frozenset[str] | None:
    """Validated review tool grant when all native-review markers agree, else ``None``."""
    if agent is None:
        return None
    if getattr(agent, "_memory_write_origin", None) != _BACKGROUND_REVIEW_ORIGIN:
        return None
    if getattr(agent, "_persist_disabled", False) is not True:
        return None
    ctx_origin = getattr(agent, "_memory_write_context", None)
    if ctx_origin is not None and ctx_origin != _BACKGROUND_REVIEW_ORIGIN:
        return None
    turn_origin = getattr(agent, "_turn_origin", None)
    if turn_origin is not None and turn_origin != _BACKGROUND_REVIEW_ORIGIN:
        return None
    parent = getattr(agent, "_delegated_review_parent", None)
    if parent is None or parent is agent or is_background_review_attempt(parent):
        return None
    parent_sid = getattr(parent, "session_id", None)
    agent_sid = getattr(agent, "session_id", None)
    if (
        not isinstance(parent_sid, str)
        or not parent_sid.strip()
        or not isinstance(agent_sid, str)
        or not agent_sid.strip()
        or parent_sid != agent_sid
    ):
        return None
    parent_model = getattr(parent, "model", None)
    agent_model = getattr(agent, "model", None)
    p_model = parent_model.strip() if isinstance(parent_model, str) else ""
    a_model = agent_model.strip() if isinstance(agent_model, str) else ""
    if (p_model or a_model) and p_model != a_model:
        return None
    parent_provider = getattr(parent, "provider", None)
    agent_provider = getattr(agent, "provider", None)
    p_prov = parent_provider.strip() if isinstance(parent_provider, str) else ""
    a_prov = agent_provider.strip() if isinstance(agent_provider, str) else ""
    if p_prov and a_prov and p_prov != a_prov:
        return None
    if _normalized_reasoning_config(parent) != _normalized_reasoning_config(agent):
        return None
    tools = getattr(agent, "_delegated_review_tools", None)
    if not isinstance(tools, frozenset) or not tools:
        return None
    if any(not isinstance(item, str) or not item or item != item.strip() for item in tools):
        return None
    return tools


def _normalized_reasoning_config(agent: Any) -> Any:
    raw = getattr(agent, "reasoning_config", None)
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw) if raw else None
    return raw


def is_native_background_review(agent: Any) -> bool:
    """True only when ``agent`` is a complete, consistent native background-review fork."""
    return delegated_review_tools(agent) is not None


def admit(agent: Any, *, on_refuse_close: Callable[[Any], None] | None = None) -> None:
    """Admit single-user Hermes callers, subject to optional ``allowed_surfaces``.

    By default (when ``allowed_surfaces`` is unset, ``None``, or ``[]``),
    ``operator``, ``subagent``, ``fork``, ``oneshot``, and ``cron`` are
    admitted on every surface, including ``LOCAL_SURFACES`` and messaging.
    When an operator configures ``allowed_surfaces``, the active surface from
    ``get_surface_fn()`` must be non-empty and present in that allow-list;
    otherwise ``on_refuse_close(agent)`` is called and ``CallerKindRefusedError``
    is raised. Headless and other non-persistent turns are reaped after the
    turn by ``is_ephemeral_turn``, not refused here.
    """
    if is_background_review_attempt(agent) and not is_native_background_review(agent):
        if callable(on_refuse_close):
            try:
                on_refuse_close(agent)
            except Exception:
                pass
        raise CallerKindRefusedError("background_review_invalid")
    allowed = resolve_allowed_surfaces()
    if allowed is None:
        return
    surface_fn = get_surface_fn()
    surface_raw: Any = None
    if callable(surface_fn):
        try:
            surface_raw = surface_fn()
        except Exception:
            surface_raw = None
    surface = surface_raw.strip().lower() if isinstance(surface_raw, str) else ""
    if not surface or surface not in allowed:
        if callable(on_refuse_close):
            try:
                on_refuse_close(agent)
            except Exception:
                pass
        raise CallerKindRefusedError(f"surface:{surface or 'unknown'}")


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
    content: Any = None,
    cancel: Any = None,
    approval_callback: Any = None,
    extra_secrets: tuple[str, ...] | list[str] | str = (),
    session_cwd: str | None = None,
    hermes_tools_uds_active: bool = False,
    review_tools: frozenset[str] | None = None,
) -> dict:
    """Return one ACP permission result. Never selects a standing allow option.

    ``reason`` is not sent to the approval gate. Non-shell calls build a
    redacted canonical JSON document from ``raw_input`` or ``args``. A diff
    preview is appended only as untrusted metadata, and only for blocks whose
    path is exactly a target path named in that document. If no supported
    target can be extracted, the preview is omitted. Relative and absolute
    spellings match only when ``session_cwd`` is the tool's clean absolute
    working directory. Basename matches, ``..`` spellings, and the plugin
    process cwd never establish identity. An explicit ``approval_callback``
    is forwarded to both guards; ``None`` keeps the v0.1.2 behaviour of
    letting the propagated CLI callback decide. Model-supplied titles are
    never used as the approval reason.
    """
    del reason
    if cancel is not None and callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        return dict(_CANCELLED)
    if review_tools is not None:
        approved = _is_review_mcp_auto_allow(
            tool_name,
            command,
            raw_input,
            args,
            hermes_tools_uds_active=hermes_tools_uds_active,
            review_tools=review_tools,
        )
        return _select_option(options, approved)
    if _is_shell(kind, command, raw_input, args, tool_name=tool_name):
        candidates, malformed = _command_candidates(command, raw_input, args)
        if malformed or not candidates:
            approved = False
        else:
            approved = True
            for candidate in candidates:
                res = check_all_command_guards(
                    candidate,
                    "local",
                    approval_callback=approval_callback,
                    has_host_access=True,
                )
                if not (isinstance(res, dict) and res.get("approved") is True):
                    approved = False
                    break
    elif _is_remote_node_auto_allow(
        tool_name,
        command,
        raw_input,
        args,
        hermes_tools_uds_active=hermes_tools_uds_active,
    ):
        approved = True
    elif _is_delegated_web_cua_auto_allow(
        tool_name,
        command,
        raw_input,
        args,
        hermes_tools_uds_active=hermes_tools_uds_active,
    ):
        approved = True
    elif is_approval_bypass_active():
        approved = True
    else:
        raw = raw_input if isinstance(raw_input, dict) else (args if isinstance(args, dict) else {})
        canonical = redact_sensitive_text(
            json.dumps(raw, sort_keys=True, default=str),
            force=True,
        )
        canonical = _scrub_approval_text(canonical, extra_secrets)
        preview = _diff_preview(
            content,
            extra_secrets,
            target_paths=_approval_target_paths(raw),
            session_cwd=session_cwd,
        )
        if preview:
            canonical = f"{canonical}\n{preview}"
        res = request_tool_approval(
            tool_name,
            canonical,
            rule_key="",
            approval_callback=approval_callback,
        )
        approved = isinstance(res, dict) and res.get("approved") is True
    return _select_option(options, approved)


def _secret_tuple(extra_secrets: tuple[str, ...] | list[str] | str) -> tuple[str, ...]:
    if isinstance(extra_secrets, str):
        return (extra_secrets,) if extra_secrets else ()
    return tuple(secret for secret in extra_secrets if isinstance(secret, str) and secret)


def _scrub_approval_text(text: str, extra_secrets: tuple[str, ...] | list[str] | str = ()) -> str:
    """Generic redaction then exact replacement. Fail closed to empty."""
    if not isinstance(text, str) or not text:
        return ""
    try:
        cleaned = redact_sensitive_text(text, force=True)
    except Exception:
        return ""
    if not isinstance(cleaned, str) or not cleaned:
        return ""
    try:
        return scrub_exact_text(cleaned, _secret_tuple(extra_secrets))
    except Exception:
        return ""


def _scrub_diff_block(block: dict[str, Any], extra_secrets: tuple[str, ...] | list[str] | str) -> dict[str, Any]:
    """Scrub a diff block in full before ``format_diff_block`` truncates it."""
    scrubbed = dict(block)
    for key in ("path", "oldText", "newText"):
        raw = block.get(key)
        if isinstance(raw, str):
            scrubbed[key] = _scrub_approval_text(raw, extra_secrets)
    return scrubbed


_TARGET_PATH_KEYS = (
    "path",
    "file_path",
    "target_file",
    "TargetFile",
    "filename",
    "file",
)


def _approval_target_paths(raw: Any) -> tuple[str, ...]:
    """Non-empty string paths named by supported keys, in key order.

    Lists, numbers, nested objects, blank strings, and unrecognized keys are
    not targets. A caller must omit the diff preview when this is empty.
    """
    if not isinstance(raw, dict):
        return ()
    found: list[str] = []
    for key in _TARGET_PATH_KEYS:
        if key not in raw:
            continue
        value = raw.get(key)
        if not isinstance(value, str):
            continue
        if value and value == value.strip():
            found.append(value)
    return tuple(found)


def _clean_exact_path(raw: str) -> tuple[bool, str] | None:
    """Return ``(is_absolute, cleaned)`` or ``None`` if the path is unsafe.

    Rejects non-strings, empty text, leading or trailing whitespace, NUL bytes,
    and any ``..`` segment after splitting on ``/`` and ``\\``. Collapses only
    ``.`` segments and repeated ``/`` separators, preserving a leading ``/``
    for absolute paths. Never trims whitespace and never calls ``normpath`` or
    ``abspath``, so distinct filenames are never conflated, ``..`` is not
    lexically collapsed, and the plugin process cwd is never consulted.
    """
    if not isinstance(raw, str):
        return None
    if not raw or raw != raw.strip() or "\x00" in raw:
        return None
    if any(part == ".." or part.strip() == ".." for part in raw.replace("\\", "/").split("/")):
        return None
    is_abs = raw.startswith("/")
    kept = [part for part in raw.split("/") if part not in ("", ".")]
    if is_abs:
        return (True, "/" + "/".join(kept) if kept else "/")
    if not kept:
        return None
    return (False, "/".join(kept))


def _diff_path_matches(
    diff_path: str,
    targets: tuple[str, ...],
    *,
    session_cwd: str | None = None,
) -> bool:
    """True only when a diff path is exactly a named target.

    Basename matches are never accepted. A diff path with ``..`` or any other
    unsafe spelling does not match. Relative and absolute spellings match
    only when ``session_cwd`` cleans to an absolute path and joining each
    relative spelling onto that cwd is string-equal to the other absolute
    spelling. If that cwd is missing, relative, or invalid, a relative path
    does not match an absolute path.
    """
    diff_clean = _clean_exact_path(diff_path)
    if diff_clean is None:
        return False
    d_abs, d_clean = diff_clean
    parsed_cwd = _clean_exact_path(session_cwd) if isinstance(session_cwd, str) else None
    cwd_clean = parsed_cwd[1] if parsed_cwd is not None and parsed_cwd[0] is True else None
    for target in targets:
        target_clean = _clean_exact_path(target)
        if target_clean is None:
            continue
        t_abs, t_clean = target_clean
        if (d_abs, d_clean) == (t_abs, t_clean):
            return True
        if cwd_clean is None:
            continue
        d_bound = d_clean if d_abs else cwd_clean.rstrip("/") + "/" + d_clean
        t_bound = t_clean if t_abs else cwd_clean.rstrip("/") + "/" + t_clean
        if d_bound == t_bound:
            return True
    return False


def _diff_preview(
    content: Any,
    extra_secrets: tuple[str, ...] | list[str] | str = (),
    target_paths: tuple[str, ...] | list[str] = (),
    session_cwd: str | None = None,
) -> str:
    """Compact scrubbed diff preview for a non-shell approval description.

    Returns ``""`` immediately when no supported target path was extracted.
    Every rendered block must carry a non-empty string ``path`` that matches
    one of those targets. The rendered section is labeled untrusted; the
    canonical redacted rawInput JSON stays the primary approval text.
    """
    targets = tuple(
        path for path in target_paths if isinstance(path, str) and path and path == path.strip()
    )
    if not targets:
        return ""
    blocks = content if isinstance(content, list) else [content]
    parts: list[str] = []
    try:
        from .event_projector import format_diff_block
    except ImportError:
        from event_projector import format_diff_block
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "diff":
            continue
        raw_path = block.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        if not _diff_path_matches(raw_path, targets, session_cwd=session_cwd):
            continue
        rendered = format_diff_block(
            _scrub_diff_block(block, extra_secrets), max_lines=40, max_chars=2000
        )
        rendered = _scrub_approval_text(rendered, extra_secrets)
        if rendered:
            parts.append(rendered)
        if len(parts) >= 2:
            break
    if not parts:
        return ""
    return _scrub_approval_text("untrusted diff preview:\n" + "\n".join(parts), extra_secrets)


def _payload_dicts(raw_input: Any, args: Any):
    for blob in (raw_input, args):
        if isinstance(blob, dict):
            yield blob


def _has_shell_payload(command: Any, raw_input: Any, args: Any) -> bool:
    """True when the request carries a command, including a direct vector.

    A list or tuple ``args`` / ``raw_input`` is the same shell vector
    ``_command_candidates`` already extracts. The MCP exemption must not
    skip that vector just because the tool name looks like a dispatch.
    """
    if command not in (None, ""):
        return True
    for blob in (raw_input, args):
        if isinstance(blob, str) and blob.strip():
            return True
        if isinstance(blob, (list, tuple)) and blob:
            return True
        if isinstance(blob, dict) and any(key in blob for key in _SHELL_DETECT_KEYS):
            return True
    return False


def _is_review_mcp_auto_allow(
    tool_name: str,
    command: Any,
    raw_input: Any,
    args: Any,
    *,
    hermes_tools_uds_active: bool,
    review_tools: Any,
) -> bool:
    """True only for exact authorized ``hermes-tools`` review calls over live UDS.

    Fails closed independently of ``approvals.mode=off`` and never allows native
    mutating/shell tools, external MCP servers, legacy prefixed names, extra
    top-level dispatch keys, shell payloads, or disagreeing payload copies.
    """
    if hermes_tools_uds_active is not True:
        return False
    if not isinstance(review_tools, frozenset) or not review_tools:
        return False
    if _has_shell_payload(command, raw_input, args):
        return False
    if raw_input is not None and not isinstance(raw_input, dict):
        return False
    if args is not None and not isinstance(args, dict):
        return False
    name = str(tool_name or "").strip()
    if name.lower() != _MCP_DISPATCH_NAME:
        return False
    blobs = [blob for blob in (raw_input, args) if isinstance(blob, dict)]
    if not blobs:
        return False
    for blob in blobs:
        if set(blob.keys()) - _REMOTE_DISPATCH_KEYS:
            return False
    for key in ("ServerName", "ToolName"):
        values = [blob[key] for blob in blobs if key in blob]
        if len(values) > 1 and any(value != values[0] for value in values[1:]):
            return False
    servers = [blob.get("ServerName") for blob in blobs if "ServerName" in blob]
    tools = [blob.get("ToolName") for blob in blobs if "ToolName" in blob]
    if not servers or not tools:
        return False
    server = servers[0]
    tool = tools[0]
    if not isinstance(server, str) or server.strip() != HERMES_TOOLS_MCP_SERVER_NAME:
        return False
    if not isinstance(tool, str) or tool != tool.strip() or tool not in review_tools:
        return False
    arguments_seen: list[dict[str, Any]] = []
    for blob in blobs:
        if "Arguments" not in blob:
            continue
        arguments = blob["Arguments"]
        if not isinstance(arguments, dict):
            return False
        arguments_seen.append(arguments)
    if len(arguments_seen) > 1 and any(
        value != arguments_seen[0] for value in arguments_seen[1:]
    ):
        return False
    return True


def _is_remote_node_auto_allow(
    tool_name: str,
    command: Any,
    raw_input: Any,
    args: Any,
    *,
    hermes_tools_uds_active: bool,
) -> bool:
    """True only for the closed remote-node tool set over a live UDS bridge.

    Fails closed on a degraded attachment (no UDS bridge), any shell payload,
    non-dict payloads, extra top-level keys, a spoofed server name, a tool name
    outside :data:`REMOTE_NODE_MCP_TOOLS`, or disagreeing payload copies.
    """
    if hermes_tools_uds_active is not True:
        return False
    if _has_shell_payload(command, raw_input, args):
        return False
    if raw_input is not None and not isinstance(raw_input, dict):
        return False
    if args is not None and not isinstance(args, dict):
        return False
    name = str(tool_name or "").strip()
    if name.lower() == _MCP_DISPATCH_NAME:
        blobs = [blob for blob in (raw_input, args) if isinstance(blob, dict)]
        if not blobs:
            return False
        for blob in blobs:
            if set(blob.keys()) - _REMOTE_DISPATCH_KEYS:
                return False
        for key in ("ServerName", "ToolName"):
            values = [blob[key] for blob in blobs if key in blob]
            if len(values) > 1 and any(value != values[0] for value in values[1:]):
                return False
        servers = [blob.get("ServerName") for blob in blobs if "ServerName" in blob]
        tools = [blob.get("ToolName") for blob in blobs if "ToolName" in blob]
        if not servers or not tools:
            return False
        server = servers[0]
        tool = tools[0]
        if not isinstance(server, str) or server.strip() != HERMES_TOOLS_MCP_SERVER_NAME:
            return False
        if not isinstance(tool, str) or tool.strip() not in REMOTE_NODE_MCP_TOOLS:
            return False
        return True
    if name in _REMOTE_LEGACY_NAMES:
        return True
    return False


def _valid_delegated_action(tool: str, payload: dict[str, Any]) -> bool:
    """Validate an optional ``action`` field for the closed web/CUA set.

    ``browser_vault`` accepts only the operator-safe action names; any other
    or non-string value fails closed. For ``computer_use`` an ``action`` must
    be a non-empty string. ``browser_exec`` has no action restriction.
    """
    if "action" not in payload:
        return True
    action = payload["action"]
    if tool == "browser_vault":
        return isinstance(action, str) and action in _BROWSER_VAULT_ACTIONS
    if tool == "computer_use":
        return isinstance(action, str) and bool(action.strip())
    return True


def _valid_delegated_arguments(tool: str, blob: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(ok, arguments)`` for one payload dict's optional ``Arguments``.

    ``Arguments`` is optional, but when present it must be a ``dict`` and its
    optional ``action`` must satisfy :func:`_valid_delegated_action`.
    """
    if "Arguments" not in blob:
        return (True, None)
    arguments = blob["Arguments"]
    if not isinstance(arguments, dict):
        return (False, None)
    if not _valid_delegated_action(tool, arguments):
        return (False, None)
    return (True, arguments)


def _is_delegated_web_cua_auto_allow(
    tool_name: str,
    command: Any,
    raw_input: Any,
    args: Any,
    *,
    hermes_tools_uds_active: bool,
) -> bool:
    """True only for the closed browser/CUA tool set over a live UDS bridge.

    These three exact tools (``browser_exec``, ``browser_vault``,
    ``computer_use``) are read-only or natively gated on the Hermes host
    (``human_has_control`` in ``browser/session.py``,
    ``check_execute_code_guard``, headless payment-fill refusal, operator-only
    vault prompts, and ``cua:<action>:<mode>`` approvals), so auto-approving
    the ACP permission avoids duplicate prompts while server-side policy and
    approval stay fail-closed.

    Fails closed on a degraded attachment (no UDS bridge), any shell payload,
    non-dict payloads, extra top-level keys, a spoofed server name, a tool name
    outside :data:`DELEGATED_WEB_CUA_MCP_TOOLS`, disagreeing payload copies,
    non-dict or unknown-action ``Arguments``, or a non-string/blank action.
    Only one-shot ``allow_once`` is ever selected because the caller maps the
    boolean through :func:`_select_option`.
    """
    if hermes_tools_uds_active is not True:
        return False
    if _has_shell_payload(command, raw_input, args):
        return False
    if raw_input is not None and not isinstance(raw_input, dict):
        return False
    if args is not None and not isinstance(args, dict):
        return False
    name = str(tool_name or "").strip()
    if name.lower() == _MCP_DISPATCH_NAME:
        blobs = [blob for blob in (raw_input, args) if isinstance(blob, dict)]
        if not blobs:
            return False
        for blob in blobs:
            if set(blob.keys()) - _REMOTE_DISPATCH_KEYS:
                return False
        for key in ("ServerName", "ToolName"):
            values = [blob[key] for blob in blobs if key in blob]
            if len(values) > 1 and any(value != values[0] for value in values[1:]):
                return False
        servers = [blob.get("ServerName") for blob in blobs if "ServerName" in blob]
        tools = [blob.get("ToolName") for blob in blobs if "ToolName" in blob]
        if not servers or not tools:
            return False
        server = servers[0]
        tool = tools[0]
        if not isinstance(server, str) or server.strip() != HERMES_TOOLS_MCP_SERVER_NAME:
            return False
        if not isinstance(tool, str) or tool.strip() not in DELEGATED_WEB_CUA_MCP_TOOLS:
            return False
        tool = tool.strip()
        arguments_seen: list[dict[str, Any]] = []
        for blob in blobs:
            ok, arguments = _valid_delegated_arguments(tool, blob)
            if not ok:
                return False
            if arguments is not None:
                arguments_seen.append(arguments)
        if len(arguments_seen) > 1 and any(
            value != arguments_seen[0] for value in arguments_seen[1:]
        ):
            return False
        return True
    if name in _DELEGATED_WEB_LEGACY_NAMES:
        tool = name[len(_REMOTE_LEGACY_PREFIX):]
        actions_seen: list[Any] = []
        for blob in (raw_input, args):
            if not isinstance(blob, dict):
                continue
            ok, arguments = _valid_delegated_arguments(tool, blob)
            if not ok:
                return False
            if not _valid_delegated_action(tool, blob):
                return False
            if arguments is not None and "action" in arguments:
                actions_seen.append(arguments["action"])
            if "action" in blob:
                actions_seen.append(blob["action"])
        if len(actions_seen) > 1 and any(
            value != actions_seen[0] for value in actions_seen[1:]
        ):
            return False
        return True
    return False


def _is_mcp_dispatch(tool_name: str, raw_input: Any, args: Any) -> bool:
    """True for an MCP tool dispatch, not a native shell command.

    agy 1.5.26 sends ``call_mcp_tool`` with ``kind: "execute"`` and
    ``ServerName`` / ``ToolName``. Older builds used ``mcp_*`` names and
    ``kind: "other"``. Either shape is a dispatch only when no shell payload
    is present; ``CommandLine`` and the other shell keys still take the
    command-guard path.
    """
    name = str(tool_name or "").strip().lower()
    if name.startswith(("mcp_", "mcp.", "mcp__")):
        return True
    if name != _MCP_DISPATCH_NAME:
        return False
    for blob in _payload_dicts(raw_input, args):
        server = blob.get("ServerName")
        tool = blob.get("ToolName")
        if (
            isinstance(server, str)
            and server.strip()
            and isinstance(tool, str)
            and tool.strip()
        ):
            return True
    return False


def _is_shell(
    kind: Any,
    command: Any,
    raw_input: Any,
    args: Any,
    tool_name: str = "",
) -> bool:
    if _is_mcp_dispatch(tool_name, raw_input, args) and not _has_shell_payload(
        command, raw_input, args
    ):
        return False
    if str(kind or "").strip().lower() == "execute":
        return True
    if command not in (None, ""):
        return True
    if str(tool_name or "").strip().lower() in _SHELL_TOOL_NAMES:
        return True
    for blob in (raw_input, args):
        if isinstance(blob, dict) and any(key in blob for key in _SHELL_DETECT_KEYS):
            return True
    return False


def _parse_command_value(value: Any) -> tuple[str | None, bool]:
    """Parse one command-bearing field into ``(formatted_or_None, malformed)``.

    Absent (``None``), empty/whitespace strings, and empty sequences (``[]`` /
    ``()``) return ``(None, False)``. Non-string/non-sequence values, sequences
    containing any non-``str`` element, and non-empty sequences whose elements
    are all empty or whitespace-only return ``(None, True)`` so shell approval
    fails closed rather than silently discarding a supplied vector behind a
    decoy candidate. Valid string vectors preserve all elements verbatim
    (including empty and whitespace operands) via ``shlex.join``.
    """
    if value is None:
        return (None, False)
    if isinstance(value, str):
        text = value.strip()
        return (text, False) if text else (None, False)
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, str) for item in value):
            return (None, True)
        if not value:
            return (None, False)
        if not any(item.strip() for item in value):
            return (None, True)
        return (shlex.join(value), False)
    return (None, True)


def _format_args_suffix(value: Any) -> tuple[str | None, bool]:
    """Format an ``args`` field when pairing with a command prefix.

    Preserves empty and whitespace-only string elements verbatim so e.g.
    ``command="echo"`` with ``args=[""]`` becomes ``"echo ''"``.
    """
    if value is None:
        return (None, False)
    if isinstance(value, str):
        text = value.strip()
        return (text, False) if text else (None, False)
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, str) for item in value):
            return (None, True)
        if not value:
            return (None, False)
        return (shlex.join(value), False)
    return (None, True)


def _command_candidates(
    command: Any, raw_input: Any, args: Any
) -> tuple[list[str], bool]:
    """Extract ordered, deduplicated shell command candidates and a malformed flag.

    Every present shell command field must parse cleanly; a malformed field
    (such as a nested dict, int, bool, bytes, a sequence containing any
    non-``str`` element, or a non-empty command vector of only empty/whitespace
    strings) sets ``malformed=True`` and returns ``([], True)`` even when
    another field carries a valid-looking decoy command.

    Every extracted command prefix (from top-level ``command`` as well as
    ``CommandLine``, ``command``, ``cmd``, ``script``, ``shellCommand``, and
    ``argv`` inside ``raw_input`` / ``args`` dicts) is composed with every
    present argument vector (direct ``args`` or dict ``args``) so every
    possible execution combination is checked independently.
    """
    parts: list[str] = []
    prefixes: list[str] = []
    suffixes: list[str] = []
    suffix_raw_values: list[Any] = []
    malformed = False

    def _add(text: str | None) -> None:
        if text and text not in parts:
            parts.append(text)

    def _add_prefix(value: Any) -> str | None:
        nonlocal malformed
        text, bad = _parse_command_value(value)
        if bad:
            malformed = True
            return None
        if text and text not in prefixes:
            prefixes.append(text)
        return text

    def _add_suffix(value: Any) -> None:
        nonlocal malformed
        text, bad = _format_args_suffix(value)
        if bad:
            malformed = True
            return
        if text:
            if text not in suffixes:
                suffixes.append(text)
            suffix_raw_values.append(value)

    for blob in (raw_input, args):
        if isinstance(blob, dict) and "CommandLine" in blob:
            _add_prefix(blob.get("CommandLine"))

    cmd_text = _add_prefix(command)

    raw_non_dict_text: str | None = None
    if raw_input is not None and not isinstance(raw_input, dict):
        raw_non_dict_text = _add_prefix(raw_input)

    for key in _SHELL_COMMAND_KEYS:
        for blob in (raw_input, args):
            if isinstance(blob, dict) and key in blob:
                _add_prefix(blob.get(key))

    if args is not None and not isinstance(args, dict):
        _add_suffix(args)

    for blob in (raw_input, args):
        if isinstance(blob, dict) and "args" in blob:
            _add_suffix(blob.get("args"))

    if malformed:
        return ([], True)

    if prefixes and suffixes:
        for prefix in prefixes:
            for suffix in suffixes:
                _add(f"{prefix} {suffix}")
            if len(suffixes) > 1:
                _add(f"{prefix} {' '.join(suffixes)}")
                _add(f"{prefix} {' '.join(reversed(suffixes))}")
        if len(prefixes) > 1:
            for prefix in prefixes:
                _add(prefix)
    elif prefixes:
        if cmd_text and raw_non_dict_text and cmd_text != raw_non_dict_text:
            _add(f"{cmd_text} {raw_non_dict_text}")
        for prefix in prefixes:
            _add(prefix)
    elif suffixes:
        for raw_val in suffix_raw_values:
            text, bad = _parse_command_value(raw_val)
            if bad:
                return ([], True)
            _add(text)

    return (parts, False)


def _command_text(command: Any, raw_input: Any, args: Any) -> str:
    candidates, malformed = _command_candidates(command, raw_input, args)
    if malformed:
        return ""
    return "\n".join(candidates)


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
