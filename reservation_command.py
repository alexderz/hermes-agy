"""Verified-command ``/agy-reserve`` for explicit Antigravity reservations.

The gateway runs a slash command before any model turn. This handler acts only
on the host's trusted command identity (``ctx.sessions.command_identity``),
which binds an authenticated local-owner command context around the handler.
It never trusts ``source`` fields, command arguments or role metadata as
authority; arguments only name an explicit target that the host must verify.

Fail-closed boundaries:
- Old hosts without ``ctx.sessions.command_identity`` deny every operation.
- Unverified, foreign-profile, peer/non-local, group, automation, inactive,
  ambiguous or otherwise unauthorized targets are denied before any store read
  or creation. ``help`` stays generic.
- Project targets require a verified durable project-owner designation and an
  explicitly assigned active project. Bare ``project`` first reads the verified
  current session's explicit project metadata, then performs a fresh exact
  project-target verification (same physical session and profile); the
  metadata read alone never authorizes a mutation. Missing, detached, auto,
  foreign or reassigned targets are refused before any store access.
- No target means this session only; it never broadens to a project.
- Release is always scoped to the exact verified target, never profile-only.
- User text shows account label, scope, expiry and action only; it never
  prints raw session handles, root hashes, login ids, project ids or
  user-supplied ids in errors, and it distinguishes a recorded reservation
  from the effective account (chosen at the next turn; no automatic quota
  permission).
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from . import reservation_store as store
except ImportError:  # Loaded as a flat module (tests, older hosts).
    import reservation_store as store

try:
    from . import login_accounts as _login_accounts
except ImportError:
    import login_accounts as _login_accounts

_CTX: dict[str, Any] = {"ctx": None}
_AUTOMATION_SOURCES = frozenset({"subagent", "cron", "kanban", "tool", "oneshot", "a2a", "webhook", "api_server"})
_NOT_VERIFIED_API = (
    "Refused: verified host command identity is unavailable on this host; no reservation "
    "information is available and nothing was changed."
)
_NOT_AUTHORIZED = (
    "Refused: reservation management requires a verified direct operator context and an "
    "authorized target; nothing was changed."
)
_PROJECT_UNAVAILABLE = (
    "Refused: project-scoped reservations are unavailable until the host verifies a durable "
    "project owner designation."
)
_INVALID_TARGET = "Refused: ambiguous or invalid target; nothing was changed."
_PROJECT_TARGET_REQUIRED = (
    "Refused: bare `project` requires this session's verified explicit assigned active "
    "project; nothing was changed."
)
_USAGE = (
    "/agy-reserve — explicit timed reservation (requires verified host authority)\n"
    "/agy-reserve status [session <id> | project [id]]\n"
    "/agy-reserve apply <login> <hours> [session <id> | project [id]]\n"
    "/agy-reserve release [session <id> | project [id]]\n"
    "/agy-reserve help\n"
    "No target means this session. Bare `project` targets this session's verified explicit "
    "assigned active project; `project <id>` remains exact-target. Operations require a "
    "verified direct operator context and an authorized target; project reservations require "
    "a durable host project-owner designation."
)
_EFFECTIVE_NOTE = (
    "This is a recorded reservation only; the effective account is chosen at the next turn on "
    "the already selected model, with no automatic quota permission."
)


def install(ctx: Any) -> None:
    _CTX["ctx"] = ctx


def uninstall() -> None:
    _CTX["ctx"] = None


def _reserve_login(login_id: str) -> tuple[dict[str, str] | None, str]:
    """Derive reserve login identity through the hardened selector's config validator."""
    if not isinstance(login_id, str) or not login_id.strip():
        return None, "Usage: /agy-reserve apply <login> <hours>"
    login = login_id.strip()
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
    except Exception:
        return None, "Refused: Antigravity account configuration is unavailable."
    try:
        logins = _login_accounts.configured_logins(cfg)
    except Exception:
        return None, "Refused: Antigravity accounts configuration is invalid."
    match = next((item for item in logins if item.id == login), None)
    if match is None:
        return None, "Refused: the requested login is not configured."
    if match.reserve is not True:
        return None, "Refused: the requested login is not marked reserve: true."
    label = match.label if isinstance(match.label, str) and match.label.strip() else match.id
    root_id = match.root_id if isinstance(match.root_id, str) and match.root_id.strip() else ""
    if not root_id:
        return None, "Refused: the requested reserve login identity could not be resolved."
    return {"login_id": match.id, "login_root_id": root_id, "label": label}, ""


def _login_labels() -> dict[str, str]:
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        return {item.id: item.label for item in _login_accounts.configured_logins(cfg)}
    except Exception:
        return {}


def _format_hours(seconds: float) -> str:
    hours = seconds / 3600.0
    if abs(hours - round(hours)) < 0.001:
        return f"{int(round(hours))}h"
    return f"{hours:.2f}h"


def _parse_target(tokens: list[str]) -> tuple[str | None, str | None, str]:
    """Parse optional target syntax: nothing, 'session <id>', 'project <id>', or bare 'project'."""
    if not tokens:
        return None, None, ""
    if tokens == ["project"]:
        return "project", None, ""
    if len(tokens) != 2 or tokens[0] not in ("session", "project") or not tokens[1].strip():
        return None, None, _INVALID_TARGET
    return tokens[0], tokens[1].strip(), ""


def _parse_command(text: str) -> tuple[dict[str, Any] | None, str]:
    tokens = text.split()
    if not tokens:
        return {"command": "help"}, ""
    command = tokens[0].lower()
    if command == "help":
        return {"command": "help"}, ""
    if command not in ("status", "apply", "release"):
        return None, "Unknown command. " + _USAGE
    if command in ("status", "release"):
        kind, target_id, error = _parse_target(tokens[1:])
        if error:
            return None, error
        return {"command": command, "target_kind": kind, "target_id": target_id}, ""
    if len(tokens) < 3:
        return None, "Usage: /agy-reserve apply <login> <hours> [session <id> | project [id]]"
    login = tokens[1].strip()
    hours_token = tokens[2].strip()
    kind, target_id, error = _parse_target(tokens[3:])
    if error:
        return None, error
    return {
        "command": "apply", "login": login, "hours_token": hours_token,
        "target_kind": kind, "target_id": target_id,
    }, ""


def _resolve_bare_project(identity_fn: Any, session_id: str) -> tuple[dict[str, Any] | None, str | None, str]:
    """Resolve bare ``project`` without treating the metadata read as write authorization.

    The first no-target read only discovers the verified current session's explicit assigned
    project. A fresh exact project-target read must then confirm the same physical session and
    profile, the same assigned project, and the host's exact project-owner authorization.
    """
    sid = session_id.strip() if isinstance(session_id, str) else ""
    if not sid:
        return None, None, _INVALID_TARGET
    try:
        meta = identity_fn()
    except Exception:
        return None, None, _NOT_AUTHORIZED
    if not isinstance(meta, dict) or meta.get("schema") != 1 or meta.get("verified") is not True:
        return None, None, _NOT_AUTHORIZED
    profile = meta.get("profile")
    session = meta.get("session")
    if not isinstance(profile, dict) or profile.get("verified") is not True:
        return None, None, _NOT_AUTHORIZED
    profile_name = profile.get("name")
    if not isinstance(profile_name, str) or not profile_name.strip():
        return None, None, _NOT_AUTHORIZED
    if not isinstance(session, dict) or session.get("session_id") != sid:
        return None, None, _NOT_AUTHORIZED
    project = session.get("project")
    if (
        not isinstance(project, dict)
        or project.get("state") != "assigned"
        or not isinstance(project.get("project_id"), str)
        or not project["project_id"].strip()
    ):
        return None, None, _PROJECT_TARGET_REQUIRED
    project_id = project["project_id"].strip()
    try:
        fresh = identity_fn(target_project_id=project_id)
    except Exception:
        return None, None, _NOT_AUTHORIZED
    if not isinstance(fresh, dict) or fresh.get("schema") != 1 or fresh.get("verified") is not True:
        return None, None, _NOT_AUTHORIZED
    fresh_profile = fresh.get("profile")
    fresh_session = fresh.get("session")
    if (
        not isinstance(fresh_profile, dict)
        or fresh_profile.get("verified") is not True
        or fresh_profile.get("name") != profile_name
    ):
        return None, None, _NOT_AUTHORIZED
    if not isinstance(fresh_session, dict) or fresh_session.get("session_id") != sid:
        return None, None, _NOT_AUTHORIZED
    fresh_project = fresh_session.get("project")
    if (
        not isinstance(fresh_project, dict)
        or fresh_project.get("state") != "assigned"
        or fresh_project.get("project_id") != project_id
    ):
        return None, None, _NOT_AUTHORIZED
    return fresh, project_id, ""


def _authorize(
    identity: Any, *, require_mutation: bool, target_kind: str, target_id: str,
    current_session_id: str,
) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(identity, dict) or identity.get("schema") != 1:
        return None, _NOT_AUTHORIZED
    if identity.get("verified") is not True:
        return None, _NOT_AUTHORIZED
    profile = identity.get("profile")
    operator = identity.get("operator")
    if not isinstance(profile, dict) or profile.get("verified") is not True:
        return None, _NOT_AUTHORIZED
    if (
        not isinstance(operator, dict)
        or operator.get("verified") is not True
        or operator.get("operator_verified") is not True
        or operator.get("direct_local") is not True
        or operator.get("host_owner") is not True
    ):
        return None, _NOT_AUTHORIZED
    profile_name = profile.get("name")
    if not isinstance(profile_name, str) or not profile_name.strip():
        return None, _NOT_AUTHORIZED
    target = identity.get("target")
    if not isinstance(target, dict) or target.get("requested") is not True:
        return None, _NOT_AUTHORIZED
    if target.get("kind") != target_kind:
        return None, _NOT_AUTHORIZED
    if target.get("authorized") is not True:
        if target_kind == "project" and target.get("reason") == "designation_unavailable":
            return None, _PROJECT_UNAVAILABLE
        return None, _NOT_AUTHORIZED
    project_info: dict[str, Any] = {"state": "auto", "project_id": None}
    if target_kind == "session":
        if target.get("session_id") != target_id:
            return None, _NOT_AUTHORIZED
        session = target.get("session")
        if not isinstance(session, dict):
            return None, _NOT_AUTHORIZED
        if (
            session.get("member") is not True
            or session.get("active") is not True
            or session.get("owned") is not True
        ):
            return None, _NOT_AUTHORIZED
        if not session.get("source") or str(session.get("source")).strip().lower() in _AUTOMATION_SOURCES:
            return None, _NOT_AUTHORIZED
        if str(session.get("chat_type") or "").strip().lower() not in ("dm", "private"):
            return None, _NOT_AUTHORIZED
        if session.get("is_delegate") is True:
            return None, _NOT_AUTHORIZED
        project = session.get("project")
        if not isinstance(project, dict) or project.get("state") not in ("assigned", "detached", "auto"):
            return None, _NOT_AUTHORIZED
        if "project_id" not in project:
            return None, _NOT_AUTHORIZED
        project_info = {
            "state": project.get("state"),
            "project_id": project.get("project_id") if project.get("state") == "assigned" else None,
        }
        current_session = identity.get("session")
        if target_id != current_session_id:
            if not isinstance(current_session, dict):
                return None, _NOT_AUTHORIZED
            current_project = current_session.get("project")
            if not isinstance(current_project, dict):
                return None, _NOT_AUTHORIZED
            current_key = (
                ("assigned", current_project.get("project_id"))
                if current_project.get("state") == "assigned"
                else ("none", None)
            )
            target_key = (
                ("assigned", project.get("project_id"))
                if project.get("state") == "assigned"
                else ("none", None)
            )
            # A named target must share the command session's workspace/project
            # membership; an owner in one project cannot manage another project.
            if current_key != target_key:
                return None, _NOT_AUTHORIZED
    else:
        if target.get("project_id") != target_id:
            return None, _NOT_AUTHORIZED
        owner = identity.get("project_owner")
        if (
            not isinstance(owner, dict)
            or owner.get("supported") is not True
            or owner.get("verified") is not True
        ):
            return None, _PROJECT_UNAVAILABLE
        session = identity.get("session")
        if not isinstance(session, dict):
            return None, _NOT_AUTHORIZED
        project = session.get("project")
        if (
            not isinstance(project, dict)
            or project.get("state") != "assigned"
            or project.get("project_id") != target_id
        ):
            return None, _NOT_AUTHORIZED
        project_info = {"state": "assigned", "project_id": target_id}
    if require_mutation and identity.get("mutation_allowed") is not True:
        return None, _NOT_AUTHORIZED
    if target_kind == "project" and identity.get("mutation_allowed") is not True and require_mutation:
        return None, _PROJECT_UNAVAILABLE
    return {
        "profile_id": profile_name.strip(),
        "actor": operator.get("principal") if isinstance(operator.get("principal"), str) else "",
        "target_kind": target_kind,
        "target_id": target_id,
        "project_info": project_info,
        "current_session_id": current_session_id.strip() if isinstance(current_session_id, str) else "",
    }, ""


def _scope_text(info: dict[str, Any]) -> str:
    if info["target_kind"] == "project":
        return "project"
    if info["target_id"] == info["current_session_id"]:
        return "this session"
    return "selected session"


def _cmd_apply(parsed: dict[str, Any], info: dict[str, Any], *, now: datetime | None,
               home: Path | str | None) -> str:
    try:
        hours = float(parsed["hours_token"])
    except (TypeError, ValueError):
        return "Refused: hours must be a positive number."
    if not math.isfinite(hours) or hours <= 0:
        return "Refused: hours must be a positive finite number."
    spec, error = _reserve_login(parsed["login"])
    if spec is None:
        return error
    scope_kind = info["target_kind"]
    scope_id = info["target_id"]
    # The store enforces the no-ambiguous-target invariant atomically inside its
    # writer transaction (including concurrent different-login attempts).
    try:
        grant = store.apply_grant(
            login_id=spec["login_id"],
            login_root_id=spec["login_root_id"],
            profile_id=info["profile_id"],
            scope_kind=scope_kind,
            scope_id=scope_id,
            hours=hours,
            granted_by_actor=info["actor"] or "verified-operator",
            granted_by_session=info["current_session_id"] or scope_id,
            created_via="verified-command-identity",
            now=now,
            home=home,
        )
    except store.ReservationConflict as exc:
        if getattr(exc, "reason", "account") == "target":
            return (
                "Refused: this target already has an active reservation; conflicting reservations "
                "and silent renewals are not allowed."
            )
        return (
            "Refused: the requested account is already reserved; conflicting grants and silent "
            "renewals are not allowed."
        )
    except store.ReservationBusy:
        return "Refused: the reservation store is busy; retry."
    except store.ReservationError:
        return "Refused: the reservation could not be recorded."
    return (
        f"Reservation recorded: Account: {spec['label']}; Scope: {_scope_text(info)}; "
        f"Expires: {grant['expires_at']}; Action: applied. {_EFFECTIVE_NOTE}"
    )


def _cmd_release(info: dict[str, Any], *, now: datetime | None,
                 home: Path | str | None) -> str:
    try:
        released = store.release_grants(
            profile_id=info["profile_id"],
            scope_kind=info["target_kind"],
            scope_id=info["target_id"],
            now=now,
            home=home,
        )
    except store.ReservationBusy:
        return "Refused: the reservation store is busy; retry."
    except store.ReservationError:
        return "Refused: the reservation could not be released."
    if not released:
        return "No recorded reservation for this target."
    labels = _login_labels()
    lines = []
    for item in released:
        label = labels.get(item["login_id"]) or "reserved account"
        lines.append(
            f"Reservation released: Account: {label.strip()}; Scope: {_scope_text(info)}; "
            f"Expires: {item['expires_at']}; Action: released."
        )
    lines.append(
        "Removal of the recorded reservation applies at the next safe turn boundary; "
        "no automatic quota permission."
    )
    return "\n".join(lines)


def _cmd_status(info: dict[str, Any], *, now: datetime | None,
                home: Path | str | None) -> str:
    try:
        data = store.status(now=now, home=home)
    except store.ReservationBusy:
        return "Refused: the reservation store is busy; retry."
    except store.ReservationError:
        return "Refused: reservation status is unavailable."
    active = data.get("active") or []
    labels = _login_labels()
    matching = []
    for item in active:
        if item.get("profile_id") != info["profile_id"]:
            continue
        if info["target_kind"] == "session":
            if item.get("scope_kind") == "session" and item.get("scope_id") == info["target_id"]:
                matching.append((item, _scope_text(info)))
            elif (
                item.get("scope_kind") == "project"
                and info["project_info"].get("state") == "assigned"
                and item.get("scope_id") == info["project_info"].get("project_id")
            ):
                matching.append((item, "project"))
        else:
            if item.get("scope_kind") == "project" and item.get("scope_id") == info["target_id"]:
                matching.append((item, "project"))
    if not matching:
        return "No recorded reservation for this target. " + _EFFECTIVE_NOTE
    lines = ["Recorded reservations for this target:"]
    for item, scope in matching:
        label = labels.get(item.get("login_id")) or "reserved account"
        lines.append(
            f"- Account: {label.strip()}; Scope: {scope}; Expires: {item['expires_at']}; "
            "Action: recorded"
        )
    lines.append(_EFFECTIVE_NOTE)
    return "\n".join(lines)


def format_authorized_status(
    status: dict[str, Any],
    *,
    profile_id: str,
    session_id: str,
    login_labels: dict[str, str] | None = None,
) -> str:
    """Host-authorised profile-wide rendering (labels/scopes only, no raw handles/hashes)."""
    labels = login_labels if isinstance(login_labels, dict) else {}
    active = status.get("active") or []
    now = datetime.fromisoformat(status["now"])
    lines: list[str] = []
    if not active:
        lines.append("No active reservations.")
    else:
        lines.append("Active reservations:")
        for item in active:
            raw_login_id = item.get("login_id")
            label = labels.get(raw_login_id) if isinstance(raw_login_id, str) else None
            if not isinstance(label, str) or not label.strip():
                label = "reserved account"
            if item.get("scope_kind") == "project":
                scope = "project"
            elif (
                item.get("scope_kind") == "session"
                and item.get("scope_id") == session_id
                and item.get("profile_id") == profile_id
            ):
                scope = "this session"
            elif item.get("scope_kind") == "session":
                scope = "another session"
            else:
                scope = "unknown scope"
            expires = datetime.fromisoformat(item["expires_at"])
            remaining = max(0.0, (expires - now).total_seconds())
            lines.append(
                f"- Account: {label.strip()}; Scope: {scope}; "
                f"Expires: {item['expires_at']}; Remaining: {_format_hours(remaining)}"
            )
    covered = any(
        item.get("scope_kind") == "session"
        and item.get("scope_id") == session_id
        and item.get("profile_id") == profile_id
        for item in active
    )
    lines.append(f"This session is covered by a session reservation: {'yes' if covered else 'no'}.")
    lines.append(_EFFECTIVE_NOTE)
    return "\n".join(lines)


def handle_command(
    raw_args: str = "",
    *,
    source: Any = None,
    session_id: str = "",
    session_key: str = "",
    platform: str = "",
    ctx: Any = None,
    now: datetime | None = None,
    home: Path | str | None = None,
    **_: Any,
) -> str:
    """Slash-command handler; operates only on verified host command identity."""
    text = (raw_args or "").strip()
    if not text or text.lower() in {"help", "--help", "-h"}:
        return _USAGE
    parsed, error = _parse_command(text)
    if parsed is None:
        return error
    if parsed["command"] == "help":
        return _USAGE
    active_ctx = ctx if ctx is not None else _CTX.get("ctx")
    sessions = getattr(active_ctx, "sessions", None) if active_ctx is not None else None
    identity_fn = getattr(sessions, "command_identity", None)
    if not callable(identity_fn):
        return _NOT_VERIFIED_API
    target_kind = parsed.get("target_kind") or "session"
    target_id = parsed.get("target_id")
    if target_kind == "project" and target_id is None:
        identity, target_id, resolve_error = _resolve_bare_project(identity_fn, session_id)
        if identity is None:
            return resolve_error
    else:
        if target_kind == "session" and not target_id:
            sid = session_id.strip() if isinstance(session_id, str) else ""
            if not sid:
                return _INVALID_TARGET
            target_id = sid
        try:
            identity = identity_fn(
                target_session_id=target_id if target_kind == "session" else None,
                target_project_id=target_id if target_kind == "project" else None,
            )
        except Exception:
            return _NOT_AUTHORIZED
    require_mutation = parsed["command"] in ("apply", "release")
    info, auth_error = _authorize(
        identity, require_mutation=require_mutation, target_kind=target_kind,
        target_id=target_id, current_session_id=session_id,
    )
    if info is None:
        return auth_error
    if parsed["command"] == "status":
        return _cmd_status(info, now=now, home=home)
    if parsed["command"] == "apply":
        return _cmd_apply(parsed, info, now=now, home=home)
    return _cmd_release(info, now=now, home=home)


def register_command(ctx: Any) -> Any:
    """Install context and register the slash command through the plugin API."""
    install(ctx)
    register = getattr(ctx, "register_command", None)
    if not callable(register):
        return None
    return register(
        "agy-reserve",
        handle_command,
        description="Inspect, apply or release an explicit timed Antigravity reservation",
        args_hint="<status|apply|release>",
    )
