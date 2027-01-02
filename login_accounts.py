"""Login selection for multi-account Antigravity (agy) sessions.

Named logins are operator-configured directories passed to the unmodified CLI
(``agy acp --gemini-dir <abs>`` / top-level ``agy --gemini_dir=<abs>``). The
``default`` login keeps the legacy unflagged real-HOME behaviour and adds no
flags. Configuration lives under ``plugins.entries.hermes-agy.accounts``.

Selection reads only the model-routing monitor's v1 state projection
(``<HERMES_HOME>/plugin-data/model-routing/state.json`` ->
``state['agy_accounts']``); it never imports the meter, never probes a
provider, and never reads credentials. A pinned session resolves its stored
login identity without ranking; a new assignment ranks eligible configured
logins by priority tier, then health, weekly pace, bottleneck remaining and a
stable per-session tie spread.

An account marked ``reserve: true`` is an explicit-use reserve: it is never
part of automatic ranking. It may only be selected (new or pinned) when the
host supplies an ``authority_scope`` carrying exactly one active, unrevoked,
time-limited grant for this login that matches the work's trusted profile and
project or single-session scope at ``now``. The selector does not persist,
create or authenticate grants; the host/authority owns the durable grant
record and work identity.

``decide_turn_login`` is the small upstream turn-start decision built on
``select_login``. Precedence: an active exclusive grant covering the work
(which may temporarily override a preexisting ordinary binding) wins; a
verified project owner (or manager with strict per-session opt-in, unless
opted out) may fall back to an unreserved reserve on confirmed ordinary
exhaustion or a genuine trusted quota-wall event, keeping the stored ordinary
assignment separate as a temporary override; otherwise ordinary selection
runs unchanged. Active owner overrides return on confirmed ordinary recovery
and never oscillate on unknown data; a reservation ending returns safely
without creating a fresh automatic override.

Any reserve use (new selection, pin, grant or prior override) requires a
complete, self-consistent authoritative snapshot supplied by the host
(``authority_scope``: non-empty profile_id/project_id/session_id matching the
request, an explicit ``grants`` list, optional ``valid_until``/``expires_at``
lease, structurally valid grants whose profile and roots match the snapshot
and configured logins). Missing, malformed, inconsistent or expired snapshot
state never means an empty reservation list; the reserve is refused.
Automatic fallback additionally requires separate explicit evidence that the
work is permitted for cross-account use (``cross_account_permission`` in the
snapshot, matching profile/project and optional session id, independent of
role); without it a quota wall never moves work to another subscription.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hermes_cli.config import load_config_readonly

try:
    from .errors import LoginUnavailable
    from .model_catalog import base_model_id, root_id_for_gemini_dir
except ImportError:  # Loaded as a top-level module (tests, flat plugin dir).
    from errors import LoginUnavailable
    from model_catalog import base_model_id, root_id_for_gemini_dir

__all__ = [
    "DEFAULT_LOGIN",
    "DEFAULT_LOGIN_ID",
    "InvalidAccountsConfigError",
    "Login",
    "LoginUnavailable",
    "MAX_FUTURE_SKEW_S",
    "TurnDecision",
    "accounts_configured",
    "configured_logins",
    "decide_turn_login",
    "entry_is_fresh",
    "load_accounts_state",
    "login_label",
    "pool_for_model",
    "select_login",
]

MAX_FUTURE_SKEW_S = 300.0

DEFAULT_LOGIN_ID = "default"
_LOGIN_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
_MAX_LABEL_LEN = 64
_ALLOWED_ACCOUNT_KEYS = frozenset({"label", "priority", "gemini_dir", "reserve"})
_PLUGIN_NAME = "hermes-agy"
_MISSING = object()

_REFRESH_INSTRUCTIONS = (
    "No fresh Antigravity login usage data is available. Refresh the usage meter "
    "(run 'hermes model-routing collect' or use the usage meter's Refresh action) "
    "and retry."
)
_REASON_PRIORITY = {"weekly": 0, "5h": 1, "quota": 2, "signed_out": 3, "missing": 4, "unknown": 5}


@dataclass(frozen=True)
class Login:
    """One configured or legacy Antigravity login identity."""

    id: str
    label: str
    root_id: str
    gemini_dir: str | None
    reserve: bool = False

    def acp_args(self) -> tuple[str, ...]:
        """Flags appended after ``agy acp``; legacy default adds none."""
        if self.gemini_dir is None:
            return ()
        return ("--gemini-dir", self.gemini_dir)

    def cli_args(self) -> tuple[str, ...]:
        """Top-level flags placed before ``agy <command>``; default adds none."""
        if self.gemini_dir is None:
            return ()
        return (f"--gemini_dir={self.gemini_dir}",)


DEFAULT_LOGIN = Login(
    id=DEFAULT_LOGIN_ID,
    label=DEFAULT_LOGIN_ID,
    root_id=DEFAULT_LOGIN_ID,
    gemini_dir=None,
)


class InvalidAccountsConfigError(LoginUnavailable):
    """``plugins.entries.hermes-agy.accounts`` is present but malformed."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            "unknown",
            "",
            None,
            message=(
                "Invalid plugins.entries.hermes-agy.accounts configuration: "
                f"{detail}. Refusing to fall back to the unflagged default login."
            ),
        )
        self.code = "login_accounts_invalid"


@dataclass(frozen=True)
class _Account:
    login: Login
    priority: int
    index: int


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _plugin_entry(config: dict[str, Any] | None = None) -> dict[str, Any]:
    if config is None:
        try:
            config = load_config_readonly()
        except (Exception, SystemExit):
            return {}
    if not isinstance(config, Mapping):
        raise InvalidAccountsConfigError("config root must be a mapping")
    plugins = config.get("plugins")
    if "plugins" in config and plugins is not None and not isinstance(plugins, Mapping):
        raise InvalidAccountsConfigError("plugins must be a mapping")
    entries = plugins.get("entries") if isinstance(plugins, Mapping) else None
    if isinstance(plugins, Mapping) and "entries" in plugins and entries is not None and not isinstance(entries, Mapping):
        raise InvalidAccountsConfigError("plugins.entries must be a mapping")
    entry = entries.get(_PLUGIN_NAME) if isinstance(entries, Mapping) else None
    if isinstance(entries, Mapping) and _PLUGIN_NAME in entries and entry is not None and not isinstance(entry, Mapping):
        raise InvalidAccountsConfigError("plugins.entries.hermes-agy must be a mapping")
    if entry is None:
        return {}
    for nested_key in ("config", "settings"):
        nested = entry.get(nested_key)
        if nested_key in entry and nested is not None and not isinstance(nested, Mapping):
            raise InvalidAccountsConfigError(
                f"plugins.entries.hermes-agy.{nested_key} must be a mapping"
            )
    return entry


def _raw_accounts(config: Mapping[str, Any] | None = None) -> Any:
    entry = _plugin_entry(config)
    for container in (entry, entry.get("config"), entry.get("settings")):
        if isinstance(container, Mapping) and "accounts" in container:
            return container.get("accounts")
    return _MISSING


def accounts_configured(config: Mapping[str, Any] | None = None) -> bool:
    """True when accounts may be configured (valid, or malformed so callers fail closed)."""
    try:
        raw = _raw_accounts(config)
    except InvalidAccountsConfigError:
        return True
    if raw is _MISSING or raw is None:
        return False
    if isinstance(raw, (dict, list, tuple, str)) and len(raw) == 0:
        return False
    return True


def _safe_id(value: Any) -> str:
    return value if isinstance(value, str) and _LOGIN_ID_RE.fullmatch(value) else "<invalid>"


def login_label(login_id: str, config: Mapping[str, Any] | None = None) -> str:
    """Safe public display alias for one login ID; never raises.

    Returns the configured ``label`` (defaulting to the ID), ``"default"`` for
    the legacy unflagged login, and ``""`` for an unknown ID or invalid/absent
    multi-login configuration. Never returns a directory, hash or raw config.
    """
    if not isinstance(login_id, str) or not login_id.strip():
        return ""
    wanted = login_id.strip()
    try:
        accounts = _parse_accounts(config)
    except InvalidAccountsConfigError:
        return ""
    if accounts is None:
        return DEFAULT_LOGIN_ID if wanted == DEFAULT_LOGIN_ID else ""
    for account in accounts:
        if account.login.id == wanted:
            return account.login.label
    return DEFAULT_LOGIN_ID if wanted == DEFAULT_LOGIN_ID else ""


def _parse_accounts(config: Mapping[str, Any] | None) -> tuple[_Account, ...] | None:
    """Return configured accounts in declaration order, or ``None`` when unconfigured."""
    raw = _raw_accounts(config)
    if raw is _MISSING or raw is None:
        return None
    if isinstance(raw, (dict, list, tuple, str)) and len(raw) == 0:
        return None
    if not isinstance(raw, Mapping):
        raise InvalidAccountsConfigError("accounts must be a mapping of login IDs to settings")
    accounts: list[_Account] = []
    seen_dirs: set[str] = set()
    seen_real: set[str] = set()
    default_gemini = os.path.normpath(os.path.join(os.path.expanduser("~"), ".gemini"))
    default_gemini_real = os.path.realpath(default_gemini)
    for index, (raw_id, raw_spec) in enumerate(raw.items()):
        if not isinstance(raw_id, str) or not _LOGIN_ID_RE.fullmatch(raw_id):
            raise InvalidAccountsConfigError(
                "an account id is not a safe login ID (must match [a-z][a-z0-9_-]{0,47})"
            )
        login_id = raw_id
        if not isinstance(raw_spec, Mapping):
            raise InvalidAccountsConfigError(f"account '{login_id}' must be a mapping")
        extra = sorted(str(key) for key in raw_spec.keys() if key not in _ALLOWED_ACCOUNT_KEYS)
        if extra:
            raise InvalidAccountsConfigError(
                f"account '{login_id}' has unsupported keys: {', '.join(extra)}"
            )

        label = login_id
        if "label" in raw_spec and raw_spec.get("label") is not None:
            raw_label = raw_spec.get("label")
            if not isinstance(raw_label, str):
                raise InvalidAccountsConfigError(f"account '{login_id}' label must be a string")
            label = raw_label.strip()
            if (
                not label
                or len(label) > _MAX_LABEL_LEN
                or "@" in label
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in label)
            ):
                raise InvalidAccountsConfigError(
                    f"account '{login_id}' label must be a short public alias (no email or control characters)"
                )

        priority = 0
        if "priority" in raw_spec and raw_spec.get("priority") is not None:
            raw_priority = raw_spec.get("priority")
            if (
                isinstance(raw_priority, bool)
                or not isinstance(raw_priority, int)
                or raw_priority < 0
            ):
                raise InvalidAccountsConfigError(
                    f"account '{login_id}' priority must be a nonnegative integer"
                )
            priority = raw_priority

        reserve = False
        if "reserve" in raw_spec:
            raw_reserve = raw_spec.get("reserve")
            if not isinstance(raw_reserve, bool):
                raise InvalidAccountsConfigError(
                    f"account '{login_id}' reserve must be a boolean"
                )
            reserve = raw_reserve

        raw_dir = raw_spec.get("gemini_dir", _MISSING)
        if login_id == DEFAULT_LOGIN_ID:
            if raw_dir is not _MISSING and raw_dir is not None:
                raise InvalidAccountsConfigError(
                    "account 'default' is the unflagged real-HOME login and must not supply gemini_dir"
                )
            default_login = Login(
                id=DEFAULT_LOGIN_ID,
                label=label,
                root_id=DEFAULT_LOGIN_ID,
                gemini_dir=None,
                reserve=reserve,
            )
            accounts.append(_Account(login=default_login, priority=priority, index=index))
            continue

        if (
            raw_dir is _MISSING
            or not isinstance(raw_dir, str)
            or not raw_dir.strip()
            or "\x00" in raw_dir
            or not os.path.isabs(raw_dir)
        ):
            raise InvalidAccountsConfigError(
                f"account '{login_id}' requires an absolute gemini_dir directory"
            )
        normalized = os.path.normpath(raw_dir)
        real = os.path.realpath(normalized)
        if normalized == default_gemini or real == default_gemini_real:
            raise InvalidAccountsConfigError(
                f"account '{login_id}' gemini_dir must not be the unflagged default ~/.gemini directory"
            )
        if normalized in seen_dirs or real in seen_real:
            raise InvalidAccountsConfigError(
                f"account '{login_id}' gemini_dir duplicates another account's directory"
            )
        seen_dirs.add(normalized)
        seen_real.add(real)
        login = Login(
            id=login_id,
            label=label,
            root_id=root_id_for_gemini_dir(normalized),
            gemini_dir=normalized,
            reserve=reserve,
        )
        accounts.append(_Account(login=login, priority=priority, index=index))
    return tuple(accounts)


# ---------------------------------------------------------------------------
# Meter state projection
# ---------------------------------------------------------------------------


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:
        raw = os.environ.get("HERMES_HOME") or ""
        return Path(raw) if raw else Path(os.path.expanduser("~")) / ".hermes"


def _default_state_path() -> Path:
    return _hermes_home() / "plugin-data" / "model-routing" / "state.json"


def load_accounts_state(state_path: Path | str | None = None) -> dict[str, Any] | None:
    """Read the monitor's v1 ``agy_accounts`` projection, or ``None`` when unusable."""
    path = Path(state_path) if state_path is not None else _default_state_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    block = raw.get("agy_accounts")
    if not isinstance(block, dict):
        return None
    schema = block.get("schema")
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != 1:
        return None
    stale = block.get("stale_after_s")
    if isinstance(stale, bool) or not isinstance(stale, (int, float)):
        return None
    try:
        stale_float = float(stale)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(stale_float) or stale_float < 0:
        return None
    accounts = block.get("accounts")
    if not isinstance(accounts, dict):
        return None
    return block


def configured_logins(config: Mapping[str, Any] | None = None) -> tuple[Login, ...]:
    """Configured logins in declaration order; empty when unconfigured, raises when invalid."""
    accounts = _parse_accounts(config)
    if accounts is None:
        return ()
    return tuple(account.login for account in accounts)


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) and value.bit_length() > 1024:
        return None
    if not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def entry_is_fresh(
    entry: Mapping[str, Any], stale_after_s: float, now: datetime | None = None
) -> bool:
    """Fresh observed_at within ``stale_after_s``; rejects readings >300s in the future."""
    observed = _parse_iso(entry.get("observed_at"))
    if observed is None:
        return False
    now_dt = _coerce_now(now)
    age = (now_dt - observed).total_seconds()
    if age < -MAX_FUTURE_SKEW_S:
        return False
    return age <= stale_after_s


def _is_fresh(entry: Mapping[str, Any], stale_after_s: float, now: datetime) -> bool:
    return entry_is_fresh(entry, stale_after_s, now)


def _reset_passed(reset_at: Any, now: datetime) -> bool:
    parsed = _parse_iso(reset_at)
    return parsed is not None and parsed <= now


def _coerce_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    return now if now.tzinfo else now.replace(tzinfo=UTC)


def pool_for_model(model: str | None) -> str | None:
    """Return the Antigravity quota pool that serves this base model, or ``None``."""
    base = base_model_id(model).casefold()
    if not base:
        return None
    if base.startswith("gemini"):
        return "agy-gemini"
    if base.startswith("claude") or base.startswith("gpt"):
        return "agy-3p"
    return None


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_login(
    model: str,
    *,
    binding: dict[str, Any] | None = None,
    pinned: bool = False,
    session_id: str = "",
    profile_id: str = "",
    project_id: str | None = "",
    config: dict[str, Any] | None = None,
    state_path: Path | str | None = None,
    now: datetime | None = None,
    authority_scope: Mapping[str, Any] | None = None,
) -> Login:
    """Choose the Antigravity login for ``model``.

    - Unconfigured accounts return the unflagged legacy default.
    - ``pinned=True`` resolves the binding's exact stored identity (legacy
      bindings resolve to default) and never ranks; removed named logins or a
      changed root identity fail closed with ``LoginUnavailable('missing')``.
      Stale or missing meter data never blocks a pinned login; a fresh reading
      showing sign-out, weekly or 5-hour exhaustion does.
    - Unpinned selection ranks fresh, eligible logins supporting the model in
      its own pool: priority ascending, then healthy before hot, then weekly
      pace, then bottleneck remaining, then a stable per-session tie spread.
    - Accounts marked ``reserve: true`` are excluded from automatic ranking
      unless ``authority_scope`` supplies exactly one active, unrevoked,
      time-limited grant matching this login's identity and the work's
      trusted profile plus project/session scope at ``now``. In-scope work
      uses the granted reserve (no fallback to ordinary logins if it is
      unusable); out-of-scope or unverifiable work never does.
    """
    accounts = _parse_accounts(config)
    base = base_model_id(model)
    now_dt = _coerce_now(now)

    if accounts is None:
        if pinned and isinstance(binding, Mapping):
            login_id = binding.get("login_id")
            root_id = binding.get("login_root_id")
            named = isinstance(login_id, str) and login_id.strip() not in ("", DEFAULT_LOGIN_ID)
            odd_root = (
                isinstance(root_id, str)
                and root_id.strip() not in ("", DEFAULT_LOGIN_ID)
            )
            if named or odd_root:
                raise LoginUnavailable(
                    "missing",
                    login_id=login_id.strip() if isinstance(login_id, str) else "",
                )
        return DEFAULT_LOGIN

    state = load_accounts_state(state_path)

    if pinned:
        login = _resolve_pinned(accounts, binding)
        reason = _snapshot_reason(
            authority_scope,
            accounts=accounts,
            profile_id=profile_id,
            project_id=project_id,
            session_id=session_id,
            now=now_dt,
        )
        if login.reserve:
            if reason:
                raise _reserve_refusal(login, reason)
            if not _reserve_authorization(login, authority_scope, now_dt):
                raise _reserve_refusal(login, "this work has no active matching grant")
        elif not reason:
            covering, reserved, _expires = _reserve_grant_info(
                login, authority_scope, now_dt
            )
            if reserved and not covering:
                raise _reserve_refusal(
                    login,
                    "an active reservation on this login root does not match "
                    "this work or its login identity",
                )
        elif _active_grant_barrier(login, authority_scope, now_dt):
            raise _reserve_refusal(
                login,
                "an active reservation on this login root could not be verified "
                "for this work",
            )
        if state is not None:
            _check_pinned_availability(login, base, state, now_dt)
        return login

    if state is None:
        raise LoginUnavailable("unknown", "", None, message=_REFRESH_INSTRUCTIONS)
    return _choose_unpinned(
        accounts,
        base,
        state,
        session_id,
        now_dt,
        profile_id=profile_id,
        project_id=project_id,
        authority_scope=authority_scope,
    )


def _legacy_default(accounts: tuple[_Account, ...]) -> Login:
    for account in accounts:
        if account.login.id == DEFAULT_LOGIN_ID:
            return account.login
    return DEFAULT_LOGIN


def _resolve_pinned(
    accounts: tuple[_Account, ...], binding: Any
) -> Login:
    legacy_default = _legacy_default(accounts)
    if not isinstance(binding, Mapping):
        return legacy_default
    raw_id = binding.get("login_id")
    raw_root = binding.get("login_root_id")
    login_id = raw_id.strip() if isinstance(raw_id, str) else ""
    root_id = raw_root.strip() if isinstance(raw_root, str) else ""
    if not login_id and not root_id:
        return legacy_default
    if not login_id:
        if root_id == DEFAULT_LOGIN_ID:
            return legacy_default
        raise LoginUnavailable("missing", "")
    if login_id == DEFAULT_LOGIN_ID:
        if root_id and root_id != DEFAULT_LOGIN_ID:
            raise LoginUnavailable("missing", login_id=DEFAULT_LOGIN_ID)
        return legacy_default
    account = next((item for item in accounts if item.login.id == login_id), None)
    if account is None:
        raise LoginUnavailable("missing", login_id=login_id)
    if not root_id or root_id != account.login.root_id:
        raise LoginUnavailable("missing", login_id=login_id)
    return account.login


def _check_pinned_availability(
    login: Login, base: str, state: Mapping[str, Any], now: datetime
) -> None:
    entries = state.get("accounts")
    entry = entries.get(login.id) if isinstance(entries, Mapping) else None
    if not isinstance(entry, Mapping):
        return
    if entry.get("root_id") != login.root_id:
        return
    if not _is_fresh(entry, float(state["stale_after_s"]), now):
        return
    status = entry.get("status")
    if status == "signed_out":
        raise LoginUnavailable("signed_out", login_id=login.id)
    if status != "ok":
        return
    pool_id = pool_for_model(base)
    if pool_id is None:
        return
    pools = entry.get("pools")
    pool = pools.get(pool_id) if isinstance(pools, Mapping) else None
    if not isinstance(pool, Mapping):
        return
    weekly_left = _number(pool.get("weekly_left"))
    short_left = _number(pool.get("short_left"))
    weekly_reset = pool.get("weekly_reset_at") if isinstance(pool.get("weekly_reset_at"), str) else None
    short_reset = pool.get("short_reset_at") if isinstance(pool.get("short_reset_at"), str) else None
    weekly_expired = _reset_passed(weekly_reset, now)
    short_expired = _reset_passed(short_reset, now)
    # Only an actual zero (or sign-out above) interrupts a pinned login; health
    # labels such as "benched" are new-work policy, not exhaustion.
    if weekly_left is not None and weekly_left <= 0.0 and not weekly_expired:
        raise LoginUnavailable(
            "weekly",
            login_id=login.id,
            reset_at=weekly_reset,
        )
    if short_left is not None and short_left <= 0.0 and not short_expired:
        raise LoginUnavailable(
            "5h",
            login_id=login.id,
            reset_at=short_reset,
        )


def _choose_unpinned(
    accounts: tuple[_Account, ...],
    base: str,
    state: Mapping[str, Any],
    session_id: str,
    now: datetime,
    *,
    profile_id: str = "",
    project_id: str | None = "",
    authority_scope: Mapping[str, Any] | None = None,
) -> Login:
    pool_id = pool_for_model(base)
    entries = state.get("accounts")
    if not isinstance(entries, Mapping):
        entries = {}
    stale_after = float(state["stale_after_s"])
    snapshot_valid = not _snapshot_reason(
        authority_scope,
        accounts=accounts,
        profile_id=profile_id,
        project_id=project_id,
        session_id=session_id,
        now=now,
    )

    ordinary: list[_Account] = []
    granted_reserves: list[_Account] = []
    for account in accounts:
        covering = False
        reserved = False
        if snapshot_valid:
            covering, reserved, _expires = _reserve_grant_info(
                account.login, authority_scope, now
            )
        elif not account.login.reserve:
            reserved = _active_grant_barrier(account.login, authority_scope, now)
        if account.login.reserve:
            if covering:
                granted_reserves.append(account)
        elif covering:
            # Active matching reservation on an ordinary/reclassified login.
            granted_reserves.append(account)
        elif reserved:
            # Active granted root not matching this work: never free ordinary.
            continue
        else:
            ordinary.append(account)

    if len(granted_reserves) > 1:
        raise LoginUnavailable(
            "unknown",
            "",
            None,
            message=(
                "Multiple reserved Antigravity logins have active grants for this work; "
                "refusing to choose automatically."
            ),
        )
    if granted_reserves:
        account = granted_reserves[0]
        failure, _pool = _evaluate_account(
            account, base, pool_id, entries, stale_after, now
        )
        if failure is not None:
            raise _failure_error([(account.login.id, failure[0], failure[1])])
        return account.login

    ranked: list[tuple[tuple[Any, ...], Login]] = []
    failures: list[tuple[str, str, str | None]] = []

    for account in ordinary:
        failure, pool = _evaluate_account(
            account, base, pool_id, entries, stale_after, now
        )
        if failure is not None:
            failures.append((account.login.id, failure[0], failure[1]))
            continue
        assert pool is not None
        ranked.append((_rank_key(account, pool, session_id, now), account.login))

    if ranked:
        ranked.sort(key=lambda item: item[0])
        return ranked[0][1]

    raise _failure_error(failures)


def _evaluate_account(
    account: _Account,
    base: str,
    pool_id: str | None,
    entries: Mapping[str, Any],
    stale_after: float,
    now: datetime,
) -> tuple[tuple[str, str | None] | None, Mapping[str, Any] | None]:
    login = account.login
    entry = entries.get(login.id)
    failure: tuple[str, str | None] | None = None
    pool: Mapping[str, Any] | None = None
    if not isinstance(entry, Mapping):
        failure = ("unknown", None)
    elif entry.get("root_id") != login.root_id:
        failure = ("unknown", None)
    else:
        status = entry.get("status")
        if status == "signed_out":
            failure = ("signed_out", None)
        elif status != "ok":
            failure = ("unknown", None)
        elif not _is_fresh(entry, stale_after, now):
            failure = ("unknown", None)
        else:
            models = entry.get("models")
            if not isinstance(models, list) or not models:
                failure = ("unknown", None)
            else:
                supported = {
                    base_model_id(item).casefold()
                    for item in models
                    if isinstance(item, str)
                }
                if not base or base.casefold() not in supported:
                    failure = ("unknown", None)
            if failure is None:
                if pool_id is None:
                    failure = ("unknown", None)
                else:
                    pools = entry.get("pools")
                    candidate = pools.get(pool_id) if isinstance(pools, Mapping) else None
                    if not isinstance(candidate, Mapping):
                        failure = ("unknown", None)
                    else:
                        pool = candidate
                        failure = _classify_pool_exhaustion(pool, now)
                        if failure is None and (
                            pool.get("eligible") is not True
                            or pool.get("health") not in ("ok", "hot")
                        ):
                            failure = _classify_ineligible(pool, now)
    return (failure, pool)


# ---------------------------------------------------------------------------
# Explicit-use reserve authorization
# ---------------------------------------------------------------------------


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _reserve_grant_info(
    login: Login, authority_scope: Any, now: datetime
) -> tuple[bool, bool, str | None]:
    """Return ``(covering, reserved, expires_at)`` for one login root.

    Grants are identified by account directory root, so a stale/renamed login
    ID sharing this root still reserves it exclusively (barrier) even though it
    cannot authorize the renamed login. ``covering`` requires the single active
    grant to match this login ID and root as well as profile/scope.
    """
    if not isinstance(authority_scope, Mapping):
        return (False, False, None)
    raw_grants = authority_scope.get("grants")
    if not isinstance(raw_grants, (list, tuple)):
        return (False, False, None)
    profile_id = _clean_text(authority_scope.get("profile_id"))
    session_id = _clean_text(authority_scope.get("session_id"))
    project_id = _clean_text(authority_scope.get("project_id"))
    related: list[dict[str, str]] = []
    for raw in raw_grants:
        if not isinstance(raw, Mapping):
            return (False, True, None)
        raw_login_id = raw.get("login_id")
        if not isinstance(raw_login_id, str) or not raw_login_id.strip():
            return (False, True, None)
        login_id = raw_login_id.strip()
        grant_root = _clean_text(raw.get("login_root_id"))
        grant_profile = _clean_text(raw.get("profile_id"))
        scope_kind = raw.get("scope_kind")
        scope_id = _clean_text(raw.get("scope_id"))
        granted_at = _parse_iso(raw.get("granted_at"))
        expires_at = _parse_iso(raw.get("expires_at"))
        revoked_raw = raw.get("revoked_at")
        if revoked_raw is None:
            revoked_at = None
        else:
            revoked_at = _parse_iso(revoked_raw)
            if revoked_at is None:
                return (False, True, None)
        if (
            not grant_root
            or not grant_profile
            or scope_kind not in ("project", "session")
            or not scope_id
            or granted_at is None
            or expires_at is None
            or expires_at <= granted_at
        ):
            return (False, True, None)
        if not (granted_at <= now < expires_at and (revoked_at is None or revoked_at > now)):
            continue
        if grant_root == login.root_id or login_id == login.id:
            raw_expires = raw.get("expires_at")
            related.append(
                {
                    "login_id": login_id,
                    "login_root_id": grant_root,
                    "profile_id": grant_profile,
                    "scope_kind": scope_kind,
                    "scope_id": scope_id,
                    "expires_at": raw_expires
                    if isinstance(raw_expires, str)
                    else expires_at.isoformat(),
                }
            )
    if not related:
        return (False, False, None)
    if len(related) != 1:
        return (False, True, None)
    grant = related[0]
    expires = grant["expires_at"]
    if grant["login_root_id"] != login.root_id:
        return (False, True, expires)
    if grant["login_id"] != login.id:
        # Unknown/renamed login ID sharing the root: exclusive barrier only,
        # never authorization (no remap-by-guess).
        return (False, True, expires)
    if not profile_id or not session_id:
        return (False, True, expires)
    if grant["profile_id"] != profile_id:
        return (False, True, expires)
    if grant["scope_kind"] == "project":
        covering = bool(project_id) and grant["scope_id"] == project_id
    else:
        covering = grant["scope_id"] == session_id
    return (covering, True, expires)


def _reserve_authorization(login: Login, authority_scope: Any, now: datetime) -> bool:
    """True only for exactly one active matching grant at ``now``."""
    covering, _reserved, _expires = _reserve_grant_info(login, authority_scope, now)
    return covering


def _active_grant_barrier(login: Login, authority_scope: Any, now: datetime) -> bool:
    """True when a structurally valid active grant names this root or login ID.

    Used when the snapshot itself is invalid/expired: it cannot authorize, but
    an active row still prevents treating this root/login as free.
    """
    if not isinstance(authority_scope, Mapping):
        return False
    raw_grants = authority_scope.get("grants")
    if not isinstance(raw_grants, (list, tuple)):
        return False
    for raw in raw_grants:
        if not isinstance(raw, Mapping):
            continue
        login_id = _clean_text(raw.get("login_id"))
        grant_root = _clean_text(raw.get("login_root_id"))
        grant_profile = _clean_text(raw.get("profile_id"))
        scope_kind = raw.get("scope_kind")
        scope_id = _clean_text(raw.get("scope_id"))
        granted_at = _parse_iso(raw.get("granted_at"))
        expires_at = _parse_iso(raw.get("expires_at"))
        revoked_raw = raw.get("revoked_at")
        if revoked_raw is None:
            revoked_at = None
        else:
            revoked_at = _parse_iso(revoked_raw)
            if revoked_at is None:
                continue
        if (
            not login_id
            or not grant_root
            or not grant_profile
            or scope_kind not in ("project", "session")
            or not scope_id
            or granted_at is None
            or expires_at is None
            or expires_at <= granted_at
        ):
            continue
        if not (granted_at <= now < expires_at and (revoked_at is None or revoked_at > now)):
            continue
        if grant_root == login.root_id:
            return True
    return False


def _snapshot_reason(
    authority_scope: Any,
    *,
    accounts: tuple[_Account, ...],
    profile_id: str,
    project_id: str | None,
    session_id: str,
    now: datetime,
) -> str:
    """Return a refusal reason unless the authoritative snapshot is complete.

    Mandatory for any reserve use: mapping with non-empty matching
    profile_id/project_id/session_id, explicit ``grants`` list (missing/None/
    non-list is unverifiable, never empty), structurally valid grants whose
    profile matches the snapshot and roots match configured logins, optional
    unexpired ``valid_until``/``expires_at`` lease. Returns "" when valid.
    """
    if not isinstance(authority_scope, Mapping):
        return "authoritative reservation/session snapshot is missing"
    req_session = _clean_text(session_id)
    if not req_session:
        return "requesting session identity is missing"
    req_profile = _clean_text(profile_id)
    if not req_profile:
        return "requesting profile identity is missing"
    if project_id is None:
        req_project_absent = True
        req_project = ""
    elif isinstance(project_id, str) and project_id.strip():
        req_project_absent = False
        req_project = project_id.strip()
    else:
        return "requesting project identity is missing or invalid"
    snap_profile = _clean_text(authority_scope.get("profile_id"))
    snap_session = _clean_text(authority_scope.get("session_id"))
    if "project_id" not in authority_scope:
        return "authoritative snapshot project identity is missing"
    raw_project = authority_scope.get("project_id")
    project_absent = raw_project is None
    if project_absent:
        snap_project = ""
    elif isinstance(raw_project, str) and raw_project.strip():
        snap_project = raw_project.strip()
    else:
        return "authoritative snapshot project identity is incomplete"
    if not snap_profile or not snap_session:
        return "authoritative snapshot identity is incomplete"
    if snap_session != req_session:
        return "authoritative snapshot session does not match the requesting session"
    if req_profile != snap_profile:
        return "authoritative snapshot profile does not match the requesting profile"
    if project_absent:
        if not req_project_absent:
            return (
                "authoritative snapshot reports no project but the requesting "
                "work has a project"
            )
    else:
        if req_project_absent or not req_project:
            return (
                "requesting project identity is missing for a project reservation"
            )
        if req_project != snap_project:
            return "authoritative snapshot project does not match the requesting project"
    for key in ("valid_until", "expires_at"):
        if key in authority_scope and authority_scope.get(key) is not None:
            parsed = _parse_iso(authority_scope.get(key))
            if parsed is None:
                return f"authoritative snapshot {key} is malformed"
            if parsed <= now:
                return "authoritative snapshot is expired"
    if "grants" not in authority_scope:
        return "authoritative snapshot grant state is missing"
    raw_grants = authority_scope.get("grants")
    if not isinstance(raw_grants, (list, tuple)):
        return "authoritative snapshot grant state is malformed"
    accounts_by_id = {item.login.id: item.login for item in accounts}
    for raw in raw_grants:
        if not isinstance(raw, Mapping):
            return "authoritative snapshot contains a malformed grant"
        grant_login_id = _clean_text(raw.get("login_id"))
        grant_root = _clean_text(raw.get("login_root_id"))
        grant_profile = _clean_text(raw.get("profile_id"))
        scope_kind = raw.get("scope_kind")
        scope_id = _clean_text(raw.get("scope_id"))
        granted_at = _parse_iso(raw.get("granted_at"))
        expires_at = _parse_iso(raw.get("expires_at"))
        revoked_raw = raw.get("revoked_at")
        revoked_ok = (
            True if revoked_raw is None else _parse_iso(revoked_raw) is not None
        )
        if (
            not grant_login_id
            or not grant_root
            or not grant_profile
            or grant_profile != snap_profile
            or scope_kind not in ("project", "session")
            or not scope_id
            or granted_at is None
            or expires_at is None
            or expires_at <= granted_at
            or not revoked_ok
        ):
            return "authoritative snapshot contains an inconsistent or malformed grant"
        login = accounts_by_id.get(grant_login_id)
        if login is not None and grant_root != login.root_id:
            return "authoritative snapshot grant root does not match the configured login"
    return ""


def _cross_account_permitted(
    authority_scope: Any, *, profile_id: str, project_id: str, session_id: str
) -> bool:
    """Separate explicit cross-account-use permission, independent of role."""
    if not isinstance(authority_scope, Mapping):
        return False
    permission = authority_scope.get("cross_account_permission")
    if not isinstance(permission, Mapping):
        return False
    if permission.get("permitted") is not True:
        return False
    perm_profile = _clean_text(permission.get("profile_id"))
    perm_project = _clean_text(permission.get("project_id"))
    if not perm_profile or perm_profile != _clean_text(profile_id):
        return False
    if not perm_project or perm_project != _clean_text(project_id):
        return False
    if "session_id" in permission and permission.get("session_id") is not None:
        perm_session = _clean_text(permission.get("session_id"))
        if not perm_session or perm_session != _clean_text(session_id):
            return False
    return True


def _reserve_refusal(login: Login, reason: str) -> LoginUnavailable:
    return LoginUnavailable(
        "unknown",
        login_id=login.id,
        message=(
            f"Antigravity login '{login.id}' is reserved and cannot be used for this "
            f"work: {reason}. Refusing to use the reserve or fall back to another login."
        ),
    )


def _reserve_denied(login: Login) -> LoginUnavailable:
    return _reserve_refusal(login, "this work has no active matching grant")


@dataclass(frozen=True)
class TurnDecision:
    """Effective login for the next turn plus temporary-override bookkeeping."""

    login: Login
    source: str
    override: dict[str, str] | None
    notice: str


def _binding_has_assignment(binding: Any) -> bool:
    if not isinstance(binding, Mapping):
        return False
    for key in ("login_id", "login_root_id", "acp_session_id", "session_id"):
        value = binding.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _login_id_of(value: Any) -> str:
    if isinstance(value, Mapping):
        return _clean_text(value.get("login_id"))
    if isinstance(value, str):
        return value.strip()
    return _clean_text(getattr(value, "id", ""))


def _gateway_fallback_eligible(gateway: Any) -> bool:
    """Trusted gateway role eligibility for automatic reserve fallback.

    Verified project owners are eligible by default; managers only with a
    strict boolean per-session ``opt_in``. A strict boolean ``opt_out`` wins
    for both. Unverified, unknown and non-owner/manager roles (workers,
    reviewers, cron, subagents, detached, background, branches claiming owner
    in untrusted fields) are never eligible.
    """
    if not isinstance(gateway, Mapping):
        return False
    if gateway.get("verified") is not True:
        return False
    opt_out = gateway.get("opt_out")
    if opt_out is not None and not isinstance(opt_out, bool):
        return False
    if opt_out is True:
        return False
    role = gateway.get("role")
    if not isinstance(role, str):
        return False
    role = role.strip().lower()
    if role == "owner":
        return True
    if role == "manager":
        return gateway.get("opt_in") is True
    return False


def _require_ordinary(
    login: Login | None, error: LoginUnavailable | None
) -> Login:
    if login is not None:
        return login
    if error is not None:
        raise error
    raise LoginUnavailable("unknown", "", None, message=_REFRESH_INSTRUCTIONS)


def _ordinary_state(
    model: str,
    base: str,
    accounts: tuple[_Account, ...],
    state: Mapping[str, Any] | None,
    *,
    binding: Any,
    session_id: str,
    profile_id: str,
    project_id: str | None,
    authority_scope: Mapping[str, Any] | None,
    config: dict[str, Any] | None,
    state_path: Path | str | None,
    now: datetime,
) -> tuple[Login | None, LoginUnavailable | None, bool]:
    """Resolve the stored/unpinned ordinary login and whether recovery is confirmed."""
    pinned = _binding_has_assignment(binding)
    try:
        login = select_login(
            model,
            binding=binding if pinned and isinstance(binding, Mapping) else None,
            pinned=pinned,
            session_id=session_id,
            profile_id=profile_id,
            project_id=project_id,
            config=config,
            state_path=state_path,
            now=now,
            authority_scope=authority_scope,
        )
        error = None
    except LoginUnavailable as exc:
        login = None
        error = exc
    confirmed = False
    if login is not None and state is not None:
        entries = state.get("accounts")
        if not isinstance(entries, Mapping):
            entries = {}
        account = next((item for item in accounts if item.login.id == login.id), None)
        if account is None:
            account = _Account(login=login, priority=0, index=0)
        failure, _pool = _evaluate_account(
            account,
            base,
            pool_for_model(base),
            entries,
            float(state["stale_after_s"]),
            now,
        )
        confirmed = failure is None
    return (login, error, confirmed)


def decide_turn_login(
    model: str,
    *,
    binding: Mapping[str, Any] | None = None,
    current_override: Mapping[str, Any] | None = None,
    warm_login: Any = None,
    gateway_eligibility: Mapping[str, Any] | None = None,
    authority_scope: Mapping[str, Any] | None = None,
    session_id: str = "",
    profile_id: str = "",
    project_id: str | None = "",
    config: dict[str, Any] | None = None,
    state_path: Path | str | None = None,
    now: datetime | None = None,
) -> TurnDecision:
    """Upstream turn-start decision: exclusive grant > owner fallback > ordinary.

    ``gateway_eligibility`` is the trusted gateway-supplied role input:
    ``role`` ("owner" default-eligible; "manager" only with strict boolean
    ``opt_in``), ``verified`` (strict True required), ``opt_out`` (strict True
    wins), ``primary_quota_wall`` (genuine quota-wall event) and
    ``primary_throttled`` (blocks automatic quota failover). Titles, cwd,
    model names, quoted text and claimed/inherited roles are ignored.
    ``current_override`` is the temporary override record kept separately from
    the stored ordinary ``binding``; ``warm_login`` is only a recheck hint and
    is never trusted as authorization. ``authority_scope`` must be a complete,
    self-consistent authoritative snapshot for any reserve use; missing or
    malformed state is refusal, never an empty reservation list. Automatic
    fallback additionally needs ``authority_scope['cross_account_permission']``
    matching this work, independent of role. The decision is pure: it never
    writes state, config or bindings and never replays a sent turn.
    """
    accounts = _parse_accounts(config)
    base = base_model_id(model)
    now_dt = _coerce_now(now)
    if accounts is None:
        pinned = _binding_has_assignment(binding)
        login = select_login(
            model,
            binding=binding if pinned and isinstance(binding, Mapping) else None,
            pinned=pinned,
            session_id=session_id,
            profile_id=profile_id,
            project_id=project_id,
            config=config,
            state_path=state_path,
            now=now_dt,
            authority_scope=authority_scope,
        )
        return TurnDecision(login=login, source="ordinary", override=None, notice="")

    state = load_accounts_state(state_path)
    reserve_accounts = [item for item in accounts if item.login.reserve]
    snapshot_reason = _snapshot_reason(
        authority_scope,
        accounts=accounts,
        profile_id=profile_id,
        project_id=project_id,
        session_id=session_id,
        now=now_dt,
    )
    snapshot_valid = snapshot_reason == ""
    if snapshot_valid:
        grant_info = {
            item.login.id: _reserve_grant_info(item.login, authority_scope, now_dt)
            for item in accounts
        }
        covering = [item for item in accounts if grant_info[item.login.id][0]]
        request_profile = _clean_text(profile_id)
        request_project = _clean_text(project_id)
        snapshot_has_project = isinstance(project_id, str) and bool(project_id.strip())
        permission_ok = snapshot_has_project and _cross_account_permitted(
            authority_scope,
            profile_id=request_profile,
            project_id=request_project,
            session_id=session_id,
        )
    else:
        grant_info = {
            item.login.id: (False, False, None) for item in accounts
        }
        covering = []
        permission_ok = False
    override = current_override if isinstance(current_override, Mapping) else None
    override_source = _clean_text(override.get("source")) if override else ""
    override_login_id = _clean_text(override.get("login_id")) if override else ""
    reserve_ids = {item.login.id for item in reserve_accounts}

    def ordinary() -> tuple[Login | None, LoginUnavailable | None, bool]:
        return _ordinary_state(
            model,
            base,
            accounts,
            state,
            binding=binding,
            session_id=session_id,
            profile_id=profile_id,
            project_id=project_id,
            authority_scope=authority_scope,
            config=config,
            state_path=state_path,
            now=now_dt,
        )

    # 1. An active exclusive grant covering this work wins over everything,
    # including a preexisting ordinary binding or a previous auto override.
    if covering:
        login = select_login(
            base,
            pinned=False,
            session_id=session_id,
            profile_id=profile_id,
            project_id=project_id,
            authority_scope=authority_scope,
            config=config,
            state_path=state_path,
            now=now_dt,
        )
        expires = grant_info.get(login.id, (False, True, None))[2]
        same_login = override is not None and override_login_id == login.id
        notice = ""
        if not same_login:
            suffix = f" until {expires}" if expires else ""
            notice = (
                f"Switched to Antigravity login '{login.label}' "
                f"(exclusive reservation active{suffix})."
            )
        return TurnDecision(
            login=login,
            source="grant",
            override={
                "login_id": login.id,
                "login_root_id": login.root_id,
                "source": "grant",
            },
            notice=notice,
        )

    # 2. A reservation that ended (expired/revoked) returns to the stored
    # ordinary assignment and never creates a fresh automatic override.
    if override_source == "grant":
        login, error, _confirmed = ordinary()
        resolved = _require_ordinary(login, error)
        if snapshot_valid:
            notice = (
                f"Reservation ended: returned to Antigravity login '{resolved.label}'."
            )
        else:
            notice = (
                f"Reserve unavailable ({snapshot_reason}): returned to Antigravity "
                f"login '{resolved.label}'."
            )
        return TurnDecision(
            login=resolved,
            source="return",
            override=None,
            notice=notice,
        )

    # 3. An active owner-fallback override is rechecked every turn.
    if override_source == "fallback":
        reserve_account = next(
            (item for item in accounts if item.login.id == override_login_id),
            None,
        )
        if reserve_account is None:
            raise LoginUnavailable("missing", login_id=override_login_id)
        if not reserve_account.login.reserve:
            login, error, _confirmed = ordinary()
            resolved = _require_ordinary(login, error)
            return TurnDecision(
                login=resolved,
                source="return",
                override=None,
                notice=f"Returned to Antigravity login '{resolved.label}'.",
            )
        if not snapshot_valid:
            login, error, _confirmed = ordinary()
            resolved = _require_ordinary(login, error)
            return TurnDecision(
                login=resolved,
                source="return",
                override=None,
                notice=(
                    f"Reserve unavailable ({snapshot_reason}): returned to Antigravity "
                    f"login '{resolved.label}'."
                ),
            )
        override_root = _clean_text(override.get("login_root_id")) if override else ""
        if override_root and override_root != reserve_account.login.root_id:
            raise LoginUnavailable("missing", login_id=override_login_id)
        info = grant_info[override_login_id]
        foreign_reservation = info[1] and not info[0]
        if (
            foreign_reservation
            or not _gateway_fallback_eligible(gateway_eligibility)
            or not permission_ok
        ):
            login, error, _confirmed = ordinary()
            resolved = _require_ordinary(login, error)
            return TurnDecision(
                login=resolved,
                source="return",
                override=None,
                notice=f"Returned to Antigravity login '{resolved.label}'.",
            )
        if state is not None:
            _check_pinned_availability(reserve_account.login, base, state, now_dt)
        ordinary_login, _error, confirmed = ordinary()
        if confirmed and ordinary_login is not None:
            return TurnDecision(
                login=ordinary_login,
                source="return",
                override=None,
                notice=f"Returned to Antigravity login '{ordinary_login.label}'.",
            )
        return TurnDecision(
            login=reserve_account.login,
            source="fallback",
            override={
                "login_id": reserve_account.login.id,
                "login_root_id": reserve_account.login.root_id,
                "source": "fallback",
            },
            notice="",
        )

    # 4. A warm child still on a reserve without a covering grant or fallback
    # override is rechecked and never reused; no fresh automatic override.
    warm_id = _login_id_of(warm_login)
    if not override and warm_id in reserve_ids and (
        not snapshot_valid or not grant_info[warm_id][0]
    ):
        login, error, _confirmed = ordinary()
        resolved = _require_ordinary(login, error)
        if snapshot_valid:
            notice = f"Returned to Antigravity login '{resolved.label}'."
        else:
            notice = (
                f"Reserve unavailable ({snapshot_reason}): returned to Antigravity "
                f"login '{resolved.label}'."
            )
        return TurnDecision(
            login=resolved,
            source="return",
            override=None,
            notice=notice,
        )

    # 5. Ordinary resolution first; owner fallback only on confirmed quota
    # exhaustion or a genuine trusted quota-wall event, never on throttle,
    # sign-out, policy exclusion or unknown/stale data.
    ordinary_login, ordinary_error, _confirmed = ordinary()
    gateway = gateway_eligibility if isinstance(gateway_eligibility, Mapping) else {}
    quota_wall = gateway.get("primary_quota_wall") is True
    throttled = gateway.get("primary_throttled") is True
    if ordinary_login is not None and not quota_wall:
        return TurnDecision(
            login=ordinary_login, source="ordinary", override=None, notice=""
        )
    trigger = False
    if not throttled:
        if quota_wall:
            trigger = True
        elif ordinary_error is not None and ordinary_error.reason in ("weekly", "5h"):
            trigger = True
    if (
        trigger
        and snapshot_valid
        and _gateway_fallback_eligible(gateway_eligibility)
        and permission_ok
        and state is not None
    ):
        entries = state.get("accounts")
        if not isinstance(entries, Mapping):
            entries = {}
        stale_after = float(state["stale_after_s"])
        chosen: Login | None = None
        for account in reserve_accounts:
            info = grant_info[account.login.id]
            if info[1]:
                # Any active/malformed reservation makes this reserve exclusive.
                continue
            failure, _pool = _evaluate_account(
                account, base, pool_for_model(base), entries, stale_after, now_dt
            )
            if failure is None:
                chosen = account.login
                break
        if chosen is not None:
            return TurnDecision(
                login=chosen,
                source="fallback",
                override={
                    "login_id": chosen.id,
                    "login_root_id": chosen.root_id,
                    "source": "fallback",
                },
                notice=(
                    f"Switched to Antigravity login '{chosen.label}' "
                    "(owner fallback: ordinary login unavailable)."
                ),
            )
    if ordinary_login is not None:
        return TurnDecision(
            login=ordinary_login, source="ordinary", override=None, notice=""
        )
    resolved = _require_ordinary(ordinary_login, ordinary_error)
    return TurnDecision(login=resolved, source="ordinary", override=None, notice="")


def _classify_pool_exhaustion(
    pool: Mapping[str, Any], now: datetime
) -> tuple[str, str | None] | None:
    weekly_left = _number(pool.get("weekly_left"))
    short_left = _number(pool.get("short_left"))
    weekly_reset = pool.get("weekly_reset_at") if isinstance(pool.get("weekly_reset_at"), str) else None
    short_reset = pool.get("short_reset_at") if isinstance(pool.get("short_reset_at"), str) else None
    weekly_expired = _reset_passed(weekly_reset, now)
    short_expired = _reset_passed(short_reset, now)
    # Exhaustion means an actual zero remaining balance, never a positive
    # balance under a policy health label such as "benched".
    if weekly_left is not None and weekly_left <= 0.0 and not weekly_expired:
        return ("weekly", weekly_reset)
    if short_left is not None and short_left <= 0.0 and not short_expired:
        return ("5h", short_reset)
    return None


def _classify_ineligible(
    pool: Mapping[str, Any], now: datetime
) -> tuple[str, str | None]:
    health = pool.get("health")
    if health in ("stale", "error", "disabled"):
        return ("unknown", None)
    if health in ("exhausted", "benched"):
        # Positive or unknown balance under a policy health label: not exhausted.
        reset_key = "weekly_reset_at" if health == "exhausted" else "short_reset_at"
        reset = pool.get(reset_key) if isinstance(pool.get(reset_key), str) else None
        return ("quota", reset if reset and not _reset_passed(reset, now) else None)
    return ("quota", None)


def _bottleneck(pool: Mapping[str, Any], now: datetime) -> float | None:
    values: list[float] = []
    weekly_left = _number(pool.get("weekly_left"))
    if weekly_left is not None and not _reset_passed(pool.get("weekly_reset_at"), now):
        values.append(weekly_left)
    short_left = _number(pool.get("short_left"))
    if short_left is not None and not _reset_passed(pool.get("short_reset_at"), now):
        values.append(short_left)
    return min(values) if values else None


def _rank_key(
    account: _Account, pool: Mapping[str, Any], session_id: str, now: datetime
) -> tuple[Any, ...]:
    health_rank = 0 if pool.get("health") == "ok" else 1
    pace = _number(pool.get("pace"))
    pace_key = (0, -pace) if pace is not None else (1, 0.0)
    bottleneck = _bottleneck(pool, now)
    bottleneck_key = (0, -bottleneck) if bottleneck is not None else (1, 0.0)
    if session_id:
        tie = hashlib.sha256(
            f"{session_id}\0{account.login.id}".encode("utf-8")
        ).hexdigest()
    else:
        tie = ""
    return (
        account.priority,
        health_rank,
        pace_key,
        bottleneck_key,
        (tie, account.index),
    )


def _failure_error(failures: list[tuple[str, str, str | None]]) -> LoginUnavailable:
    specific = [item for item in failures if item[1] != "unknown"]
    if not specific:
        return LoginUnavailable("unknown", "", None, message=_REFRESH_INSTRUCTIONS)
    timed: list[tuple[datetime, int, tuple[str, str, str | None]]] = []
    for position, item in enumerate(specific):
        parsed = _parse_iso(item[2])
        if parsed is not None and item[1] in ("weekly", "5h", "quota"):
            timed.append((parsed, position, item))
    if timed:
        timed.sort(key=lambda entry: (entry[0], entry[1]))
        _, _, chosen = timed[0]
        return LoginUnavailable(chosen[1], login_id=chosen[0], reset_at=chosen[2])
    specific.sort(key=lambda item: (_REASON_PRIORITY.get(item[1], 9), failures.index(item)))
    chosen = specific[0]
    return LoginUnavailable(chosen[1], login_id=chosen[0], reset_at=chosen[2])
