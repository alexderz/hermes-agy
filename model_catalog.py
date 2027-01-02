"""Parse ``agy models`` into catalog rows.

The child environment is built from a strict allow-list of baseline OS, proxy,
locale, and ``AGY_*`` / ``HERMES_AGY_*`` variables (plus explicit operator
opt-in passthrough), with ``HERMES_HOME``, ``HERMES_AGY_ENV_ALLOWLIST``, and
all ``HERMES_DELEGATED_MCP_*`` bridge variables unconditionally blocked. The
parent environment is not changed, ``HOME`` stays the operator's home, and
this module does not open an ACP session or any credential file.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

try:
    from .errors import AgyNotFoundError
except ImportError:
    from errors import AgyNotFoundError

try:
    from .session_config import resolve_env_passthrough
except ImportError:
    from session_config import resolve_env_passthrough

__all__ = [
    "CatalogRow",
    "ChildEnvEmptyError",
    "DEFAULT_THOUGHT_LEVEL",
    "EFFORT_ORDER",
    "_LazyModelCapabilities",
    "agy_account_status",
    "base_model_id",
    "child_env",
    "fetch_picker_models",
    "list_models",
    "parse_models",
    "root_id_for_gemini_dir",
    "summarize_families",
    "supported_reasoning_efforts",
]

_BASELINE_ENV_NAMES: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LANGUAGE",
        "TZ",
        "TERM",
        "COLORTERM",
        "NO_COLOR",
        "TMPDIR",
        "TEMP",
        "TMP",
        "EDITOR",
        "VISUAL",
        "PAGER",
        "GIT_EDITOR",
        "GIT_PAGER",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "SSH_AUTH_SOCK",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
    }
)
_ALLOWED_ENV_PREFIXES: tuple[str, ...] = ("LC_", "AGY_", "HERMES_AGY_")
_ENV_ALLOWLIST_VAR = "HERMES_AGY_ENV_ALLOWLIST"
_HARD_DENY_ENV_NAMES: frozenset[str] = frozenset({"HERMES_HOME", _ENV_ALLOWLIST_VAR})
_HARD_DENY_ENV_PREFIXES: tuple[str, ...] = ("HERMES_DELEGATED_MCP_",)

# Longer suffix first so ``-xhigh`` is not read as ``-high``.
_EFFORT_SUFFIXES = (
    ("-xhigh", "xhigh"),
    ("-high", "high"),
    ("-medium", "medium"),
    ("-low", "low"),
)

EFFORT_ORDER: tuple[str, ...] = ("low", "medium", "high", "xhigh")
DEFAULT_THOUGHT_LEVEL: str = "high"

_MODEL_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
# Default (legacy, unflagged real-HOME) account effort cache. Named logins keep
# separate caches keyed by root identity so no effort vocabulary bleeds across
# account data directories.
_FAMILY_EFFORTS_CACHE: dict[str, tuple[str, ...]] | None = None
_ACCOUNT_FAMILY_EFFORTS_CACHES: dict[str, dict[str, tuple[str, ...]]] = {}


class ChildEnvEmptyError(RuntimeError):
    """Raised when ``child_env()`` produces an empty child environment."""


@dataclass(frozen=True)
class CatalogRow:
    model_id: str
    display_name: str
    family: str
    effort: str | None


def _env_allowlist_from_environ(case_insensitive: bool) -> list[str]:
    raw = ""
    if case_insensitive:
        for key, value in os.environ.items():
            if key.upper() == _ENV_ALLOWLIST_VAR:
                raw = value
                break
    else:
        raw = os.environ.get(_ENV_ALLOWLIST_VAR, "")
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def child_env(
    *,
    extra_allowlist: Sequence[str] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build a strict allow-listed child environment for ``agy``.

    Only baseline OS/proxy/keyring/SSH-agent/XDG/display variables,
    ``LC_*`` / ``AGY_*`` / ``HERMES_AGY_*`` prefixes, and explicit operator
    opt-ins (``plugins.hermes-agy.env_passthrough`` or
    ``HERMES_AGY_ENV_ALLOWLIST``) are copied from ``os.environ``.
    ``HERMES_HOME``, ``HERMES_AGY_ENV_ALLOWLIST``, and
    ``HERMES_DELEGATED_MCP_*`` are unconditionally blocked. Fails closed
    with ``ChildEnvEmptyError`` if the resulting environment is empty.
    """
    case_insensitive = os.name == "nt"
    norm = (lambda name: name.upper()) if case_insensitive else (lambda name: name)

    denied_names = {norm(name) for name in _HARD_DENY_ENV_NAMES}
    denied_prefixes = tuple(norm(prefix) for prefix in _HARD_DENY_ENV_PREFIXES)
    allowed_names = {norm(name) for name in _BASELINE_ENV_NAMES}
    allowed_prefixes = tuple(norm(prefix) for prefix in _ALLOWED_ENV_PREFIXES)

    for name in resolve_env_passthrough(config=config):
        allowed_names.add(norm(name))
    for name in _env_allowlist_from_environ(case_insensitive):
        allowed_names.add(norm(name))
    if extra_allowlist is not None:
        if isinstance(extra_allowlist, (str, bytes)):
            raise TypeError("extra_allowlist must be a sequence of variable names, not str or bytes")
        for item in extra_allowlist:
            if isinstance(item, str) and item.strip():
                allowed_names.add(norm(item.strip()))

    env: dict[str, str] = {}
    for key, value in os.environ.items():
        matched = norm(key)
        if matched in denied_names or any(matched.startswith(prefix) for prefix in denied_prefixes):
            continue
        if matched in allowed_names or any(matched.startswith(prefix) for prefix in allowed_prefixes):
            env[key] = value
    if not env:
        raise ChildEnvEmptyError(
            "hermes-agy child_env produced an empty environment; refusing to spawn agy"
        )
    return env


def agy_account_status() -> dict[str, Any]:
    """Report whether the official ``agy`` CLI is on ``PATH``.

    Subprocess-free and network-free. Does not read tokens, keychains, or
    home-directory paths. A binary on ``PATH`` counts as a local login because
    Antigravity keeps that credential in its own store.
    """
    if shutil.which("agy"):
        return {
            "logged_in": True,
            "source": "agy_cli",
            "source_label": "agy CLI (local)",
            "token_preview": "",
            "expires_at": None,
            "has_refresh_token": False,
        }
    return {
        "logged_in": False,
        "source": None,
        "error": "Install the official agy CLI and sign in with `agy acp --login`.",
    }


def summarize_families(
    rows: Sequence[CatalogRow],
) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    """Deduplicate catalog rows into ordered base model families and effort ladders.

    Rows are grouped case-insensitively by ``family.casefold()`` so differently
    cased variants of the same family collapse into one picker entry (keeping
    the first-seen spelling) with the union of their effort levels. Families
    without effort suffixes (such as orchestrators) map to ``()``.
    """
    key_order: list[str] = []
    display_family: dict[str, str] = {}
    seen_efforts: dict[str, set[str]] = {}
    for row in rows:
        family = row.family.strip()
        if not family:
            continue
        key = family.casefold()
        if key not in seen_efforts:
            seen_efforts[key] = set()
            display_family[key] = family
            key_order.append(key)
        if row.effort in EFFORT_ORDER:
            seen_efforts[key].add(row.effort)
    order = [display_family[key] for key in key_order]
    efforts_map = {
        display_family[key]: tuple(level for level in EFFORT_ORDER if level in seen_efforts[key])
        for key in key_order
    }
    return order, efforts_map


def _update_family_efforts_cache(
    efforts_map: dict[str, tuple[str, ...]], *, account_key: str = "default"
) -> None:
    """Replace one account's family effort cache atomically when non-empty.

    Keys are stored casefolded and any casefold collisions union their effort
    levels so no level can be overwritten. ``account_key`` is the login root
    identity (``"default"`` for the legacy unflagged login), keeping each
    account's vocabulary separate.
    """
    global _FAMILY_EFFORTS_CACHE
    if not efforts_map:
        return
    merged: dict[str, set[str]] = {}
    for family, levels in efforts_map.items():
        key = family.casefold()
        bucket = merged.setdefault(key, set())
        for level in levels:
            if level in EFFORT_ORDER:
                bucket.add(level)
    updated = {
        key: tuple(level for level in EFFORT_ORDER if level in levels)
        for key, levels in merged.items()
    }
    if not account_key or account_key == "default":
        _FAMILY_EFFORTS_CACHE = updated
    else:
        _ACCOUNT_FAMILY_EFFORTS_CACHES[account_key] = updated


def supported_reasoning_efforts(
    model: str | None, *, account_key: str = "default"
) -> tuple[str, ...] | None:
    """Cache-only per-model effort vocabulary for Hermes's picker and runtime.

    Never spawns ``agy`` or performs I/O. Returns ``None`` while the cache is
    cold or the family is unknown, ``()`` for unsuffixed models with no effort
    variants, and an ordered effort tuple for effort-tiered families. Named
    accounts read only their own cache (``account_key`` is the login root
    identity); the default key is the legacy unflagged login.
    """
    if account_key and account_key != "default":
        cache = _ACCOUNT_FAMILY_EFFORTS_CACHES.get(account_key)
    else:
        cache = _FAMILY_EFFORTS_CACHE
    if not cache:
        return None
    name = str(model or "").strip()
    if not name:
        return None
    family_key, _ = _split_effort(name.casefold())
    return cache.get(family_key)


def root_id_for_gemini_dir(gemini_dir: str | None) -> str:
    """Stable login root identity: literal ``default`` or a SHA-256 of the real path."""
    if gemini_dir is None:
        return "default"
    return hashlib.sha256(os.path.realpath(str(gemini_dir)).encode("utf-8")).hexdigest()


def base_model_id(model: str | None) -> str:
    """Strip a shipped effort suffix (``-low``/``-medium``/``-high``/``-xhigh``)."""
    name = str(model or "").strip()
    if not name:
        return ""
    family, _ = _split_effort(name)
    return family


def fetch_picker_models(
    force_refresh: bool = False, *, gemini_dir: str | None = None
) -> list[str] | None:
    """Return deduplicated base model ids for the Hermes picker, or ``None`` on failure.

    ``force_refresh`` is ignored. Hermes invalidates its own catalog cache.
    A failure or an empty listing degrades to ``None`` so the picker stays up
    without clearing a previously warmed effort cache. ``gemini_dir`` selects
    one named login's data directory (top-level ``--gemini_dir=<abs>`` flag).
    With ``gemini_dir=None`` and configured ``accounts``, this is the union of
    every configured login's fresh monitor inventory (per-account discovery
    fallback), never a default-only listing; unconfigured keeps the legacy
    unflagged real-HOME login.
    """
    del force_refresh
    if gemini_dir is not None:
        return _fetch_single_account_picker(gemini_dir)
    try:
        from . import login_accounts as _login_accounts
    except ImportError:
        try:
            import login_accounts as _login_accounts
        except ImportError:
            _login_accounts = None
    if _login_accounts is not None:
        try:
            logins = _login_accounts.configured_logins()
        except _login_accounts.InvalidAccountsConfigError:
            return None
        if logins:
            return _fetch_multi_account_picker(_login_accounts, logins)
    return _fetch_single_account_picker(None)


def _fetch_single_account_picker(gemini_dir: str | None) -> list[str] | None:
    try:
        if gemini_dir is None:
            rows = list_models(timeout=15.0)
        else:
            rows = list_models(timeout=15.0, gemini_dir=gemini_dir)
    except (AgyNotFoundError, ChildEnvEmptyError, OSError, subprocess.SubprocessError):
        return None
    families, efforts_map = summarize_families(rows)
    if not families:
        return None
    _update_family_efforts_cache(
        efforts_map, account_key=root_id_for_gemini_dir(gemini_dir)
    )
    return families


def _fetch_multi_account_picker(
    login_accounts: Any, logins: Sequence[Any]
) -> list[str] | None:
    """Union of configured logins' models: fresh monitor inventory first, per-login discovery fallback."""
    state = login_accounts.load_accounts_state()
    now = datetime.now(UTC)
    stale_after = float(state["stale_after_s"]) if state else 0.0
    entries = state.get("accounts") if state else None
    if not isinstance(entries, Mapping):
        entries = {}
    families: list[str] = []
    seen: set[str] = set()

    def _add(names: Sequence[str]) -> None:
        for name in names:
            key = name.casefold()
            if key and key not in seen:
                seen.add(key)
                families.append(name)

    for login in logins:
        entry = entries.get(login.id)
        matched = isinstance(entry, Mapping) and entry.get("root_id") == login.root_id
        fresh = bool(matched) and login_accounts.entry_is_fresh(
            entry, stale_after, now
        )
        if fresh and entry.get("status") == "ok":
            models = entry.get("models")
            if isinstance(models, list) and models:
                _add(
                    [
                        base_model_id(str(item))
                        for item in models
                        if isinstance(item, str) and str(item).strip()
                    ]
                )
                continue
        if fresh and entry.get("status") == "signed_out":
            continue
        # No trustworthy monitor inventory for this login: discover on its own root.
        try:
            if login.gemini_dir is None:
                rows = list_models(timeout=15.0)
            else:
                rows = list_models(timeout=15.0, gemini_dir=login.gemini_dir)
        except (AgyNotFoundError, ChildEnvEmptyError, OSError, subprocess.SubprocessError, ValueError):
            continue
        account_families, efforts_map = summarize_families(rows)
        if not account_families:
            continue
        _update_family_efforts_cache(efforts_map, account_key=login.root_id)
        _add(account_families)

    return families or None


def list_models(
    agy_bin: str | None = None,
    timeout: float = 60.0,
    *,
    gemini_dir: str | None = None,
) -> list[CatalogRow]:
    """Run ``[agy, "--gemini_dir=<abs>", "models"]`` (or legacy ``[agy, "models"]``).

    Parses ``<modelId>\\t<Display Name>`` lines. A named directory is always
    passed explicitly; an unsupported flag never redirects to the default login.
    """
    if gemini_dir is not None:
        if (
            not isinstance(gemini_dir, str)
            or not gemini_dir.strip()
            or "\x00" in gemini_dir
            or not os.path.isabs(gemini_dir)
        ):
            raise ValueError("gemini_dir must be an absolute path")
    if agy_bin:
        agy = agy_bin
    else:
        found = shutil.which("agy")
        if not found:
            raise AgyNotFoundError()
        agy = found
    argv = [agy]
    if gemini_dir is not None:
        argv.append(f"--gemini_dir={gemini_dir}")
    argv.append("models")
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=child_env(),
            check=False,
        )
    except FileNotFoundError as exc:
        raise AgyNotFoundError() from exc
    rows = parse_models(completed.stdout or "")
    if rows:
        _, efforts_map = summarize_families(rows)
        _update_family_efforts_cache(
            efforts_map, account_key=root_id_for_gemini_dir(gemini_dir)
        )
    return rows


def parse_models(text: str) -> list[CatalogRow]:
    """One row per model id. Unsuffixed orchestrator ids have ``effort=None``."""
    rows: list[CatalogRow] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        model_part, display_part = line.split("\t", 1)
        model_id = model_part.strip()
        if not model_id or not _MODEL_ID.fullmatch(model_id):
            continue
        family, effort = _split_effort(model_id)
        rows.append(
            CatalogRow(
                model_id=model_id,
                display_name=display_part.strip() or family,
                family=family,
                effort=effort,
            )
        )
    return rows


def _split_effort(model_id: str) -> tuple[str, str | None]:
    lowered = model_id.lower()
    for suffix, effort in _EFFORT_SUFFIXES:
        if lowered.endswith(suffix) and len(model_id) > len(suffix):
            return model_id[: -len(suffix)], effort
    return model_id, None


# Longer suffix first so ``-xhigh`` is not read as ``-high``. ``-minimal`` is a
# capability-id suffix only; catalog parsing stays on ``_EFFORT_SUFFIXES``.
_CAPABILITY_EFFORT_SUFFIXES = ("-xhigh", "-high", "-medium", "-low", "-minimal")


class _LazyModelCapabilities(dict):
    """Per-model vision declaration answered from the model id prefix.

    Hermes reads this mapping with ``.get(model, default)``. Gemini and Claude
    ids declare native vision. Every other prefix returns ``default``.
    """

    def get(self, model: Any, default: Any = None) -> Any:
        name = str(model or "").strip().lower()
        if not name:
            return default
        base = _strip_capability_effort(name)
        if base.startswith("gemini"):
            return {
                "supports_vision": True,
                "modalities": {
                    "input": ["text", "image", "video", "audio", "pdf"],
                    "output": ["text"],
                },
            }
        if base.startswith("claude"):
            return {
                "supports_vision": True,
                "modalities": {
                    "input": ["text", "image", "pdf"],
                    "output": ["text"],
                },
            }
        return default


def _strip_capability_effort(model_id: str) -> str:
    for suffix in _CAPABILITY_EFFORT_SUFFIXES:
        if model_id.endswith(suffix) and len(model_id) > len(suffix):
            return model_id[: -len(suffix)]
    return model_id
