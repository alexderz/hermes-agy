"""Parse ``agy models`` into catalog rows.

The child environment is a copy of ``os.environ`` with the bridge variables
and ``HERMES_HOME`` removed. The parent environment is not changed, ``HOME``
stays the operator's home, and this module does not open an ACP session or
any credential file.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

try:
    from .errors import AgyNotFoundError
except ImportError:
    from errors import AgyNotFoundError

__all__ = [
    "CatalogRow",
    "DEFAULT_THOUGHT_LEVEL",
    "EFFORT_ORDER",
    "_LazyModelCapabilities",
    "agy_account_status",
    "child_env",
    "fetch_picker_models",
    "list_models",
    "parse_models",
    "summarize_families",
    "supported_reasoning_efforts",
]

_POPPED_ENV = (
    "HERMES_DELEGATED_MCP_SOCKET",
    "HERMES_DELEGATED_MCP_BOOTSTRAP",
    "HERMES_HOME",
)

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
_FAMILY_EFFORTS_CACHE: dict[str, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class CatalogRow:
    model_id: str
    display_name: str
    family: str
    effort: str | None


def child_env() -> dict[str, str]:
    """Copy of the process environment without bridge vars or ``HERMES_HOME``."""
    env = os.environ.copy()
    for name in _POPPED_ENV:
        env.pop(name, None)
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
        "error": "Install the official agy CLI and sign in with `agy auth login`.",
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


def _update_family_efforts_cache(efforts_map: dict[str, tuple[str, ...]]) -> None:
    """Replace the in-memory family effort cache atomically when non-empty.

    Keys are stored casefolded and any casefold collisions union their effort
    levels so no level can be overwritten.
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
    _FAMILY_EFFORTS_CACHE = {
        key: tuple(level for level in EFFORT_ORDER if level in levels)
        for key, levels in merged.items()
    }


def supported_reasoning_efforts(model: str | None) -> tuple[str, ...] | None:
    """Cache-only per-model effort vocabulary for Hermes's picker and runtime.

    Never spawns ``agy`` or performs I/O. Returns ``None`` while the cache is
    cold or the family is unknown, ``()`` for unsuffixed models with no effort
    variants, and an ordered effort tuple for effort-tiered families.
    """
    cache = _FAMILY_EFFORTS_CACHE
    if not cache:
        return None
    name = str(model or "").strip()
    if not name:
        return None
    family_key, _ = _split_effort(name.casefold())
    return cache.get(family_key)


def fetch_picker_models(force_refresh: bool = False) -> list[str] | None:
    """Return deduplicated base model ids for the Hermes picker, or ``None`` on failure.

    ``force_refresh`` is ignored. Hermes invalidates its own catalog cache.
    A failure or an empty listing degrades to ``None`` so the picker stays up
    without clearing a previously warmed effort cache.
    """
    del force_refresh
    try:
        rows = list_models(timeout=15.0)
    except (AgyNotFoundError, OSError, subprocess.SubprocessError):
        return None
    families, efforts_map = summarize_families(rows)
    if not families:
        return None
    _update_family_efforts_cache(efforts_map)
    return families


def list_models(agy_bin: str | None = None, timeout: float = 60.0) -> list[CatalogRow]:
    """Run ``[agy, "models"]`` and parse ``<modelId>\\t<Display Name>`` lines."""
    if agy_bin:
        agy = agy_bin
    else:
        found = shutil.which("agy")
        if not found:
            raise AgyNotFoundError()
        agy = found
    try:
        completed = subprocess.run(
            [agy, "models"],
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
        _update_family_efforts_cache(efforts_map)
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
