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
from dataclasses import dataclass
from typing import Any

try:
    from .errors import AgyNotFoundError
except ImportError:
    from errors import AgyNotFoundError

__all__ = [
    "CatalogRow",
    "_LazyModelCapabilities",
    "agy_account_status",
    "child_env",
    "fetch_picker_models",
    "list_models",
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

_MODEL_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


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


def fetch_picker_models(force_refresh: bool = False) -> list[str] | None:
    """Return model ids for the Hermes picker, or ``None`` when listing fails.

    ``force_refresh`` is ignored. Hermes invalidates its own catalog cache.
    A failure or an empty listing degrades to ``None`` so the picker stays up.
    """
    del force_refresh
    try:
        rows = list_models(timeout=15.0)
    except (AgyNotFoundError, OSError, subprocess.SubprocessError):
        return None
    return [row.model_id for row in rows] or None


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
    return parse_models(completed.stdout or "")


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
    for suffix, effort in _EFFORT_SUFFIXES:
        if model_id.endswith(suffix) and len(model_id) > len(suffix):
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
