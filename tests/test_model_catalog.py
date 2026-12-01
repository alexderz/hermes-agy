"""``agy models`` parsing and the child environment."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import pytest

import model_catalog
from errors import AgyNotFoundError
from model_catalog import CatalogRow, child_env, list_models, parse_models

_ROOT = Path(__file__).resolve().parents[1]


def test_parse_effort_suffixes_longest_first() -> None:
    text = "\n".join([
        "gemini-xhigh\tGemini Extra",
        "gemini-high\tGemini High",
        "gemini-medium\tGemini Medium",
        "gemini-low\tGemini Low",
        "orchestrator\tOrchestrator",
        "no-tab-here",
        "bad id\tNope",
        "",
    ])
    rows = parse_models(text)
    by_id = {row.model_id: row for row in rows}
    assert list(by_id) == [
        "gemini-xhigh",
        "gemini-high",
        "gemini-medium",
        "gemini-low",
        "orchestrator",
    ]
    assert by_id["gemini-xhigh"] == CatalogRow("gemini-xhigh", "Gemini Extra", "gemini", "xhigh")
    assert by_id["gemini-high"].effort == "high"
    assert by_id["gemini-high"].family == "gemini"
    assert by_id["gemini-medium"].effort == "medium"
    assert by_id["gemini-low"].effort == "low"
    assert by_id["orchestrator"].effort is None
    assert by_id["orchestrator"].family == "orchestrator"
    with pytest.raises(AttributeError):
        by_id["orchestrator"].effort = "high"  # type: ignore[misc]


def test_child_env_pops_bridge_vars_without_mutating_parent(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "/tmp/sock")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "sek")
    monkeypatch.setenv("HERMES_HOME", "/tmp/hh")
    before = dict(os.environ)
    env = child_env()
    assert dict(os.environ) == before
    assert "HERMES_DELEGATED_MCP_SOCKET" not in env
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in env
    assert "HERMES_HOME" not in env
    assert env["HOME"] == os.environ["HOME"]


def test_list_models_uses_child_env_and_parses(monkeypatch, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    argv_file = out / "argv"
    env_file = out / "env"
    script = tmp_path / "agy"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        f"open({str(argv_file)!r}, 'w', encoding='utf-8').write(sys.argv[1] if len(sys.argv) > 1 else '')\n"
        f"open({str(env_file)!r}, 'w', encoding='utf-8').write('\\n'.join(f'{{k}}={{v}}' for k, v in os.environ.items()))\n"
        "sys.stdout.write('gemini-xhigh\\tGemini X\\norchestrator\\tOrchestrator\\n')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "sock-secret")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "boot-secret")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    before = dict(os.environ)
    rows = list_models(agy_bin=str(script), timeout=10)
    assert dict(os.environ) == before
    assert argv_file.read_text(encoding="utf-8") == "models"
    keys = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        keys[key] = value
    assert "HERMES_DELEGATED_MCP_SOCKET" not in keys
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in keys
    assert "HERMES_HOME" not in keys
    assert keys["HOME"] == os.environ["HOME"]
    assert rows[0].effort == "xhigh"
    assert rows[1].effort is None
    assert inspect.signature(list_models).parameters["timeout"].default == 60.0
    source = (_ROOT / "model_catalog.py").read_text(encoding="utf-8")
    assert "from .errors import AgyNotFoundError" in source
    assert "from errors import AgyNotFoundError" in source
    assert "except ImportError:" in source


def test_missing_agy_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(model_catalog.shutil, "which", lambda _name: None)
    with pytest.raises(AgyNotFoundError):
        list_models()
    with pytest.raises(AgyNotFoundError):
        list_models(agy_bin=str(tmp_path / "missing-agy"))
