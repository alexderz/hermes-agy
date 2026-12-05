"""``agy models`` parsing and the child environment."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import model_catalog
from errors import AgyNotFoundError
from model_catalog import (
    CatalogRow,
    ChildEnvEmptyError,
    DEFAULT_THOUGHT_LEVEL,
    EFFORT_ORDER,
    agy_account_status,
    child_env,
    fetch_picker_models,
    list_models,
    parse_models,
    summarize_families,
    supported_reasoning_efforts,
)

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
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", "/tmp/boot")
    monkeypatch.setenv("HERMES_HOME", "/tmp/hh")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy_openrouter_val")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy_github_val")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "ops_secret")
    monkeypatch.setenv("HASS_TOKEN", "hass_secret")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    monkeypatch.setenv("AGY_CUSTOM_FLAG", "1")
    monkeypatch.setenv("HERMES_AGY_TRACE", "0")
    before = dict(os.environ)
    env = child_env(config={})
    assert dict(os.environ) == before
    for stripped in (
        "HERMES_DELEGATED_MCP_SOCKET",
        "HERMES_DELEGATED_MCP_BOOTSTRAP",
        "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
        "HERMES_HOME",
        "OPENROUTER_API_KEY",
        "GITHUB_TOKEN",
        "OP_SERVICE_ACCOUNT_TOKEN",
        "HASS_TOKEN",
    ):
        assert stripped not in env
    assert env["HOME"] == os.environ["HOME"]
    assert env["LC_ALL"] == "C.UTF-8"
    assert env["AGY_CUSTOM_FLAG"] == "1"
    assert env["HERMES_AGY_TRACE"] == "0"


def test_child_env_opt_in_passthrough_and_hard_denylist(monkeypatch) -> None:
    monkeypatch.setenv("CUSTOM_BUILD_VAR", "ok-cfg")
    monkeypatch.setenv("ANOTHER_OPT_VAR", "ok-env")
    monkeypatch.setenv("UNLISTED_SECRET", "must-strip")
    monkeypatch.setenv("HERMES_HOME", "/tmp/blocked-home")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "/tmp/blocked-sock")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_FD", "9")
    monkeypatch.setenv(
        "HERMES_AGY_ENV_ALLOWLIST",
        "ANOTHER_OPT_VAR, HERMES_HOME, HERMES_DELEGATED_MCP_SOCKET, HERMES_AGY_ENV_ALLOWLIST",
    )
    cfg = {
        "plugins": {
            "hermes-agy": {
                "env_passthrough": [
                    "CUSTOM_BUILD_VAR",
                    "HERMES_HOME",
                    "HERMES_DELEGATED_MCP_FD",
                    "HERMES_AGY_ENV_ALLOWLIST",
                ]
            }
        }
    }
    env = child_env(config=cfg)
    assert env["CUSTOM_BUILD_VAR"] == "ok-cfg"
    assert env["ANOTHER_OPT_VAR"] == "ok-env"
    assert "UNLISTED_SECRET" not in env
    assert "HERMES_HOME" not in env
    assert "HERMES_DELEGATED_MCP_SOCKET" not in env
    assert "HERMES_DELEGATED_MCP_FD" not in env
    assert "HERMES_AGY_ENV_ALLOWLIST" not in env


def test_child_env_empty_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog.os, "environ", {"OPENROUTER_API_KEY": "dummy_only"})
    with pytest.raises(ChildEnvEmptyError, match="empty environment"):
        child_env(config={})
    assert issubclass(ChildEnvEmptyError, RuntimeError)
    assert "ChildEnvEmptyError" in model_catalog.__all__

    # fetch_picker_models catches ChildEnvEmptyError and degrades cleanly to None.
    monkeypatch.setattr(model_catalog.shutil, "which", lambda _name: "/usr/bin/agy")
    assert fetch_picker_models() is None


def test_child_env_rejects_scalar_str_or_bytes_extra_allowlist(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog.os, "environ", {"HOME": "/tmp/home", "F": "1"})
    with pytest.raises(TypeError, match="extra_allowlist"):
        child_env(extra_allowlist="FOO", config={})
    with pytest.raises(TypeError, match="extra_allowlist"):
        child_env(extra_allowlist=b"FOO", config={})  # type: ignore[arg-type]


def test_child_env_nt_case_insensitive_matching(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog.os, "name", "nt")
    monkeypatch.setattr(
        model_catalog.os,
        "environ",
        {
            "Path": r"C:\Windows",
            "lc_all": "C",
            "hermes_home": r"C:\hermes",
            "hermes_delegated_mcp_socket": "sock",
            "hermes_agy_env_allowlist": "custom_flag,hermes_home",
            "Custom_Flag": "yes",
            "github_token": "strip-me",
        },
    )
    env = child_env(config={})
    assert env == {"Path": r"C:\Windows", "lc_all": "C", "Custom_Flag": "yes"}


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


def test_account_status_is_path_presence_only(monkeypatch) -> None:
    runs: list[object] = []

    def _run(*args, **kwargs):
        runs.append(args)
        raise AssertionError("account status spawned")

    monkeypatch.setattr(model_catalog.subprocess, "run", _run)
    monkeypatch.setattr(model_catalog.shutil, "which", lambda name: "/usr/bin/agy" if name == "agy" else None)
    present = agy_account_status()
    assert present == {
        "logged_in": True,
        "source": "agy_cli",
        "source_label": "agy CLI (local)",
        "token_preview": "",
        "expires_at": None,
        "has_refresh_token": False,
    }
    assert "/usr/bin/agy" not in json.dumps(present)
    assert "home" not in present["source_label"].lower()

    monkeypatch.setattr(model_catalog.shutil, "which", lambda _name: None)
    assert agy_account_status() == {
        "logged_in": False,
        "source": None,
        "error": "Install the official agy CLI and sign in with `agy acp --login`.",
    }
    assert runs == []
    assert "agy_account_status" in model_catalog.__all__
    assert "fetch_picker_models" in model_catalog.__all__


def test_fetch_picker_models_deduplicates_families_and_caches_efforts(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    assert supported_reasoning_efforts("gemini-4-neon") is None
    assert DEFAULT_THOUGHT_LEVEL == "high"
    assert EFFORT_ORDER == ("low", "medium", "high", "xhigh")

    timeouts: list[float] = []

    def rows(**kwargs):
        timeouts.append(kwargs["timeout"])
        return [
            CatalogRow("gemini-4-neon-high", "Gemini 4 Neon (High)", "gemini-4-neon", "high"),
            CatalogRow("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)", "gemini-4-neon", "xhigh"),
            CatalogRow("gemini-4-neon-low", "Gemini 4 Neon (Low)", "gemini-4-neon", "low"),
            CatalogRow("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)", "claude-sonnet-5-5", "low"),
            CatalogRow("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)", "claude-sonnet-5-5", "high"),
            CatalogRow("claude-sonnet-5-5-medium", "Claude Sonnet 5.5 (Medium)", "claude-sonnet-5-5", "medium"),
            CatalogRow("gemini-pro-orchestrator", "Orchestrator", "gemini-pro-orchestrator", None),
        ]

    monkeypatch.setattr(model_catalog, "list_models", rows)
    expected = ["gemini-4-neon", "claude-sonnet-5-5", "gemini-pro-orchestrator"]
    assert fetch_picker_models(True) == expected
    assert fetch_picker_models(False) == expected
    assert timeouts == [15.0, 15.0]
    assert supported_reasoning_efforts("gemini-4-neon") == ("low", "high", "xhigh")
    assert supported_reasoning_efforts("gemini-4-neon-low") == ("low", "high", "xhigh")
    assert supported_reasoning_efforts("Gemini-4-Neon-High") == ("low", "high", "xhigh")
    assert supported_reasoning_efforts("claude-sonnet-5-5") == ("low", "medium", "high")
    assert supported_reasoning_efforts("gemini-pro-orchestrator") == ()
    assert supported_reasoning_efforts("unknown-model") is None
    assert supported_reasoning_efforts("") is None

    monkeypatch.setattr(model_catalog, "list_models", lambda **_kwargs: (_ for _ in ()).throw(AgyNotFoundError()))
    assert fetch_picker_models(False) is None
    # Failed refreshes do not wipe an already warmed effort cache.
    assert supported_reasoning_efforts("claude-sonnet-5-5") == ("low", "medium", "high")
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="agy", timeout=15)),
    )
    assert fetch_picker_models(True) is None
    monkeypatch.setattr(model_catalog, "list_models", lambda **_kwargs: [])
    assert fetch_picker_models(False) is None
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("listing failed")),
    )
    assert fetch_picker_models(False) is None


def test_summarize_families_preserves_order_and_canonical_effort_order() -> None:
    families, efforts = summarize_families(
        [
            CatalogRow("m1-xhigh", "M1 X", "m1", "xhigh"),
            CatalogRow("m1-low", "M1 L", "m1", "low"),
            CatalogRow("m1-high", "M1 H", "m1", "high"),
            CatalogRow("m1-medium", "M1 M", "m1", "medium"),
            CatalogRow("m2", "M2", "m2", None),
        ]
    )
    assert families == ["m1", "m2"]
    assert efforts == {
        "m1": ("low", "medium", "high", "xhigh"),
        "m2": (),
    }


def test_supported_reasoning_efforts_matches_mixed_case_catalog_keys(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: [
            CatalogRow("Gemini-X-High", "Gemini X High", "Gemini-X", "high"),
            CatalogRow("gemini-x-low", "Gemini X Low", "gemini-x", "low"),
            CatalogRow("Orch-Alpha", "Orch Alpha", "Orch-Alpha", None),
        ],
    )
    assert fetch_picker_models() == ["Gemini-X", "Orch-Alpha"]
    assert supported_reasoning_efforts("gemini-x") == ("low", "high")
    assert supported_reasoning_efforts("GEMINI-X") == ("low", "high")
    assert supported_reasoning_efforts("GEMINI-X-HIGH") == ("low", "high")
    assert supported_reasoning_efforts("orch-alpha") == ()

    # Direct cache update also unions efforts across casefold collisions.
    model_catalog._update_family_efforts_cache({"Foo": ("high",), "foo": ("low",)})
    assert supported_reasoning_efforts("FOO") == ("low", "high")
