"""Effort vocabulary lookup stays scoped to the actual login root."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import pytest

import model_catalog
import session_proc


def _proc(root_id: str | None = None) -> session_proc.Proc:
    kwargs: dict[str, object] = {
        "popen": None,
        "client": None,
        "cwd": "/tmp",
        "dirs_fingerprint": "fp",
    }
    if root_id is not None:
        kwargs["login_root_id"] = root_id
    return session_proc.Proc(**kwargs)


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch) -> None:
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    monkeypatch.setattr(model_catalog, "_ACCOUNT_FAMILY_EFFORTS_CACHES", {})


def test_cold_effort_lookup_reads_only_the_proc_login_root() -> None:
    model_catalog._update_family_efforts_cache(
        {"gemini-4-neon": ("low", "high", "xhigh")}, account_key="default"
    )
    model_catalog._update_family_efforts_cache(
        {"gemini-4-neon": ("low", "high")}, account_key="root-b"
    )
    named = _proc("root-b")
    assert session_proc._supported_efforts_for(named, "gemini-4-neon") == ("low", "high")
    other = _proc("root-c")
    assert session_proc._supported_efforts_for(other, "gemini-4-neon") is None
    legacy = _proc()
    assert session_proc._supported_efforts_for(legacy, "gemini-4-neon") == (
        "low",
        "high",
        "xhigh",
    )


def test_cold_effort_lookup_never_unions_accounts() -> None:
    model_catalog._update_family_efforts_cache(
        {"gemini-4-neon": ("low", "high")}, account_key="root-a"
    )
    model_catalog._update_family_efforts_cache(
        {"gemini-4-neon": ("medium", "xhigh")}, account_key="root-b"
    )
    assert session_proc._supported_efforts_for(_proc("root-a"), "gemini-4-neon") == (
        "low",
        "high",
    )
    assert session_proc._supported_efforts_for(_proc("root-b"), "gemini-4-neon") == (
        "medium",
        "xhigh",
    )
    assert session_proc._supported_efforts_for(_proc("root-c"), "gemini-4-neon") is None


def _write_config(monkeypatch, tmp_path: Path, body: str | None) -> None:
    home = tmp_path / "hermes-home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    config = home / "config.yaml"
    if body is None:
        config.unlink(missing_ok=True)
    else:
        config.write_text(body, encoding="utf-8")


def _profile_efforts(
    monkeypatch,
    model: str,
    *,
    default_cache: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...] | None:
    """Call the provider profile on a fresh package copy with its own caches."""
    root = Path(__file__).resolve().parents[1]
    name = "effort_scope_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = name
    module.__path__ = [str(root)]
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        pkg_mc = sys.modules[f"{name}.model_catalog"]
        monkeypatch.setattr(pkg_mc, "_FAMILY_EFFORTS_CACHE", None)
        monkeypatch.setattr(pkg_mc, "_ACCOUNT_FAMILY_EFFORTS_CACHES", {})
        if default_cache:
            pkg_mc._update_family_efforts_cache(default_cache, account_key="default")
        profile = object.__new__(module._AgyProviderProfile)
        return profile.supported_reasoning_efforts(model)
    finally:
        for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
            sys.modules.pop(key, None)


_DEFAULT_CACHE = {"gemini-4-neon": ("low", "high", "xhigh")}


def test_unbound_provider_profile_prefers_unknown_when_named_accounts_exist(
    monkeypatch, tmp_path: Path
) -> None:
    gemini = tmp_path / "gemini-ultra"
    gemini.mkdir()
    _write_config(
        monkeypatch,
        tmp_path,
        "plugins:\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      accounts:\n"
        "        ultra:\n"
        "          label: Ultra\n"
        "          priority: 0\n"
        f"          gemini_dir: {gemini}\n",
    )
    assert _profile_efforts(monkeypatch, "gemini-4-neon", default_cache=_DEFAULT_CACHE) is None


def test_unbound_provider_profile_prefers_unknown_for_mixed_accounts(
    monkeypatch, tmp_path: Path
) -> None:
    gemini = tmp_path / "gemini-ultra"
    gemini.mkdir()
    _write_config(
        monkeypatch,
        tmp_path,
        "plugins:\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      accounts:\n"
        "        default:\n"
        "          label: Original\n"
        "        ultra:\n"
        "          label: Ultra\n"
        "          priority: 0\n"
        f"          gemini_dir: {gemini}\n",
    )
    assert _profile_efforts(monkeypatch, "gemini-4-neon", default_cache=_DEFAULT_CACHE) is None


def test_unbound_provider_profile_keeps_legacy_default_cache(
    monkeypatch, tmp_path: Path
) -> None:
    _write_config(monkeypatch, tmp_path, None)
    assert _profile_efforts(
        monkeypatch, "gemini-4-neon", default_cache=_DEFAULT_CACHE
    ) == ("low", "high", "xhigh")


def test_unbound_provider_profile_keeps_genuine_explicit_default(
    monkeypatch, tmp_path: Path
) -> None:
    _write_config(
        monkeypatch,
        tmp_path,
        "plugins:\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      accounts:\n"
        "        default:\n"
        "          label: Original login\n",
    )
    assert _profile_efforts(
        monkeypatch, "gemini-4-neon", default_cache=_DEFAULT_CACHE
    ) == ("low", "high", "xhigh")


def test_unbound_provider_profile_returns_unknown_for_invalid_accounts(
    monkeypatch, tmp_path: Path
) -> None:
    _write_config(
        monkeypatch,
        tmp_path,
        "plugins:\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      accounts:\n"
        "        ultra:\n"
        "          label: Ultra\n"
        "          priority: 0\n",
    )
    assert _profile_efforts(monkeypatch, "gemini-4-neon", default_cache=_DEFAULT_CACHE) is None


def test_readme_named_sign_in_example_uses_top_level_cli_form() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "agy --gemini_dir=/opt/agy-logins/ultra-a login --no-browser" in readme
    assert "agy acp --gemini-dir /opt/agy-logins/ultra-a --login" not in readme
