"""Plugin entry: package load, capability gate, and unload. No agy process."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from agent.turn_recovery import activate_delegated_runtime_fallback
from providers import get_provider_profile, unregister_provider
import runtime


repo_root = str(Path(__file__).resolve().parents[1])
_SHIM = re.compile(
    r"try:\n(?:    from \.\w+ import [^\n]+\n)+except ImportError:\n(?:    from \w+ import [^\n]+\n)+",
    re.M,
)


def _drop(module_name: str) -> None:
    for key in list(sys.modules):
        if key == module_name or key.startswith(module_name + "."):
            sys.modules.pop(key, None)


def test_dual_shim_and_session_owner_have_no_private_home_key() -> None:
    for name in ("approval_policy.py", "session_proc.py", "runtime.py", "__init__.py"):
        text = Path(repo_root, name).read_text(encoding="utf-8")
        assert _SHIM.search(text), name
        assert "hermes_home_key" not in text
    session = Path(repo_root, "session_proc.py").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 soyelmismo" in session
    assert "Copyright (c) 2026 Alex Derzhi" in session
    assert "Derived from antigravity-subscription-directsdk (MIT)" in session


def test_package_register_gates_capability_and_unloads(monkeypatch) -> None:
    """Load the repo the way ``plugins_loader._load_directory_module`` does."""
    popen_calls: list[object] = []
    which_cmds: list[str] = []
    real_which = shutil.which

    def _which(cmd: str, *args, **kwargs):
        which_cmds.append(cmd)
        return real_which(cmd, *args, **kwargs)

    def _popen(*args, **kwargs):
        popen_calls.append(args)
        raise AssertionError("agy spawned")

    monkeypatch.setattr(shutil, "which", _which)
    monkeypatch.setattr(subprocess, "Popen", _popen)

    module_name = "g3pkg_" + uuid.uuid4().hex
    init_file = os.path.join(repo_root, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[repo_root],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    unloads: list = []
    try:
        spec.loader.exec_module(module)
        assert module.run_turn.__module__ == f"{module_name}.runtime"
        assert module.close_all.__module__ == f"{module_name}.session_proc"
        assert module.run_turn is not runtime.run_turn

        provider_calls: list = []
        unreg_calls: list = []
        close_calls: list = []
        real_register = module.register_provider
        real_unreg = module.unregister_provider
        real_close = module.close_all

        def spy_register(profile):
            provider_calls.append(profile)
            return real_register(profile)

        def spy_unreg(name, *, expected=None):
            unreg_calls.append((name, expected))
            return real_unreg(name, expected=expected)

        def spy_close(*, defer_active: bool = False):
            close_calls.append(defer_active)
            return real_close(defer_active=defer_active)

        module.register_provider = spy_register
        module.unregister_provider = spy_unreg
        module.close_all = spy_close

        class Ctx:
            def __init__(self, granted: bool) -> None:
                self.granted = granted
                self.surface_calls = 0
                self.specs: list = []
                self.unloads: list = []

            def has_capability(self, name: str) -> bool:
                return self.granted and name == "delegated_runtime"

            def session_surface(self) -> str:
                self.surface_calls += 1
                return "cli"

            def register_delegated_runtime(self, spec_obj) -> None:
                self.specs.append(spec_obj)

            def on_unload(self, fn) -> None:
                self.unloads.append(fn)

        denied = Ctx(False)
        module.register(denied)
        approval = sys.modules[f"{module_name}.approval_policy"]
        assert provider_calls == []
        assert denied.surface_calls == 0
        assert approval.get_surface_fn() is None
        assert module._PROFILE is None

        granted = Ctx(True)

        def surface() -> str:
            granted.surface_calls += 1
            return "cli"

        granted.session_surface = surface
        module.register(granted)
        unloads.extend(granted.unloads)
        assert granted.surface_calls == 0
        assert approval.get_surface_fn() is surface
        assert len(provider_calls) == 1
        profile = provider_calls[0]
        assert profile.name == "hermes-agy"
        assert profile.api_mode == "agy_acp_delegated"
        assert profile.display_name == "Antigravity (ACP)"
        assert profile.description == "Delegated Antigravity CLI provider over local ACP stdio"
        assert profile.auth_type == "oauth_external"
        assert profile.base_url == "agy://local"
        assert profile.supports_streaming is True
        assert profile.supports_health_check is False
        assert profile.supports_model_listing is True
        assert profile.account_card == {
            "name": "Antigravity (ACP)",
            "flow": "external",
            "cli_command": "agy acp --login",
        }
        assert profile.account_card == module.AGY_ACCOUNT_CARD
        assert profile.account_card is not module.AGY_ACCOUNT_CARD
        assert profile.account_status is module.agy_account_status
        assert profile.picker_catalog is module.fetch_picker_models
        assert profile.setup_reasoning_efforts is module.supported_reasoning_efforts
        assert profile.aliases == ()
        assert profile.env_vars == ()
        assert profile.process_command == "agy"
        assert profile.process_args == ("acp",)
        assert profile.catalog_credential_files == ()
        assert profile.classify_api_error is module.classify_api_error
        assert profile.supports_vision is True
        assert profile.models_dev_id == "google"
        gemini = profile.model_capabilities.get("gemini-4-neon-high", {})
        claude = profile.model_capabilities.get("claude-opus-5-5-minimal", {})
        assert gemini["supports_vision"] is True
        assert gemini["modalities"]["input"] == ["text", "image", "video", "audio", "pdf"]
        assert claude["supports_vision"] is True
        assert claude["modalities"]["input"] == ["text", "image", "pdf"]
        assert profile.model_capabilities.get("gpt-oss-unknown", {"closed": True}) == {"closed": True}
        assert module.classify_api_error("  Billing  ") == {
            "reason": "billing",
            "should_fallback": True,
        }
        assert module.classify_api_error(RuntimeError("billing"), message="billing") == {
            "reason": "billing",
            "should_fallback": True,
        }
        for sample in (
            "billing hard limit",
            "overloaded",
            "auth_required",
            "caller_kind_refused:oneshot",
            "rate_limit",
            "upstream_rate_limit",
            "unknown text",
        ):
            assert module.classify_api_error(RuntimeError(sample), message=sample) is None
        assert module._PROFILE is profile
        assert len(granted.specs) == 1
        loaded = granted.specs[0]
        pkg_runtime = sys.modules[f"{module_name}.runtime"]
        assert loaded.api_mode == "agy_acp_delegated"
        assert loaded.run_turn is module.run_turn
        assert loaded.activate_fallback is pkg_runtime.activate_fallback
        assert loaded.owns_authoritative_thread is True
        assert loaded.supports_hermes_compaction is False
        assert loaded.refuses_checkpoint_required is True
        assert loaded.background_review_fallback_mode is None
        assert loaded.lease_host_id is None
        assert loaded.close_session is pkg_runtime.close_session
        assert "agy" not in which_cmds
        assert popen_calls == []

        assert granted.unloads
        granted.unloads[0]()
        assert close_calls == [True]
        assert approval.get_surface_fn() is None
        assert module._PROFILE is None
        assert unreg_calls == [("hermes-agy", profile)]
        assert "agy" not in which_cmds
        assert popen_calls == []
    finally:
        for fn in unloads:
            try:
                fn()
            except Exception:
                pass
        unregister_provider("hermes-agy")
        _drop(module_name)


def test_account_status_and_picker_do_not_spawn_from_register(monkeypatch) -> None:
    """Register passes callables. Status and the picker do not spawn ``agy``."""
    popen_calls: list[object] = []
    run_calls: list[object] = []
    which_cmds: list[str] = []

    def _which(cmd: str, *args, **kwargs):
        which_cmds.append(cmd)
        return None

    def _popen(*args, **kwargs):
        popen_calls.append(args)
        raise AssertionError("agy spawned")

    def _run(*args, **kwargs):
        run_calls.append(args)
        raise AssertionError("subprocess run")

    monkeypatch.setattr(shutil, "which", _which)
    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(subprocess, "run", _run)

    module_name = "g3status_" + uuid.uuid4().hex
    init_file = os.path.join(repo_root, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[repo_root],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    unloads: list = []
    try:
        spec.loader.exec_module(module)

        class Ctx:
            def has_capability(self, name: str) -> bool:
                return name == "delegated_runtime"

            def session_surface(self) -> str:
                return "cli"

            def register_delegated_runtime(self, spec_obj) -> None:
                del spec_obj

            def on_unload(self, fn) -> None:
                unloads.append(fn)

        module.register(Ctx())
        assert "agy" not in which_cmds
        assert popen_calls == []
        assert run_calls == []
        profile = get_provider_profile("hermes-agy")
        catalog = sys.modules[f"{module_name}.model_catalog"]

        monkeypatch.setattr(catalog.shutil, "which", lambda name: "/usr/bin/agy" if name == "agy" else None)
        present = profile.account_status()
        assert present == {
            "logged_in": True,
            "source": "agy_cli",
            "source_label": "agy CLI (local)",
            "token_preview": "",
            "expires_at": None,
            "has_refresh_token": False,
        }
        encoded = json.dumps(present)
        assert "/usr/bin/agy" not in encoded
        assert "home" not in present["source_label"].lower()

        monkeypatch.setattr(catalog.shutil, "which", lambda _name: None)
        assert profile.account_status() == {
            "logged_in": False,
            "source": None,
            "error": "Install the official agy CLI and sign in with `agy acp --login`.",
        }

        timeouts: list[float] = []

        def rows(**kwargs):
            timeouts.append(kwargs["timeout"])
            return [
                catalog.CatalogRow("gemini-high", "Gemini High", "gemini", "high"),
                catalog.CatalogRow("gemini-low", "Gemini Low", "gemini", "low"),
                catalog.CatalogRow("orchestrator", "Orchestrator", "orchestrator", None),
            ]

        monkeypatch.setattr(catalog, "_FAMILY_EFFORTS_CACHE", None)
        assert profile.supported_reasoning_efforts("gemini") is None
        monkeypatch.setattr(catalog, "list_models", rows)
        assert profile.picker_catalog(True) == ["gemini", "orchestrator"]
        assert profile.picker_catalog(False) == ["gemini", "orchestrator"]
        assert profile.supported_reasoning_efforts("gemini") == ("low", "high")
        assert profile.supported_reasoning_efforts("gemini-low") == ("low", "high")
        assert profile.supported_reasoning_efforts("orchestrator") == ()
        assert profile.setup_reasoning_efforts("gemini") == ("low", "high")
        assert timeouts == [15.0, 15.0]

        def raise_missing(**_kwargs):
            raise catalog.AgyNotFoundError()

        def raise_timeout(**_kwargs):
            raise subprocess.TimeoutExpired(cmd="agy", timeout=15)

        def raise_os(**_kwargs):
            raise OSError("listing failed")

        monkeypatch.setattr(catalog, "list_models", raise_missing)
        assert profile.picker_catalog(False) is None
        monkeypatch.setattr(catalog, "list_models", raise_timeout)
        assert profile.picker_catalog(True) is None
        monkeypatch.setattr(catalog, "list_models", lambda **_kwargs: [])
        assert profile.picker_catalog(False) is None
        monkeypatch.setattr(catalog, "list_models", raise_os)
        assert profile.picker_catalog(False) is None
        assert popen_calls == []
        assert run_calls == []
        assert "agy" not in which_cmds
    finally:
        for fn in unloads:
            try:
                fn()
            except Exception:
                pass
        unregister_provider("hermes-agy")
        _drop(module_name)


def test_flat_load_uses_absolute_imports(monkeypatch) -> None:
    popen_calls: list[object] = []

    def _popen(*args, **kwargs):
        popen_calls.append(args)
        raise AssertionError("agy spawned")

    monkeypatch.setattr(subprocess, "Popen", _popen)
    flat_name = "g3flat_" + uuid.uuid4().hex
    init_file = os.path.join(repo_root, "__init__.py")
    spec = importlib.util.spec_from_file_location(flat_name, init_file)
    assert spec is not None and spec.loader is not None
    # A file named __init__.py is inferred as a package. Clear that so this
    # load has no parent and the absolute-import branch runs.
    spec.submodule_search_locations = None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = None
    sys.modules[flat_name] = module
    try:
        spec.loader.exec_module(module)
        assert module.run_turn.__module__ == "runtime"
        assert module.run_turn is runtime.run_turn
        assert module.close_all.__module__ == "session_proc"
        assert popen_calls == []
    finally:
        unregister_provider("hermes-agy")
        _drop(flat_name)


def _load_registered_module():
    module_name = "g3pkg_" + uuid.uuid4().hex
    init_file = os.path.join(repo_root, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[repo_root],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module_name, module


def _rollback_spies(module):
    registered: list = []
    removed: list = []
    real_register = module.register_provider
    real_unreg = module.unregister_provider

    def spy_register(profile):
        registered.append(profile)
        return real_register(profile)

    def spy_unreg(name, *, expected=None):
        removed.append((name, expected))
        return real_unreg(name, expected=expected)

    module.register_provider = spy_register
    module.unregister_provider = spy_unreg
    return registered, removed


def test_register_rolls_back_when_delegated_runtime_fails() -> None:
    module_name, module = _load_registered_module()
    registered, removed = _rollback_spies(module)

    class Ctx:
        def has_capability(self, name: str) -> bool:
            return name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj) -> None:
            del spec_obj
            raise RuntimeError("spec failed")

        def on_unload(self, fn) -> None:
            del fn
            raise AssertionError("unload attached after spec failure")

    try:
        with pytest.raises(RuntimeError, match="spec failed"):
            module.register(Ctx())
        assert len(registered) == 1
        assert removed == [("hermes-agy", registered[0])]
        assert module._PROFILE is None
        approval = sys.modules[f"{module_name}.approval_policy"]
        assert approval.get_surface_fn() is None
        assert get_provider_profile("hermes-agy") is None
    finally:
        unregister_provider("hermes-agy")
        _drop(module_name)


def test_register_rolls_back_when_unload_hook_fails() -> None:
    module_name, module = _load_registered_module()
    registered, removed = _rollback_spies(module)
    specs: list = []

    class Ctx:
        def has_capability(self, name: str) -> bool:
            return name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj) -> None:
            specs.append(spec_obj)

        def on_unload(self, fn) -> None:
            del fn
            raise RuntimeError("unload failed")

    try:
        with pytest.raises(RuntimeError, match="unload failed"):
            module.register(Ctx())
        assert len(specs) == 1
        assert len(registered) == 1
        assert removed == [("hermes-agy", registered[0])]
        assert module._PROFILE is None
        approval = sys.modules[f"{module_name}.approval_policy"]
        assert approval.get_surface_fn() is None
        assert get_provider_profile("hermes-agy") is None
    finally:
        unregister_provider("hermes-agy")
        _drop(module_name)


def test_register_fails_cleanly_when_unregister_provider_is_absent(monkeypatch) -> None:
    import providers as providers_mod

    assert get_provider_profile("hermes-agy") is None
    monkeypatch.delattr(providers_mod, "unregister_provider", raising=False)
    module_name, module = _load_registered_module()
    registered_calls: list = []
    spec_calls: list = []
    unload_calls: list = []
    real_register = module.register_provider

    def spy_register(profile):
        registered_calls.append(profile)
        return real_register(profile)

    module.register_provider = spy_register

    class Ctx:
        def __init__(self, *, granted: bool = True) -> None:
            self.granted = granted

        def has_capability(self, name: str) -> bool:
            return self.granted and name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj) -> None:
            spec_calls.append(spec_obj)

        def on_unload(self, fn) -> None:
            unload_calls.append(fn)

    try:
        assert module.unregister_provider is None
        # Without capability grant, register returns early without raising.
        module.register(Ctx(granted=False))
        assert registered_calls == []
        assert get_provider_profile("hermes-agy") is None

        # With capability grant, missing unregister_provider fails up front
        # BEFORE register_provider so no live provider can ever be leaked.
        with pytest.raises(RuntimeError, match="unregister_provider"):
            module.register(Ctx(granted=True))
        assert registered_calls == []
        assert spec_calls == []
        assert unload_calls == []
        assert module._PROFILE is None
        approval = sys.modules[f"{module_name}.approval_policy"]
        assert approval.get_surface_fn() is None
        assert get_provider_profile("hermes-agy") is None
    finally:
        _drop(module_name)
