"""Plugin registration wires the pure route_assignment callback without spawning agy."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from providers import unregister_provider


repo_root = str(Path(__file__).resolve().parents[1])


def _load_package(monkeypatch):
    popen_calls = []

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: popen_calls.append(args))
    monkeypatch.setattr(shutil, "which", lambda *_args, **_kwargs: None)
    module_name = "g3assign_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(repo_root, "__init__.py"),
        submodule_search_locations=[repo_root],
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module_name, module, popen_calls


def test_register_wires_route_assignment_and_its_model_config_key(monkeypatch) -> None:
    module_name, module, popen_calls = _load_package(monkeypatch)
    unloads = []
    try:
        class Ctx:
            def __init__(self):
                self.specs = []

            def has_capability(self, name):
                return name == "delegated_runtime"

            def session_surface(self):
                return "cli"

            def register_delegated_runtime(self, spec_obj):
                self.specs.append(spec_obj)

            def on_unload(self, fn):
                unloads.append(fn)

        ctx = Ctx()
        module.register(ctx)
        assert len(ctx.specs) == 1
        spec = ctx.specs[0]
        session_proc = sys.modules[f"{module_name}.session_proc"]
        assert spec.route_assignment is session_proc.route_assignment
        assert spec.route_assignment_key == "hermes_agy_acp"
        assert popen_calls == []
    finally:
        for fn in unloads:
            try:
                fn()
            except Exception:
                pass
        unregister_provider("hermes-agy")
        for key in list(sys.modules):
            if key == module_name or key.startswith(module_name + "."):
                sys.modules.pop(key, None)
