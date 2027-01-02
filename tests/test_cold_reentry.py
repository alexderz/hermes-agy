"""Cold re-entry isolation: leaving and returning to Antigravity cannot reseed history.

Real fake-CLI subprocesses, real ``route_assignment`` / ``ensure`` / ``run_turn``.
Synthetic config/meter under disposable HERMES_HOME; no real login or network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import runtime
import session_proc
from fakes_proc import Agent, MemoryStore, boot

import test_cold_login_isolation as cold

_BINDING_KEY = cold._BINDING_KEY
_ALPHA_MARKERS = cold._ALPHA_MARKERS


@pytest.fixture(autouse=True)
def _reap() -> Any:
    yield
    session_proc.close_all()


def _stored_optional(world: Any) -> Any:
    return world.agent.session_db.values.get((world.agent.session_id, _BINDING_KEY))


def _seed_alpha_turn(world: Any, dirs: dict[str, str]) -> dict[str, Any]:
    world.write(cold._fake_config(session_id="acp-alpha-1", reply="alpha reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, [], "hello alpha", notices)
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    binding = cold._stored(world)
    assert binding["login_id"] == "alpha"
    assert binding["session_id"] == "acp-alpha-1"
    return binding


def _leave_agy(world: Any, old_binding: dict[str, Any]) -> None:
    patch = session_proc.route_assignment(
        event="model_changed",
        active=False,
        session_id=world.agent.session_id,
        existing_model_config={_BINDING_KEY: dict(old_binding)},
    )
    assert patch == {_BINDING_KEY: None}
    world.agent.session_db.values.pop((world.agent.session_id, _BINDING_KEY), None)
    session_proc.close_all()
    assert (world.agent.session_id, _BINDING_KEY) not in world.agent.session_db.values


def _reenter_other(world: Any, *, model: str = "claude-opus-5-5") -> dict[str, Any]:
    patch = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id=world.agent.session_id,
        model=model,
        previous_model="other",
        previous_provider="other",
        previous_api_mode="chat_completions",
        existing_model_config={},
    )
    assert isinstance(patch, dict) and isinstance(patch.get(_BINDING_KEY), dict)
    world.agent.session_db.values[(world.agent.session_id, _BINDING_KEY)] = dict(
        patch[_BINDING_KEY]
    )
    world.agent.model = model
    return patch


def _assert_no_markers_and_single_prompt(
    report: dict[str, Any], *, markers: tuple[str, ...] = _ALPHA_MARKERS
) -> None:
    for marker in markers:
        assert marker not in cold._all_method_text(report)
        assert marker not in cold._system_context_text(report)
        assert marker not in cold._prompt_text(report)
    assert len(cold._method_params(report, "session/prompt")) == 1


def _assert_history_notice(
    notices: list[tuple[str, str]], world: Any, dirs: dict[str, str]
) -> None:
    assert notices, "blocked prior history must be surfaced"
    text = " ".join(message for _, message in notices)
    assert any(word in text.lower() for word in ("transcript", "history", "login", "account"))
    for path in dirs.values():
        assert path not in text
        assert cold._root(path) not in text


# ---------------------------------------------------------------------------
# 1. Manager repro: leave AGY (binding deleted), re-enter from another provider
# ---------------------------------------------------------------------------


def test_reentry_from_other_provider_blocks_prior_history(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="reentry-other")
    old = _seed_alpha_turn(world, dirs)
    _leave_agy(world, old)

    patch = _reenter_other(world)
    assert patch[_BINDING_KEY].get("login_history_crossed") is True
    world.write(cold._fake_config(session_id="acp-beta-1", reply="beta reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report = world.report()

    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["beta"]
    assert "session/new" in cold._methods(report)
    assert "session/resume" not in cold._methods(report)
    assert "current only" in cold._prompt_text(report)
    _assert_no_markers_and_single_prompt(report)
    _assert_history_notice(notices, world, dirs)
    binding = cold._stored(world)
    assert binding["login_id"] == "beta"
    assert binding["login_root_id"] == cold._root(dirs["beta"])
    assert binding["login_history_crossed"] is True
    assert "acp-alpha-1" not in json.dumps(binding)


def test_reentry_from_other_provider_even_to_same_login_is_cold(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="reentry-same-login")
    old = _seed_alpha_turn(world, dirs)
    _leave_agy(world, old)

    patch = _reenter_other(world, model="gemini-4-neon")
    assert patch[_BINDING_KEY]["login_id"] == "alpha"
    assert patch[_BINDING_KEY].get("login_history_crossed") is True
    world.write(cold._fake_config(session_id="acp-alpha-2", reply="alpha again"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report = world.report()

    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    _assert_no_markers_and_single_prompt(report)
    _assert_history_notice(notices, world, dirs)
    binding = cold._stored(world)
    assert binding["login_id"] == "alpha"
    assert binding["login_history_crossed"] is True
    assert "acp-alpha-1" not in json.dumps(binding)


def test_reactivation_without_trustworthy_root_blocks_history(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="reactivate")
    _seed_alpha_turn(world, dirs)
    # Binding disappeared without a provider transition; host reactivates.
    session_proc.close_all()
    world.agent.session_db.values.pop((world.agent.session_id, _BINDING_KEY), None)
    patch = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id=world.agent.session_id,
        model="gemini-4-neon",
        previous_model="claude-opus-5-5",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={},
    )
    assert isinstance(patch, dict)
    assert patch[_BINDING_KEY].get("login_history_crossed") is True
    world.agent.session_db.values[(world.agent.session_id, _BINDING_KEY)] = dict(
        patch[_BINDING_KEY]
    )
    world.agent.model = "gemini-4-neon"
    world.write(cold._fake_config(session_id="acp-alpha-react", reply="alpha react"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    _assert_no_markers_and_single_prompt(report)
    _assert_history_notice(notices, world, dirs)
    assert cold._stored(world).get("login_history_crossed") is True


# ---------------------------------------------------------------------------
# 2. Distinguish route_assignment cases and departure deletion
# ---------------------------------------------------------------------------


def _write_meter_both(world: Any, dirs: dict[str, str]) -> None:
    accounts = {
        "alpha": cold._acct(
            cold._root(dirs["alpha"]),
            priority=0,
            label="Alpha",
            models=["gemini-4-neon", "claude-opus-5-5"],
        ),
        "beta": cold._acct(
            cold._root(dirs["beta"]),
            priority=1,
            label="Beta",
            models=["gemini-4-neon", "claude-opus-5-5"],
        ),
    }
    path = Path(world.profile_dir) / "plugin-data" / "model-routing" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": accounts}}),
        encoding="utf-8",
    )


def test_route_assignment_distinguishes_created_same_root_reassign_and_departure(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="route-table")
    _write_meter_both(world, dirs)

    # session_created: fresh pin without a restriction flag.
    created = session_proc.route_assignment(
        event="session_created",
        active=True,
        session_id="sess-cold",
        model="gemini-4-neon",
        existing_model_config={},
    )
    assert created == {
        _BINDING_KEY: {
            "login_id": "alpha",
            "login_root_id": cold._root(dirs["alpha"]),
            "login_model": "gemini-4-neon",
        }
    }

    # Same proven root (alpha keeps claude too): no restriction flag, thread kept.
    same_root_binding = {
        "session_id": "acp-alpha-1",
        "login_id": "alpha",
        "login_root_id": cold._root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
    }
    same = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id="sess-cold",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: dict(same_root_binding)},
    )
    assert same is not None
    value = same[_BINDING_KEY]
    assert value["login_id"] == "alpha"
    assert value["login_model"] == "claude-opus-5-5"
    assert value.get("session_id") == "acp-alpha-1"
    assert "login_history_crossed" not in value

    # AGY-to-AGY reassignment to a different root: restriction flag set.
    world2, dirs2 = cold._boot_world(monkeypatch, tmp_path, name="route-reassign")
    beta_only = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id="sess-cold",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={
            _BINDING_KEY: {
                "session_id": "acp-alpha-1",
                "login_id": "alpha",
                "login_root_id": cold._root(dirs2["alpha"]),
                "login_model": "gemini-4-neon",
            }
        },
    )
    assert beta_only is not None
    assert beta_only[_BINDING_KEY]["login_id"] == "beta"
    assert beta_only[_BINDING_KEY]["login_history_crossed"] is True
    assert "acp-alpha-1" not in json.dumps(beta_only)

    # Entering from another provider restricts even if a stale same-root binding
    # is still present in existing_model_config.
    from_other = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id="sess-cold",
        model="gemini-4-neon",
        previous_model="other",
        previous_provider="other",
        previous_api_mode="chat_completions",
        existing_model_config={_BINDING_KEY: dict(same_root_binding)},
    )
    assert from_other is not None
    assert from_other[_BINDING_KEY]["login_id"] == "alpha"
    assert from_other[_BINDING_KEY]["login_history_crossed"] is True
    assert "acp-alpha-1" not in json.dumps(from_other)

    # Departure deletion removes the whole binding, including a crossed marker.
    left = session_proc.route_assignment(
        event="model_changed",
        active=False,
        session_id="sess-cold",
        existing_model_config={
            _BINDING_KEY: {
                "session_id": "acp-beta-1",
                "login_id": "beta",
                "login_root_id": cold._root(dirs["beta"]),
                "login_model": "claude-opus-5-5",
                "login_history_crossed": True,
            }
        },
    )
    assert left == {_BINDING_KEY: None}
    assert session_proc.route_assignment(
        event="model_changed",
        active=False,
        session_id="sess-cold",
        existing_model_config={_BINDING_KEY: {"login_history_crossed": True}},
    ) == {_BINDING_KEY: None}
    assert (
        session_proc.route_assignment(
            event="model_changed",
            active=False,
            session_id="sess-cold",
            existing_model_config={},
        )
        is None
    )


def test_unconfigured_genuine_legacy_still_seeds_same_default_account(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, name="legacy", session_id="sess-cold", model="gemini-4-neon")
    world.write(cold._fake_config(session_id="acp-legacy-1", reply="legacy reply"))
    assert (
        session_proc.route_assignment(
            event="session_created",
            active=True,
            session_id="sess-cold",
            model="gemini-4-neon",
            existing_model_config={},
        )
        is None
    )
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, cold._prior_messages(), "current only", notices)
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) is None
    assert cold._ALPHA_USER in cold._prompt_text(report)
    assert cold._ALPHA_TOOL in cold._prompt_text(report)
    assert "current only" in cold._prompt_text(report)
    assert notices == []


# ---------------------------------------------------------------------------
# 3. Malformed crossed metadata fails closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", ["true", "false", 1, None, {"bad": "shape"}])
def test_malformed_crossed_metadata_is_treated_as_restricted(
    monkeypatch, tmp_path: Path, bad_value: Any
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="malformed-marker")
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = {
        "login_id": "alpha",
        "login_root_id": cold._root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": bad_value,
    }
    world.write(cold._fake_config(session_id="acp-alpha-bad", reply="alpha bad"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    _assert_no_markers_and_single_prompt(report)
    _assert_history_notice(notices, world, dirs)
    assert cold._stored(world)["login_history_crossed"] is True


def test_explicit_false_marker_means_unrestricted_same_root_seed(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="explicit-false")
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = {
        "login_id": "alpha",
        "login_root_id": cold._root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": False,
    }
    world.write(cold._fake_config(session_id="acp-alpha-false", reply="alpha false"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    assert cold._ALPHA_USER in cold._prompt_text(report)
    assert cold._ALPHA_ASSISTANT in cold._prompt_text(report)
    assert cold._ALPHA_TOOL in cold._prompt_text(report)
    assert "current only" in cold._prompt_text(report)
    assert notices == []
    stored = cold._stored(world)
    assert stored.get("login_history_crossed") is not True


# ---------------------------------------------------------------------------
# 4. Failed marker persistence fails closed across turns in the process
# ---------------------------------------------------------------------------


class _FailMarkerStore(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.marker_writes_failed = 0

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        for value in patch.values():
            if isinstance(value, dict) and value.get("login_history_crossed") is True:
                self.marker_writes_failed += 1
                raise RuntimeError("marker write failed")
        super().patch_model_config(session_id, patch)


def test_failed_marker_persistence_refuses_without_clean_binding(
    monkeypatch, tmp_path: Path
) -> None:
    store = _FailMarkerStore()
    world = boot(
        monkeypatch,
        tmp_path,
        name="persist-fail",
        session_id="sess-cold",
        model="gemini-4-neon",
        store=store,
    )
    dirs = cold._account_dirs(world, "alpha", "beta")
    cold._configure_accounts(world, dirs)
    cold._write_meter(world, dirs)
    world.write(cold._fake_config(session_id="acp-alpha-1", reply="first reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    report1 = world.report()
    assert first["completed"] is False
    assert first["error"] == "login_boundary_unpersisted"
    assert first["api_calls"] == 0
    assert first["failure_retryable"] is False
    assert "could not be saved" in first["final_response"]
    assert dirs["alpha"] not in first["final_response"]
    assert cold._root(dirs["alpha"]) not in first["final_response"]
    assert first["messages"] == cold._prior_messages()
    assert runtime.activate_fallback(world.agent, first) is False
    assert store.marker_writes_failed >= 1
    assert "session/prompt" not in cold._methods(report1)
    assert _stored_optional(world) is None
    assert cold._all_method_text(report1).count(cold._ALPHA_USER) == 0

    # Same-process restart: no clean binding was left behind, so the next
    # process/turn still fails closed or atomically restricts.
    session_proc.close_all()
    second_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=store,
    )
    world.write(
        {
            **cold._fake_config(session_id="acp-alpha-2", reply="second reply"),
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    notices2: list[tuple[str, str]] = []
    second = cold._run(
        world, second_agent, cold._prior_messages(), "later only", notices2
    )
    report2 = world.report()
    assert second["completed"] is False
    assert second["error"] == "login_boundary_unpersisted"
    assert second["messages"] == cold._prior_messages()
    assert runtime.activate_fallback(second_agent, second) is False
    assert "session/prompt" not in cold._methods(report2)
    assert cold._all_method_text(report2).count(cold._ALPHA_USER) == 0


def test_new_session_with_no_history_does_not_require_marker_write(
    monkeypatch, tmp_path: Path
) -> None:
    store = _FailMarkerStore()
    world = boot(
        monkeypatch,
        tmp_path,
        name="fresh-no-history",
        session_id="sess-cold",
        model="gemini-4-neon",
        store=store,
    )
    dirs = cold._account_dirs(world, "alpha", "beta")
    cold._configure_accounts(world, dirs)
    cold._write_meter(world, dirs)
    world.write(cold._fake_config(session_id="acp-alpha-fresh", reply="fresh reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, [], "fresh current only", notices)
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["alpha"]
    assert "fresh current only" in cold._prompt_text(report)
    assert notices == []
    assert store.marker_writes_failed == 0
    stored = world.agent.session_db.values[("sess-cold", _BINDING_KEY)]
    assert stored["login_id"] == "alpha"
    assert stored.get("login_history_crossed") is not True


# ---------------------------------------------------------------------------
# 5. Branch restriction and subsequent restart controls
# ---------------------------------------------------------------------------


def test_branch_pin_with_crossed_flag_blocks_and_clean_branch_still_seeds(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="branch-controls")
    world.write(cold._fake_config(session_id="acp-parent", reply="parent reply"))
    notices: list[tuple[str, str]] = []
    parent = cold._run(world, world.agent, [], "parent turn", notices)
    assert parent["completed"] is True
    copied = parent["messages"] + cold._prior_messages()

    blocked_sid = "sess-branch-blocked"
    blocked_store = MemoryStore()
    blocked_store.values[(blocked_sid, _BINDING_KEY)] = {
        "login_id": "alpha",
        "login_root_id": cold._root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
        "login_history_crossed": True,
    }
    blocked_agent = Agent(
        session_id=blocked_sid,
        platform="cli",
        model="gemini-4-neon",
        store=blocked_store,
    )
    world.write(cold._fake_config(session_id="acp-branch-blocked", reply="blocked reply"))
    blocked_notices: list[tuple[str, str]] = []
    blocked = cold._run(world, blocked_agent, copied, "branch only", blocked_notices)
    blocked_report = world.report()
    assert blocked["completed"] is True
    assert "session/new" in cold._methods(blocked_report)
    _assert_no_markers_and_single_prompt(blocked_report)
    _assert_history_notice(blocked_notices, world, dirs)
    assert "branch only" in cold._prompt_text(blocked_report)

    clean_sid = "sess-branch-clean"
    clean_store = MemoryStore()
    clean_store.values[(clean_sid, _BINDING_KEY)] = {
        "login_id": "alpha",
        "login_root_id": cold._root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
    }
    clean_agent = Agent(
        session_id=clean_sid,
        platform="cli",
        model="gemini-4-neon",
        store=clean_store,
    )
    world.write(cold._fake_config(session_id="acp-branch-clean", reply="clean reply"))
    clean_notices: list[tuple[str, str]] = []
    clean = cold._run(world, clean_agent, copied, "branch only", clean_notices)
    clean_report = world.report()
    assert clean["completed"] is True
    assert cold._ALPHA_USER in cold._prompt_text(clean_report)
    assert cold._ALPHA_TOOL in cold._prompt_text(clean_report)
    assert clean_notices == []


def test_reentry_marker_survives_restart_cold_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = cold._boot_world(monkeypatch, tmp_path, name="reentry-restart")
    old = _seed_alpha_turn(world, dirs)
    _leave_agy(world, old)
    _reenter_other(world)
    world.write(cold._fake_config(session_id="acp-beta-1", reply="beta reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(
        world, world.agent, cold._prior_messages(), "current only", notices
    )
    assert first["completed"] is True

    session_proc.close_all()
    restarted = Agent(
        session_id="sess-cold",
        platform="cli",
        model="claude-opus-5-5",
        store=world.agent.session_db,
    )
    world.write(
        {
            **cold._fake_config(session_id="acp-beta-restart", reply="beta restart"),
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    notices2: list[tuple[str, str]] = []
    second = cold._run(world, restarted, first["messages"], "after restart", notices2)
    report = world.report()
    assert second["completed"] is True
    assert "session/new" in cold._methods(report)
    assert cold._gemini_dir(cold._argv(world)) == dirs["beta"]
    _assert_no_markers_and_single_prompt(report)
    _assert_history_notice(notices2, world, dirs)
    assert "after restart" in cold._prompt_text(report)


# ---------------------------------------------------------------------------
# 6. Actual two-interpreter restart regression (portable, no absolute paths)
# ---------------------------------------------------------------------------

_TWO_PROCESS_WORKER = r"""
import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    for name in ("--plugin", "--phase", "--store-mode", "--run-dir", "--transfer-in", "--transfer-out", "--result"):
        ap.add_argument(name, default="")
    ap.add_argument("--session-id", default="sess-cold")
    args = ap.parse_args()
    plugin = Path(args.plugin).resolve()
    tests = plugin / "tests"
    for path in (str(tests), str(plugin)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import fakes_proc
    import test_cold_login_isolation as cold

    class MP:
        def setenv(self, key, value):
            os.environ[key] = str(value)
        def setattr(self, obj, name, value):
            setattr(obj, name, value)

    class FailStore(fakes_proc.MemoryStore):
        def __init__(self):
            super().__init__()
            self.marker_writes_failed = 0
        def patch_model_config(self, session_id, patch):
            for value in patch.values():
                if isinstance(value, dict) and value.get("login_history_crossed") is True:
                    self.marker_writes_failed += 1
                    raise RuntimeError("marker write failed")
            super().patch_model_config(session_id, patch)

    store = FailStore() if args.store_mode == "failing" else fakes_proc.MemoryStore()
    run = Path(args.run_dir)
    home = Path(os.environ["HERMES_HOME"])
    work = run / "work"
    work.mkdir(parents=True, exist_ok=True)
    phase_dir = run / ("phase-" + args.phase)
    phase_dir.mkdir(parents=True, exist_ok=True)
    world = fakes_proc.boot(
        MP(), phase_dir, name="proc", session_id=args.session_id,
        model="gemini-4-neon", home=home, work=work, store=store,
    )
    roots = {"alpha": str(run / "roots" / "alpha"), "beta": str(run / "roots" / "beta")}
    for root in roots.values():
        Path(root).mkdir(parents=True, exist_ok=True)
    config = {"plugins": {"entries": {"hermes-agy": {"accounts": {
        "alpha": {"label": "Alpha", "priority": 0, "gemini_dir": roots["alpha"]},
        "beta": {"label": "Beta", "priority": 1, "gemini_dir": roots["beta"]},
    }}}}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    now = datetime.now(UTC)
    observed = (now - timedelta(seconds=30)).isoformat()

    def acct(root_id, priority, label, models):
        pool = {"health": "ok", "eligible": True, "weekly_left": 80.0, "short_left": 70.0,
                "weekly_reset_at": None, "short_reset_at": None, "pace": 10.0}
        return {"label": label, "priority": priority, "root_id": root_id, "status": "ok",
                "observed_at": observed, "models": list(models),
                "pools": {"agy-gemini": dict(pool), "agy-3p": dict(pool)}}

    state = {"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": {
        "alpha": acct(cold._root(roots["alpha"]), 0, "Alpha", ["gemini-4-neon"]),
        "beta": acct(cold._root(roots["beta"]), 1, "Beta", ["gemini-4-neon", "claude-opus-5-5"]),
    }}}
    state_path = home / "plugin-data" / "model-routing" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    if args.phase == "2" and args.transfer_in:
        transfer_path = Path(args.transfer_in)
        data = json.loads(transfer_path.read_text()) if transfer_path.exists() else {}
        binding = data.get("binding") if isinstance(data, dict) else None
        if isinstance(binding, dict):
            store.values[(args.session_id, "hermes_agy_acp")] = dict(binding)
    cfg = cold._fake_config(session_id="acp-alpha-" + args.phase, reply="reply-" + args.phase)
    if args.phase == "2":
        cfg["errors"] = {
            "session/resume": {"code": -32601, "message": "missing"},
            "session/load": {"code": -32601, "message": "missing"},
        }
    world.write(cfg)
    notices = []
    result = cold._run(world, world.agent, cold._prior_messages(),
                       "phase" + args.phase + " current only", notices)
    report = world.report()
    after = store.values.get((args.session_id, "hermes_agy_acp"))
    if args.transfer_out:
        Path(args.transfer_out).write_text(json.dumps({
            "binding": dict(after) if isinstance(after, dict) else None,
        }), encoding="utf-8")
    text = cold._all_method_text(report)
    Path(args.result).write_text(json.dumps({
        "pid": os.getpid(),
        "completed": result.get("completed"),
        "error": result.get("error"),
        "api_calls": result.get("api_calls"),
        "failure_retryable": result.get("failure_retryable"),
        "final_response": result.get("final_response"),
        "notices": notices,
        "methods": cold._methods(report),
        "prompt_count": len(cold._method_params(report, "session/prompt")),
        "marker_count": sum(1 for m in cold._ALPHA_MARKERS if m in text),
        "binding": dict(after) if isinstance(after, dict) else None,
        "messages": result.get("messages"),
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize("store_mode", ["failing", "healthy"])
def test_two_actual_interpreters_preserve_restriction_across_restart(
    tmp_path: Path, store_mode: str
) -> None:
    plugin = Path(__file__).resolve().parents[1]
    tests_dir = Path(__file__).resolve().parent
    worker = tmp_path / "cold_two_process_worker.py"
    worker.write_text(_TWO_PROCESS_WORKER, encoding="utf-8")
    run_dir = tmp_path / "run"
    for sub in ("hermes", "user", "work", "roots/alpha", "roots/beta"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("__HERMES_ACTIVATED", None)
    env.pop("HERMES_AGY_SCOPE_ISOLATION", None)
    env.update(
        {
            "HOME": str(run_dir / "user"),
            "HERMES_HOME": str(run_dir / "hermes"),
            "TMPDIR": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    parts: list[str] = []
    for item in [
        str(tests_dir),
        str(plugin),
        *env.get("PYTHONPATH", "").split(os.pathsep),
    ]:
        if item and item not in parts:
            parts.append(item)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    transfer = run_dir / "transfer.json"
    results: list[dict[str, Any]] = []
    for phase in ("1", "2"):
        result_path = run_dir / f"phase{phase}.json"
        cmd = [
            sys.executable,
            "-B",
            str(worker),
            "--plugin",
            str(plugin),
            "--phase",
            phase,
            "--store-mode",
            store_mode,
            "--run-dir",
            str(run_dir),
            "--session-id",
            "sess-cold",
            "--result",
            str(result_path),
        ]
        if phase == "1":
            cmd += ["--transfer-out", str(transfer)]
        else:
            cmd += ["--transfer-in", str(transfer)]
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(run_dir),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        results.append(json.loads(result_path.read_text(encoding="utf-8")))
    first, second = results
    assert first["pid"] != second["pid"]
    for phase in (first, second):
        assert phase["marker_count"] == 0
        assert phase["prompt_count"] <= 1
        assert phase["methods"].count("session/prompt") == phase["prompt_count"]
    if store_mode == "failing":
        for phase in (first, second):
            assert phase["completed"] is False
            assert phase["error"] == "login_boundary_unpersisted"
            assert phase["api_calls"] == 0
            assert phase["failure_retryable"] is False
            assert phase["prompt_count"] == 0
            assert phase["binding"] is None
            assert "could not be saved" in phase["final_response"]
            assert phase["messages"] == cold._prior_messages()
    else:
        assert first["completed"] is True
        assert first["prompt_count"] == 1
        assert first["binding"]["login_history_crossed"] is True
        assert first["notices"]
        assert second["completed"] is True
        assert second["prompt_count"] == 1
        assert second["binding"]["login_history_crossed"] is True
        assert second["notices"]
        assert "session/new" in second["methods"]
