"""Return after account settings disappear and readback regression tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import session_proc
from fakes_proc import Agent, MemoryStore

import test_cold_login_isolation as cold
import test_grant_runtime as gr
import test_override_clear as oc

_BINDING_KEY = "hermes_agy_acp"
_RESERVE_USER = oc._RESERVE_USER
_RESERVE_REPLY = oc._RESERVE_REPLY
_RESERVE_TOOL = "RESERVE_PRIVATE_TOOL_CANARY_0c"
_MARKERS = (_RESERVE_USER, _RESERVE_REPLY, _RESERVE_TOOL)


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Any:
    clock = gr._Clock(gr.NOW)
    monkeypatch.setattr(session_proc, "_utcnow", clock, raising=False)
    yield clock
    session_proc.set_verified_host_identity_resolver(None)
    session_proc.close_all()


@pytest.fixture(autouse=True)
def host_identity() -> Any:
    ident = gr._Identity()
    session_proc.set_verified_host_identity_resolver(ident)
    yield ident
    session_proc.set_verified_host_identity_resolver(None)


def _route(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "event": "model_changed",
        "active": True,
        "session_id": "sess-cold",
        "profile_id": "default",
        "model": "gemini-4-neon",
        "provider": "hermes-agy",
        "base_url": "agy://local",
        "api_mode": "agy_acp_delegated",
        "previous_model": "gpt-5",
        "previous_provider": "openai",
        "previous_base_url": "https://api.openai.com",
        "previous_api_mode": "chat_completions",
        "existing_model_config": {},
    }
    kwargs.update(overrides)
    return session_proc.route_assignment(**kwargs)


def test_two_hop_unconfigured_return_writes_only_no_seed_marker(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs, first, history = oc._reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="reentry-unconfigured"
    )
    full_history = history + [{"role": "tool", "content": _RESERVE_TOOL}]
    old_binding = dict(gr._stored(world))

    # Departure activation path removes the binding; release prior grant too.
    departure = _route(active=False, existing_model_config={_BINDING_KEY: old_binding})
    assert departure == {_BINDING_KEY: None}
    world.agent.session_db.values.pop(("sess-cold", _BINDING_KEY), None)
    assert gr._release(world, clock, scope_kind="project", scope_id="proj-a")
    oc._remove_accounts(world)

    # Re-entry from another provider with no configured accounts: marker only.
    patch = _route(existing_model_config={})
    assert patch == {_BINDING_KEY: {"login_history_crossed": True}}
    dumped = json.dumps(patch)
    for forbidden in (
        "login_id",
        "login_root_id",
        "login_model",
        "login_override",
        "session_id",
        "acp-reserve-1",
    ):
        assert forbidden not in dumped
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(
        patch[_BINDING_KEY]
    )

    # Cold restart with no accounts: a protected binding must refuse before any
    # client spawn/fork/resume/prompt and keep only its restriction marker.
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-default-reentry", reply="default reply"))
    spawns_before = world.spawns()
    report_before = world.report()
    notices: list[tuple[str, str]] = []
    result = cold._run(world, agent2, full_history, "reentered current", notices)
    assert result["completed"] is False
    assert world.spawns() == spawns_before
    assert world.report() == report_before
    assert "reentered current" not in cold._prompt_text(world.report())
    for marker in _MARKERS:
        assert marker not in cold._all_method_text(world.report())
    binding = gr._stored(world)
    assert binding == {"login_history_crossed": True}


def test_configured_return_pin_and_ordinary_same_account_controls(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs, first, history = oc._reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="reentry-configured"
    )
    old_binding = dict(gr._stored(world))
    assert _route(active=False, existing_model_config={_BINDING_KEY: old_binding}) == {
        _BINDING_KEY: None
    }
    world.agent.session_db.values.pop(("sess-cold", _BINDING_KEY), None)
    gr._release(world, clock, scope_kind="project", scope_id="proj-a")
    gr._write_meter(world, dirs, clock, exhausted=set())

    # Accounts still configured: existing activation patch writes new ordinary
    # pin + restriction, dropping old handle/override.
    patch = _route(existing_model_config={})
    assert patch is not None
    value = patch[_BINDING_KEY]
    assert value["login_id"] == "primary"
    assert value["login_root_id"] == gr._root(dirs["primary"])
    assert value["login_history_crossed"] is True
    assert "login_override" not in value
    assert "acp-reserve-1" not in json.dumps(value)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(value)
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-primary-reentry", reply="primary reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(
        world, agent2, history + [{"role": "tool", "content": _RESERVE_TOOL}],
        "configured return current", notices
    )
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    for marker in _MARKERS:
        assert marker not in cold._all_method_text(report)
    assert "configured return current" in cold._prompt_text(report)

    # Ordinary same-account model_changed stays ordinary and unchanged.
    same_binding = {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
    }
    assert (
        _route(
            previous_provider="hermes-agy",
            previous_api_mode="agy_acp_delegated",
            previous_model="gemini-4-neon",
            existing_model_config={_BINDING_KEY: dict(same_binding)},
        )
        is None
    )


def test_no_previous_route_information_stays_never_switched_legacy(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="never-switched")
    oc._remove_accounts(world)
    assert (
        _route(
            previous_provider=None,
            previous_api_mode=None,
            previous_model=None,
            existing_model_config={},
        )
        is None
    )
    history = [
        {"role": "user", "content": _RESERVE_USER},
        {"role": "assistant", "content": _RESERVE_REPLY},
        {"role": "tool", "content": _RESERVE_TOOL},
    ]
    world.write(cold._fake_config(session_id="acp-legacy-1", reply="legacy reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, history, "never switched", notices)
    assert result["completed"] is True
    assert notices == []
    prompt = cold._prompt_text(world.report())
    assert _RESERVE_USER in prompt and _RESERVE_TOOL in prompt
    assert cold._gemini_dir(cold._argv(world)) is None


def test_inactive_deletion_contract_unchanged(monkeypatch, tmp_path: Path, clock: Any, host_identity: Any) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="inactive-contract")
    assert _route(active=False, existing_model_config={}) is None
    binding = {"login_id": "primary", "login_history_crossed": True}
    assert _route(active=False, existing_model_config={_BINDING_KEY: binding}) == {
        _BINDING_KEY: None
    }


def test_valid_grant_still_active_after_transient_clear(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs, first, history = oc._reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="active-transient-clear"
    )
    assert session_proc.clear_binding(world.agent) is True
    cleared = gr._stored(world)
    assert cleared["login_override"]["login_id"] == "reserve"
    assert cleared["login_history_crossed"] is True
    assert "session_id" not in cleared
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-reserve-2", reply="reserve reply 2"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, agent2, history, "after transient clear", notices)
    report = world.report()
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "session/new" in cold._methods(report)
    assert "after transient clear" in cold._prompt_text(report)
    for marker in _MARKERS:
        assert marker not in cold._all_method_text(report)
    assert notices  # blocked prior history visible
    binding = gr._stored(world)
    assert binding.get("login_id") is None
    assert binding["login_override"]["login_id"] == "reserve"
    assert binding["login_history_crossed"] is True
    assert binding["session_id"] == "acp-reserve-2"


class _MergeOverrideStore(MemoryStore):
    """Host store that merges patch values and retains an omitted old override."""

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        merged_patch: dict[str, Any] = {}
        for key, value in patch.items():
            old = self.values.get((session_id, key))
            if (
                isinstance(value, dict)
                and isinstance(old, dict)
                and "login_override" in old
                and "login_override" not in value
            ):
                merged = dict(value)
                merged["login_override"] = old["login_override"]
                merged_patch[key] = merged
            else:
                merged_patch[key] = value
        super().patch_model_config(session_id, merged_patch)


def test_binding_landed_rejects_stale_stored_override_when_request_omits_it(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="stale-readback")
    override = {
        "login_id": "reserve",
        "login_root_id": gr._root(dirs["reserve"]),
        "source": "grant",
    }
    agent = Agent(
        session_id="sess-readback",
        platform="cli",
        model="gemini-4-neon",
        store=_MergeOverrideStore(),
    )
    agent.session_db.values[("sess-readback", _BINDING_KEY)] = {
        "login_override": override,
        "session_id": "acp-old",
        "cwd": str(world.work),
    }
    requested = {"login_history_crossed": True}
    assert session_proc._binding_landed(agent.session_db, "sess-readback", requested) is False
    assert session_proc._write_binding_value(agent, requested) is False
    stored = agent.session_db.values[("sess-readback", _BINDING_KEY)]
    assert stored["login_override"] == override
    assert session_proc._binding_landed(agent.session_db, "sess-readback", requested) is False

    # Positive controls: proper replacement lands, and matching override lands.
    world.write(cold._fake_config(session_id="acp-readback", reply="ok"))
    normal = MemoryStore()
    normal.values[("sess-readback", _BINDING_KEY)] = {
        "login_override": override,
        "session_id": "acp-old",
    }
    normal_agent = Agent(
        session_id="sess-readback",
        platform="cli",
        model="gemini-4-neon",
        store=normal,
    )
    assert session_proc._write_binding_value(normal_agent, requested) is True
    assert session_proc._binding_landed(normal, "sess-readback", requested) is True
    with_override = {"login_override": override, "login_history_crossed": True}
    assert session_proc._binding_landed(
        _MergeOverrideStore(), "sess-readback", with_override
    ) is False  # empty store
    store2 = _MergeOverrideStore()
    store2.values[("sess-readback", _BINDING_KEY)] = {
        "login_override": override,
        "login_history_crossed": True,
    }
    assert session_proc._binding_landed(store2, "sess-readback", with_override) is True
