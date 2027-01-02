"""Protected-history sessions must refuse to open a default client without accounts."""

from __future__ import annotations

import copy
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
_HISTORY = [{"role": "user", "content": "protected history user text"}]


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


def _restricted_pin(world: Any, dirs: dict[str, str], *, native: str = "acp-old") -> dict[str, Any]:
    return {
        "login_id": "primary",
        "login_root_id": gr._root(dirs["primary"]),
        "login_model": "gemini-4-neon",
        "session_id": native,
        "acp_session_id": native,
        "cwd": str(world.work),
        "login_history_crossed": True,
    }


def _configured_live_parent(monkeypatch, tmp_path: Path, clock: Any, name: str):
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name=name, exhausted=set())
    world.write(cold._fake_config(session_id="acp-live-parent", reply="parent reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "start parent", notices)
    assert first["completed"] is True
    return world, dirs


def test_restricted_ordinary_pin_refuses_before_spawn_and_preserves_binding(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="restricted-pin", exhausted=set())
    binding = _restricted_pin(world, dirs)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = copy.deepcopy(binding)
    oc._remove_accounts(world)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    spawns_before = world.spawns()
    report_before = world.report()
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, _HISTORY, "must refuse", notices)
    assert result["completed"] is False
    assert world.spawns() == spawns_before == 0
    assert world.report() == report_before
    assert gr._stored(world) == binding  # ordinary pin, marker and stored native id preserved

    # Cold restart keeps refusing with the binding untouched.
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold", platform="cli", model="gemini-4-neon",
        store=world.agent.session_db,
    )
    result2 = cold._run(world, agent2, _HISTORY, "still refused", [])
    assert result2["completed"] is False
    assert world.spawns() == 0
    assert world.report() == report_before
    assert gr._stored(world) == binding


def test_marker_only_binding_and_children_grandchildren_refuse_without_spawn(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="restricted-marker", exhausted=set())
    marker = {"login_history_crossed": True}
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(marker)
    oc._remove_accounts(world)
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    report_before = world.report()
    result = cold._run(world, world.agent, _HISTORY, "marker-only refuse", [])
    assert result["completed"] is False
    assert world.spawns() == 0
    assert world.report() == report_before
    assert gr._stored(world) == marker

    # Detached child and grandchild inherit the restricted parent snapshot.
    for sid, snapshot in (
        ("sess-child", {_BINDING_KEY: {"login_history_crossed": True, "session_id": "acp-parent"}}),
        ("sess-grandchild", {_BINDING_KEY: {"login_history_crossed": True}}),
    ):
        child = Agent(
            session_id=sid, platform="cli", model="gemini-4-neon", store=MemoryStore(),
        )
        child._persist_disabled = True
        child._inherited_model_config = snapshot
        with pytest.raises(session_proc.LoginUnavailable):
            session_proc.ensure(child, model="gemini-4-neon")
        assert world.spawns() == 0
        assert world.report() == report_before
        assert child.session_db.values == {}


def test_cached_live_pin_and_handle_cannot_discard_restriction(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = _configured_live_parent(monkeypatch, tmp_path, clock, "cached-pin")
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None and proc.login_pin is not None
    # Stored binding becomes marker-only while the live child keeps its cached pin.
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = {"login_history_crossed": True}
    oc._remove_accounts(world)
    identity = session_proc._session_identity_binding(
        world.agent, review_attempt=False, review_parent_binding=None,
        cand=proc, configured=False,
    )
    assert session_proc._history_restricted(identity) is True
    spawns_before = world.spawns()
    report_before = world.report()
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(world.agent, model="gemini-4-neon")
    assert world.spawns() == spawns_before
    assert world.report() == report_before
    assert gr._stored(world) == {"login_history_crossed": True}
    assert proc.active_turns == 0


def test_warm_and_cold_compaction_refuse_restricted_unconfigured(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = _configured_live_parent(monkeypatch, tmp_path, clock, "compact-refuse")
    binding = _restricted_pin(world, dirs, native="acp-live-parent")
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    oc._remove_accounts(world)
    spawns_before = world.spawns()
    nonce = "protected_compact_nonce_01"
    world.write(cold._fake_config(session_id="acp-live-parent", reply="never"))
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    assert outcome == {
        "compacted": False,
        "noop": True,
        "aborted": False,
        "headline": "Compaction did not run.",
        "token_line": "",
        "note": "The request was refused before any compaction was sent; nothing changed.",
        "error": "",
        "reply_text": "",
    }
    assert world.spawns() == spawns_before
    assert nonce not in cold._all_method_text(world.report())
    assert gr._stored(world) == binding
    # Cold compaction on a fresh agent also refuses before any spawn.
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold", platform="cli", model="gemini-4-neon",
        store=world.agent.session_db,
    )
    cold_outcome = session_proc.compact_session(agent2, focus_topic=nonce, timeout=4)
    assert cold_outcome == {
        "compacted": False,
        "noop": True,
        "aborted": False,
        "headline": "Compaction did not run.",
        "token_line": "",
        "note": "The request was refused before any compaction was sent; nothing changed.",
        "error": "",
        "reply_text": "",
    }
    assert world.spawns() == spawns_before
    assert gr._stored(world) == binding


def test_durable_and_live_branch_forks_and_review_fork_refuse_restricted_unconfigured(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    world, dirs = _configured_live_parent(monkeypatch, tmp_path, clock, "fork-refuse")
    proc = session_proc._PROCS.get(session_proc._map_key(world.agent))
    assert proc is not None
    # Stored parent becomes restricted while live proc and native handle exist.
    restricted = {"login_history_crossed": True, "session_id": proc.acp_session_id,
                  "acp_session_id": proc.acp_session_id, "cwd": str(world.work)}
    if proc.login_pin:
        restricted.update(proc.login_pin)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(restricted)
    oc._remove_accounts(world)
    spawns_before = world.spawns()
    world.write(
        {
            **cold._fake_config(session_id="acp-fork-child", reply="never", fork=True),
            "fork_session_id": "acp-fork-child",
        }
    )
    # Durable fork from live parent refuses before any ephemeral spawn/fork.
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.fork_session(
            parent_session_id="sess-cold",
            child_session_id="sess-child-row",
            persistence=world.agent.session_db,
        )
    assert world.spawns() == spawns_before
    assert gr._stored(world) == restricted
    assert world.agent.session_db.values.get(("sess-child-row", _BINDING_KEY)) is None

    # Review fork of the same restricted live parent also refuses before spawn/fork.
    review = Agent(
        session_id="sess-cold", platform="cli", model="gemini-4-neon",
        store=MemoryStore(),
    )
    review._persist_disabled = True
    review._session_db = None
    review.session_db = None
    review.persistence = None
    review.skip_background_review = True
    review._memory_write_origin = "background_review"
    review._memory_write_context = "background_review"
    review._turn_origin = "background_review"
    review._delegated_review_parent = world.agent
    review._delegated_review_tools = frozenset({"skill_view", "skills_list", "skill_manage", "memory"})
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.ensure(review, model="gemini-4-neon")
    assert world.spawns() == spawns_before
    assert gr._stored(world) == restricted


def test_genuine_legacy_unconfigured_and_restored_named_login_controls(
    monkeypatch, tmp_path: Path, clock: Any
) -> None:
    # Genuine never-switched unconfigured default still spawns and seeds history.
    world = gr.boot(monkeypatch, tmp_path, name="legacy-control",
                    session_id="sess-legacy", model="gemini-4-neon")
    oc._remove_accounts(world)
    world.write(cold._fake_config(session_id="acp-legacy", reply="legacy reply"))
    result = cold._run(world, world.agent, _HISTORY, "legacy allowed", [])
    assert result["completed"] is True
    assert world.spawns() == 1
    assert cold._gemini_dir(cold._argv(world)) is None
    assert "protected history user text" in cold._prompt_text(world.report())

    # Restricted named pin with accounts configured again cold-recovers on that named login without seeding.
    world2, dirs = gr._setup(monkeypatch, tmp_path, clock, name="restored-named", exhausted=set())
    binding = _restricted_pin(world2, dirs, native="acp-old")
    world2.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    world2.write(cold._fake_config(session_id="acp-restored", reply="restored reply"))
    notices: list[tuple[str, str]] = []
    result2 = cold._run(world2, world2.agent, _HISTORY, "restored named", notices)
    assert result2["completed"] is True
    assert world2.spawns() == 1
    assert cold._gemini_dir(cold._argv(world2)) == dirs["primary"]
    report = world2.report()
    assert "restored named" in cold._prompt_text(report)
    assert "protected history user text" not in cold._all_method_text(report)
    assert "protected history user text" not in cold._system_context_text(report)
    stored = gr._stored(world2)
    assert stored["login_id"] == "primary"
    assert stored["login_root_id"] == gr._root(dirs["primary"])
    assert stored["login_history_crossed"] is True
    assert "acp-old" not in json.dumps(stored)
