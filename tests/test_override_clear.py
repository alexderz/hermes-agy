"""R4 override-only binding clear/persistence isolation regression tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import session_proc
from fakes_proc import Agent, MemoryStore

import test_cold_login_isolation as cold
import test_grant_runtime as gr

_BINDING_KEY = "hermes_agy_acp"
_RESERVE_USER = "RESERVE_PRIVATE_USER_CANARY_8b"
_RESERVE_REPLY = "RESERVE_PRIVATE_REPLY_CANARY_9a"
_RESERVE_MARKERS = (_RESERVE_USER, _RESERVE_REPLY)
_OVERRIDE = {"login_id": "reserve", "source": "grant"}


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


def _remove_accounts(world: Any) -> None:
    (Path(world.profile_dir) / "config.yaml").write_text("{}", encoding="utf-8")


def _reserve_only_turn(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any, *, name: str
) -> tuple[Any, dict[str, str], dict[str, Any], list[dict[str, Any]]]:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name=name,
        exhausted={"primary", "backup"},
    )
    host_identity.set("sess-cold", project="proj-a")
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    world.write(cold._fake_config(session_id="acp-reserve-1", reply=_RESERVE_REPLY))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "reserve first", notices)
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    binding = gr._stored(world)
    assert binding.get("login_id") is None
    assert binding.get("login_root_id") is None
    assert binding["login_override"] == {
        "login_id": "reserve",
        "login_root_id": gr._root(dirs["reserve"]),
        "source": "grant",
    }
    assert binding.get("login_history_crossed") is not True
    history = first["messages"] + [{"role": "user", "content": _RESERVE_USER}]
    assert _RESERVE_REPLY in json.dumps(history)
    return world, dirs, first, history


def _spawn_argvs(world: Any) -> list[list[str]]:
    if not world.spawn_log.exists():
        return []
    return [
        list(json.loads(line)["argv"])
        for line in world.spawn_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stored_optional(world: Any, agent: Any) -> Any:
    return agent.session_db.values.get((agent.session_id, _BINDING_KEY))


@pytest.mark.parametrize("trigger", ["runtime-exit", "resume-fail", "binding-mismatch"])
def test_real_runtime_clear_paths_protect_reserve_only_history(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any, trigger: str
) -> None:
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name=f"clear-{trigger}"
    )
    if trigger == "runtime-exit":
        world.write(
            {
                **cold._fake_config(session_id="acp-reserve-1", reply="never"),
                "die_on": ["session/prompt"],
            }
        )
        second = cold._run(world, world.agent, history, "second fails", [])
    elif trigger == "resume-fail":
        session_proc.close_all()
        agent2 = Agent(
            session_id="sess-cold",
            platform="cli",
            model="gemini-4-neon",
            store=world.agent.session_db,
        )
        world.write(
            {
                **cold._fake_config(session_id="acp-reserve-2", reply="never"),
                "errors": {
                    "session/resume": {"code": -32601, "message": "missing"},
                    "session/load": {"code": -32601, "message": "missing"},
                },
                "die_on": ["session/prompt"],
            }
        )
        second = cold._run(world, agent2, history, "second fails", [])
        assert "session/resume" in cold._methods(world.report())
    else:
        binding = dict(gr._stored(world))
        binding["prompt_fingerprint"] = "mismatched-fingerprint"
        world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = binding
        world.write(
            {
                **cold._fake_config(session_id="acp-reserve-2", reply="never"),
                "die_on": ["session/prompt"],
            }
        )
        second = cold._run(world, world.agent, history, "second fails", [])
    assert second["completed"] is False

    binding_after = world.agent.session_db.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(binding_after, dict), binding_after
    assert binding_after["login_override"] == {
        "login_id": "reserve",
        "login_root_id": gr._root(dirs["reserve"]),
        "source": "grant",
    }
    assert binding_after["login_history_crossed"] is True
    assert "session_id" not in binding_after
    assert "acp-reserve-1" not in json.dumps(binding_after)

    # Cold restart with accounts config removed must not become legacy default.
    session_proc.close_all()
    _remove_accounts(world)
    spawns_before = world.spawns()
    agent3 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-default-never", reply="default"))
    third = cold._run(world, agent3, history, "current after clear", [])
    assert third["completed"] is False
    assert str(third.get("error", "")).startswith("login_unavailable:missing")
    assert world.spawns() == spawns_before
    after = world.agent.session_db.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(after, dict)
    assert after["login_override"]["login_id"] == "reserve"
    assert after["login_history_crossed"] is True
    for argv in _spawn_argvs(world):
        assert "--gemini-dir" in argv  # only the reserve child ever spawned


@pytest.mark.parametrize(
    ("kind", "expected_completed", "expected_error"),
    [
        ("valid", False, "login_unavailable:missing"),
        ("malformed", False, "login_unavailable:unknown"),
        ("null_no_pin", False, "login_unavailable:missing"),
    ],
)
def test_previous_format_row_on_disk_and_cold_restart(
    monkeypatch,
    tmp_path: Path,
    clock: Any,
    host_identity: Any,
    kind: str,
    expected_completed: bool,
    expected_error: str | None,
) -> None:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name=f"previous-{kind}",
        exhausted={"primary", "backup"},
    )
    if kind == "valid":
        override: Any = {
            "login_id": "reserve",
            "login_root_id": gr._root(dirs["reserve"]),
            "source": "grant",
        }
    elif kind == "malformed":
        override = {"login_id": "reserve"}
    else:
        override = None
    binding = {
        "login_override": override,
        "session_id": "acp-old-reserve",
        "cwd": str(world.work),
        "dirs_fingerprint": "dirs",
        "prompt_fingerprint": "prompt",
        "mcp_fingerprint": "mcp",
    }
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    history = [{"role": "user", "content": _RESERVE_USER}, {"role": "assistant", "content": _RESERVE_REPLY}]

    # Clear with accounts still configured, then cold restart with config removed.
    assert session_proc.clear_binding(world.agent) in (True, False)
    cleared = world.agent.session_db.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(cleared, dict)
    assert cleared["login_history_crossed"] is True
    assert "session_id" not in cleared
    if kind == "null_no_pin":
        assert "login_override" not in cleared
    else:
        assert cleared["login_override"] == override

    session_proc.close_all()
    _remove_accounts(world)
    spawns_before = world.spawns()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-default-1", reply="default reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, agent2, history, "previous row turn", notices)
    assert result["completed"] is expected_completed
    if expected_error is not None:
        assert str(result.get("error", "")).startswith(expected_error)
        assert world.spawns() == spawns_before
    else:
        report = world.report()
        assert cold._gemini_dir(cold._argv(world)) is None
        assert notices  # blocked history is surfaced, not silently seeded
        for marker in _RESERVE_MARKERS:
            assert marker not in cold._all_method_text(report)
        assert "previous row turn" in cold._prompt_text(report)


class _RejectMarkerStore(MemoryStore):
    def patch_model_config(self, session_id: str, patch: dict) -> None:
        for value in patch.values():
            if isinstance(value, dict) and value.get("login_history_crossed") is True:
                raise RuntimeError("marker write rejected")
        super().patch_model_config(session_id, patch)


class _DropMarkerStore(MemoryStore):
    def patch_model_config(self, session_id: str, patch: dict) -> None:
        cleaned: dict[str, Any] = {}
        for key, value in patch.items():
            if isinstance(value, dict) and "login_history_crossed" in value:
                copy = dict(value)
                copy.pop("login_history_crossed")
                cleaned[key] = copy
            else:
                cleaned[key] = value
        super().patch_model_config(session_id, cleaned)


class _DropOverrideStore(MemoryStore):
    def patch_model_config(self, session_id: str, patch: dict) -> None:
        cleaned: dict[str, Any] = {}
        for key, value in patch.items():
            if isinstance(value, dict) and "login_override" in value:
                copy = dict(value)
                copy.pop("login_override")
                cleaned[key] = copy
            else:
                cleaned[key] = value
        super().patch_model_config(session_id, cleaned)


@pytest.mark.parametrize(
    ("store_cls", "clean_expected"),
    [
        (_RejectMarkerStore, False),
        (_DropMarkerStore, False),
        (_DropOverrideStore, False),
    ],
)
def test_clear_failure_or_readback_keeps_no_clean_legacy(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any, store_cls: Any, clean_expected: bool
) -> None:
    world, dirs = gr._setup(
        monkeypatch,
        tmp_path,
        clock,
        name=f"store-{store_cls.__name__}",
        exhausted={"primary", "backup"},
    )
    store = store_cls()
    binding = {
        "login_override": {
            "login_id": "reserve",
            "login_root_id": gr._root(dirs["reserve"]),
            "source": "grant",
        },
        "session_id": "acp-old-reserve",
        "cwd": str(world.work),
    }
    store.values[("sess-cold", _BINDING_KEY)] = dict(binding)
    world.agent.session_db = store
    landed = session_proc.clear_binding(world.agent)
    assert landed is False
    remaining = store.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(remaining, dict)
    assert (
        remaining.get("login_history_crossed") is True
        or _OVERRIDE["login_id"] in json.dumps(remaining)
    )

    session_proc.close_all()
    _remove_accounts(world)
    history = [{"role": "user", "content": _RESERVE_USER}, {"role": "assistant", "content": _RESERVE_REPLY}]
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=store,
    )
    world.write(cold._fake_config(session_id="acp-default-2", reply="default reply"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, agent2, history, "after failed clear", notices)
    if clean_expected:
        # Dropped override left only the restriction marker: default cold is safe.
        assert result["completed"] is True
        assert notices
        report = world.report()
        for marker in _RESERVE_MARKERS:
            assert marker not in cold._all_method_text(report)
        assert cold._gemini_dir(cold._argv(world)) is None
    else:
        assert result["completed"] is False
        assert str(result.get("error", "")).startswith("login_unavailable:missing")


def test_assignment_restriction_failure_preserves_temporary_identity(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs = gr._setup(
        monkeypatch, tmp_path, clock, name="persist-fail", exhausted=set()
    )
    store = _RejectMarkerStore()
    store.values[("sess-cold", _BINDING_KEY)] = {
        "login_override": {
            "login_id": "reserve",
            "login_root_id": gr._root(dirs["reserve"]),
            "source": "grant",
        }
    }
    world.agent.session_db = store
    history = [{"role": "user", "content": _RESERVE_USER}, {"role": "assistant", "content": _RESERVE_REPLY}]
    world.write(cold._fake_config(session_id="acp-never", reply="never"))
    result = cold._run(world, world.agent, history, "transition fails", [])
    assert result["completed"] is False
    assert result["error"] == "login_boundary_unpersisted"
    remaining = store.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(remaining, dict), remaining
    assert remaining["login_override"]["login_id"] == "reserve"

    session_proc.close_all()
    _remove_accounts(world)
    spawns_before = world.spawns()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=store,
    )
    world.write(cold._fake_config(session_id="acp-default-never", reply="never"))
    second = cold._run(world, agent2, history, "after failure clear", [])
    assert second["completed"] is False
    assert str(second.get("error", "")).startswith("login_unavailable:missing")
    assert world.spawns() == spawns_before


def test_genuine_legacy_and_ordinary_continuity_controls(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    # Genuine legacy default: clean new session, clear drops legacy binding, and
    # same-account legacy history still seeds (not falsely restricted).
    world, dirs = gr._setup(monkeypatch, tmp_path, clock, name="legacy-control")
    _remove_accounts(world)
    world.write(cold._fake_config(session_id="acp-legacy-1", reply="legacy reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "fresh default", notices)
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) is None
    assert notices == []
    legacy_binding = gr._stored(world)
    assert legacy_binding.get("login_id") is None
    assert legacy_binding.get("login_override") is None
    assert legacy_binding.get("login_history_crossed") is not True
    assert session_proc.clear_binding(world.agent) is True
    assert world.agent.session_db.values.get(("sess-cold", _BINDING_KEY)) is None
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-legacy-2", reply="legacy reply 2"))
    notices2: list[tuple[str, str]] = []
    history = [
        {"role": "user", "content": _RESERVE_USER},
        {"role": "assistant", "content": _RESERVE_REPLY},
    ]
    second = cold._run(world, agent2, history, "legacy history", notices2)
    assert second["completed"] is True
    assert notices2 == []
    assert _RESERVE_USER in cold._prompt_text(world.report())

    # Ordinary configured primary: clear keeps pin, no added restriction, same
    # account history continues to seed.
    world2, dirs2 = gr._setup(monkeypatch, tmp_path, clock, name="ordinary-control")
    world2.write(cold._fake_config(session_id="acp-primary-1", reply="primary reply"))
    primary_notices: list[tuple[str, str]] = []
    first_primary = cold._run(world2, world2.agent, [], "primary first", primary_notices)
    assert first_primary["completed"] is True
    assert gr._stored(world2)["login_id"] == "primary"
    assert gr._stored(world2).get("login_history_crossed") is not True
    session_proc.close_all()
    assert session_proc.clear_binding(world2.agent) is True
    cleared = gr._stored(world2)
    assert cleared == {
        "login_id": "primary",
        "login_root_id": gr._root(dirs2["primary"]),
        "login_model": "gemini-4-neon",
    }
    agent3 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world2.agent.session_db,
    )
    world2.write(cold._fake_config(session_id="acp-primary-2", reply="primary reply 2"))
    third_notices: list[tuple[str, str]] = []
    third = cold._run(world2, agent3, history, "ordinary history", third_notices)
    assert third["completed"] is True
    assert cold._gemini_dir(cold._argv(world2)) == dirs2["primary"]
    assert _RESERVE_USER in cold._prompt_text(world2.report())


def test_cold_compact_on_temporary_binding_refuses_default_login(
    monkeypatch, tmp_path: Path, clock: Any, host_identity: Any
) -> None:
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="compact-override"
    )
    session_proc.close_all()
    _remove_accounts(world)
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-default-compact", reply="never"))
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    outcome = session_proc.compact_session(agent2)
    assert outcome.get("noop") is True
    assert outcome.get("compacted") is False
    assert outcome.get("aborted") is False
    assert not outcome.get("error")
    assert outcome.get("headline") == "Compaction did not run."
    assert world.spawns() == spawns_before
    binding = world.agent.session_db.values.get(("sess-cold", _BINDING_KEY))
    assert isinstance(binding, dict)
    assert binding["login_override"]["login_id"] == "reserve"
