"""Timed reservation runtime adapter: synthetic store -> decision -> fake CLI."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import reservation_store
import runtime
import session_proc
from fakes_proc import Agent, boot

import test_cold_login_isolation as cold

_BINDING_KEY = "hermes_agy_acp"
_MARKERS = cold._ALPHA_MARKERS
NOW = datetime.now(UTC).replace(microsecond=0)


def _set_resolver(resolver: Any) -> None:
    if hasattr(session_proc, "set_verified_host_identity_resolver"):
        session_proc.set_verified_host_identity_resolver(resolver)


def _root(path: str | Path) -> str:
    return hashlib.sha256(os.path.realpath(str(path)).encode("utf-8")).hexdigest()


class _Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class _Identity:
    def __init__(self) -> None:
        self.by_session: dict[str, dict[str, Any]] = {}

    def set(
        self,
        session_id: str,
        *,
        profile: str = "default",
        project: str | None = "proj-a",
    ) -> None:
        self.by_session[session_id] = {
            "profile_id": profile,
            "project_id": project,
            "session_id": session_id,
        }

    def __call__(self, agent: Any) -> Any:
        return self.by_session.get(str(getattr(agent, "session_id", "")))


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Any:
    clock = _Clock(NOW)
    monkeypatch.setattr(session_proc, "_utcnow", clock, raising=False)
    yield clock
    _set_resolver(None)
    session_proc.close_all()


@pytest.fixture
def identity() -> Any:
    ident = _Identity()
    _set_resolver(ident)
    yield ident
    _set_resolver(None)


def _write_config(world: Any, dirs: dict[str, str]) -> None:
    payload = {
        "plugins": {
            "entries": {
                "hermes-agy": {
                    "accounts": {
                        "primary": {
                            "label": "Primary",
                            "priority": 0,
                            "gemini_dir": dirs["primary"],
                        },
                        "reserve": {
                            "label": "Reserve",
                            "priority": 1,
                            "gemini_dir": dirs["reserve"],
                            "reserve": True,
                        },
                        "backup": {
                            "label": "Backup",
                            "priority": 2,
                            "gemini_dir": dirs["backup"],
                        },
                    }
                }
            }
        }
    }
    (Path(world.profile_dir) / "config.yaml").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _write_meter(
    world: Any,
    dirs: dict[str, str],
    clock: _Clock,
    *,
    exhausted: set[str] | None = None,
) -> None:
    exhausted = exhausted or set()
    observed = (clock.now - timedelta(seconds=30)).isoformat()
    future = (clock.now + timedelta(hours=5)).isoformat()

    def pool(bad: bool) -> dict[str, Any]:
        return {
            "health": "ok" if not bad else "hot",
            "eligible": True,
            "weekly_left": 0.0 if bad else 80.0,
            "short_left": 0.0 if bad else 70.0,
            "weekly_reset_at": future if bad else None,
            "short_reset_at": future if bad else None,
            "pace": 10.0,
        }

    def acct(name: str, priority: int, label: str, models: list[str]) -> dict[str, Any]:
        bad = name in exhausted
        return {
            "label": label,
            "priority": priority,
            "root_id": _root(dirs[name]),
            "status": "ok",
            "observed_at": observed,
            "models": list(models),
            "pools": {"agy-gemini": pool(bad), "agy-3p": pool(bad)},
        }

    state = {
        "agy_accounts": {
            "schema": 1,
            "stale_after_s": 7200,
            "accounts": {
                "primary": acct("primary", 0, "Primary", ["gemini-4-neon"]),
                "reserve": acct(
                    "reserve",
                    1,
                    "Reserve",
                    ["gemini-4-neon", "claude-opus-5-5"],
                ),
                "backup": acct("backup", 2, "Backup", ["claude-opus-5-5"]),
            },
        }
    }
    path = Path(world.profile_dir) / "plugin-data" / "model-routing" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    clock: _Clock,
    *,
    name: str,
    exhausted: set[str] | None = None,
    session_id: str = "sess-cold",
) -> tuple[Any, dict[str, str]]:
    world = boot(
        monkeypatch,
        tmp_path,
        name=name,
        session_id=session_id,
        model="gemini-4-neon",
    )
    dirs: dict[str, str] = {}
    for account in ("primary", "reserve", "backup"):
        directory = world.root / f"gemini-{account}"
        directory.mkdir(parents=True, exist_ok=True)
        dirs[account] = str(directory)
    _write_config(world, dirs)
    _write_meter(world, dirs, clock, exhausted=exhausted)
    return world, dirs


def _store_home(world: Any) -> Path:
    return Path(world.profile_dir)


def _apply(
    world: Any,
    dirs: dict[str, str],
    clock: _Clock,
    *,
    scope_kind: str = "project",
    scope_id: str = "proj-a",
    hours: float = 30.0,
    now: datetime | None = None,
) -> dict[str, Any]:
    return reservation_store.apply_grant(
        login_id="reserve",
        login_root_id=_root(dirs["reserve"]),
        profile_id="default",
        scope_kind=scope_kind,
        scope_id=scope_id,
        hours=hours,
        granted_by_actor="uid:1000",
        granted_by_session="sess-cold",
        now=now or clock.now,
        home=_store_home(world),
    )


def _release(
    world: Any,
    clock: _Clock,
    *,
    scope_kind: str = "project",
    scope_id: str = "proj-a",
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    return reservation_store.release_grants(
        profile_id="default",
        scope_kind=scope_kind,
        scope_id=scope_id,
        now=now or clock.now,
        home=_store_home(world),
    )


def _stored(world: Any, session_id: str | None = None) -> dict[str, Any]:
    sid = world.agent.session_id if session_id is None else session_id
    value = world.agent.session_db.values.get((sid, _BINDING_KEY))
    assert isinstance(value, dict), value
    return value


def _stored_optional(world: Any, agent: Any) -> Any:
    return agent.session_db.values.get((agent.session_id, _BINDING_KEY))


def _assert_cold_report(
    report: dict[str, Any], *, user: str, markers: tuple[str, ...] = _MARKERS
) -> None:
    text = cold._all_method_text(report)
    for marker in markers:
        assert marker not in text
    assert user in cold._prompt_text(report)
    assert len(cold._method_params(report, "session/prompt")) == 1


def test_existing_ordinary_grant_switch_cold_and_expiry_return(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="grant-switch")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary reply"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "hello primary", notices)
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    base_binding = _stored(world)
    assert base_binding["login_id"] == "primary"
    assert base_binding.get("login_override") is None
    assert notices == []

    grant = _apply(world, dirs, clock)
    assert grant["state"] == "active"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve reply"))
    notices.clear()
    messages = first["messages"] + cold._prior_messages()
    second = cold._run(world, world.agent, messages, "grant work", notices)
    report = world.report()
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "session/new" in cold._methods(report)
    assert "session/resume" not in cold._methods(report)
    _assert_cold_report(report, user="grant work")
    assert notices
    assert "Reserve" in " ".join(msg for _, msg in notices)
    binding = _stored(world)
    assert binding["login_id"] == "primary"
    assert binding["login_root_id"] == _root(dirs["primary"])
    assert binding["login_model"] == "gemini-4-neon"
    assert binding["login_override"] == {
        "login_id": "reserve",
        "login_root_id": _root(dirs["reserve"]),
        "source": "grant",
    }
    assert binding["login_history_crossed"] is True
    assert binding["session_id"] == "acp-reserve-1"
    assert "acp-primary-1" not in json.dumps(binding)

    clock.now = NOW + timedelta(hours=31)
    _write_meter(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-primary-2", reply="primary again"))
    notices.clear()
    third = cold._run(
        world,
        world.agent,
        second["messages"] + cold._prior_messages(),
        "back home",
        notices,
    )
    report3 = world.report()
    assert third["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    _assert_cold_report(report3, user="back home")
    assert notices
    assert "Primary" in " ".join(msg for _, msg in notices)
    final = _stored(world)
    assert final["login_id"] == "primary"
    assert "login_override" not in final
    assert final["login_history_crossed"] is True
    assert final["session_id"] == "acp-primary-2"
    assert "acp-reserve-1" not in json.dumps(final)


def test_same_session_after_restart_keeps_grant_and_expiry_returns(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="grant-restart")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "first", notices)
    assert first["completed"] is True
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices.clear()
    second = cold._run(world, world.agent, first["messages"], "on reserve", notices)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]

    session_proc.close_all()
    restarted = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="after restart"))
    notices2: list[tuple[str, str]] = []
    resumed = cold._run(world, restarted, second["messages"], "after restart", notices2)
    report2 = world.report()
    assert resumed["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "after restart" in cold._prompt_text(report2)
    assert notices2 == []
    binding2 = _stored(world)
    assert binding2["login_id"] == "primary"
    assert binding2["login_override"]["login_id"] == "reserve"

    clock.now = NOW + timedelta(hours=31)
    _write_meter(world, dirs, clock)
    session_proc.close_all()
    expired = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(
        {
            **cold._fake_config(session_id="acp-reserve-old", reply="expired"),
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    notices3: list[tuple[str, str]] = []
    returned = cold._run(
        world,
        expired,
        resumed["messages"] + cold._prior_messages(),
        "after expiry",
        notices3,
    )
    report3 = world.report()
    assert returned["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    _assert_cold_report(report3, user="after expiry")
    assert notices3
    assert "Reservation ended" in " ".join(msg for _, msg in notices3)
    binding3 = _stored(world)
    assert binding3["login_id"] == "primary"
    assert "login_override" not in binding3
    assert binding3["login_history_crossed"] is True


def test_membership_removal_before_resumed_and_warm_starts_and_positive_control(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="membership")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "first", notices)
    assert first["completed"] is True
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices.clear()
    second = cold._run(world, world.agent, first["messages"], "on grant", notices)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]

    # Membership removed before a resumed start: same prepared session, fresh identity.
    identity.set("sess-cold", project="proj-b")
    session_proc.close_all()
    resumed_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(
        {
            **cold._fake_config(session_id="acp-primary-2", reply="primary resumed"),
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    notices2: list[tuple[str, str]] = []
    resumed = cold._run(
        world,
        resumed_agent,
        second["messages"] + cold._prior_messages(),
        "membership removed",
        notices2,
    )
    report2 = world.report()
    assert resumed["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    _assert_cold_report(report2, user="membership removed")
    assert notices2
    assert "returned" in " ".join(msg for _, msg in notices2).lower()
    stored_after_resume = _stored(world, "sess-cold")
    assert stored_after_resume.get("login_override") is None

    # Positive control: membership restored while grant is still active.
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-reserve-2", reply="reserve again"))
    notices3: list[tuple[str, str]] = []
    again = cold._run(world, resumed_agent, resumed["messages"], "positive control", notices3)
    report3 = world.report()
    assert again["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "positive control" in cold._prompt_text(report3)
    assert notices3
    assert "Reserve" in " ".join(msg for _, msg in notices3)
    assert _stored(world)["login_override"]["login_id"] == "reserve"

    # Membership removed before a warm (live child) start.
    identity.set("sess-cold", project="proj-b")
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-primary-3", reply="primary warm"))
    notices4: list[tuple[str, str]] = []
    warm = cold._run(
        world,
        resumed_agent,
        again["messages"] + cold._prior_messages(),
        "warm removed",
        notices4,
    )
    report4 = world.report()
    assert warm["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert world.spawns() > spawns_before
    _assert_cold_report(report4, user="warm removed")
    assert notices4
    final = _stored(world)
    assert final["login_id"] == "primary"
    assert "login_override" not in final


def test_foreign_project_and_session_grants_never_grant(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="foreign-scope")
    identity.set("sess-cold", project="proj-b")
    _apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    result = cold._run(world, world.agent, [], "foreign project", notices)
    assert result["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert "login_override" not in _stored(world)
    assert notices == []

    world2, dirs2 = _setup(monkeypatch, tmp_path, clock, name="foreign-session")
    identity.set("sess-cold", project=None)
    _apply(
        world2,
        dirs2,
        clock,
        scope_kind="session",
        scope_id="sess-other",
        now=clock.now,
    )
    world2.write(cold._fake_config(session_id="acp-primary-2", reply="primary2"))
    notices2: list[tuple[str, str]] = []
    second = cold._run(world2, world2.agent, [], "foreign session", notices2)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world2)) == dirs2["primary"]
    assert "login_override" not in _stored(world2)
    assert notices2 == []

    world3, dirs3 = _setup(monkeypatch, tmp_path, clock, name="matching-session")
    identity.set("sess-cold", project=None)
    _apply(
        world3,
        dirs3,
        clock,
        scope_kind="session",
        scope_id="sess-cold",
        now=clock.now,
    )
    world3.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices3: list[tuple[str, str]] = []
    third = cold._run(world3, world3.agent, [], "matching session", notices3)
    assert third["completed"] is True
    assert cold._gemini_dir(cold._argv(world3)) == dirs3["reserve"]
    assert notices3
    assert _stored(world3)["login_override"]["login_id"] == "reserve"


def test_host_identity_absence_or_malformed_never_grants(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="no-identity")
    _apply(world, dirs, clock)
    _set_resolver(None)
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "no resolver", notices)
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert "login_override" not in _stored(world)
    assert notices == []

    _set_resolver(
        lambda agent: {"profile_id": "default", "session_id": agent.session_id}
    )
    world.write(cold._fake_config(session_id="acp-primary-2", reply="primary2"))
    notices2: list[tuple[str, str]] = []
    second = cold._run(world, world.agent, first["messages"], "missing project", notices2)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert "login_override" not in _stored(world)
    assert notices2 == []

    _set_resolver(
        lambda agent: {
            "profile_id": "default",
            "project_id": "proj-a",
            "session_id": "sess-different",
        }
    )
    world.write(cold._fake_config(session_id="acp-primary-3", reply="primary3"))
    notices3: list[tuple[str, str]] = []
    third = cold._run(world, world.agent, second["messages"], "wrong session", notices3)
    assert third["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert "login_override" not in _stored(world)
    assert notices3 == []


def test_release_before_warm_and_resumed_starts_returns_ordinary(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="release-warm")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "first", notices)
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices.clear()
    second = cold._run(world, world.agent, first["messages"], "on reserve", notices)
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    released = _release(world, clock)
    assert len(released) == 1
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-primary-2", reply="primary released"))
    notices2: list[tuple[str, str]] = []
    warm = cold._run(
        world,
        world.agent,
        second["messages"] + cold._prior_messages(),
        "released warm",
        notices2,
    )
    report = world.report()
    assert warm["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    assert world.spawns() > spawns_before
    _assert_cold_report(report, user="released warm")
    assert notices2
    assert "Reservation ended" in " ".join(msg for _, msg in notices2)
    binding = _stored(world)
    assert binding["login_id"] == "primary"
    assert "login_override" not in binding

    session_proc.close_all()
    resumed_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-primary-3", reply="primary resumed"))
    notices3: list[tuple[str, str]] = []
    resumed = cold._run(
        world, resumed_agent, warm["messages"], "resumed after release", notices3
    )
    report3 = world.report()
    assert resumed["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["primary"]
    _assert_cold_report(report3, user="resumed after release")
    assert notices3 == []


def test_unavailable_return_refuses_instead_of_picking_another(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="unavailable-return")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "first", notices)
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices.clear()
    second = cold._run(world, world.agent, first["messages"], "on reserve", notices)
    assert second["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]

    _release(world, clock)
    _write_meter(world, dirs, clock, exhausted={"primary"})
    spawns_before = world.spawns()
    world.write(cold._fake_config(session_id="acp-never", reply="never"))
    notices2: list[tuple[str, str]] = []
    refused = cold._run(
        world, world.agent, second["messages"] + cold._prior_messages(), "after return", notices2
    )
    assert refused["completed"] is False
    assert str(refused.get("error", "")).startswith("login_unavailable:weekly")
    assert refused["api_calls"] == 0
    assert world.spawns() == spawns_before
    assert runtime.activate_fallback(world.agent, refused) is False
    binding = _stored(world)
    assert binding["login_id"] == "primary"
    assert binding["login_override"]["login_id"] == "reserve"
    assert notices2 == []


def test_later_explicit_pin_is_preserved_across_grant_and_return(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(monkeypatch, tmp_path, clock, name="later-pin")
    identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-1", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "first", notices)
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="reserve"))
    notices.clear()
    second = cold._run(world, world.agent, first["messages"], "on reserve", notices)
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    existing = dict(_stored(world))
    patch = session_proc.route_assignment(
        event="model_changed",
        active=True,
        session_id="sess-cold",
        model="claude-opus-5-5",
        previous_model="gemini-4-neon",
        previous_provider="hermes-agy",
        previous_api_mode="agy_acp_delegated",
        existing_model_config={_BINDING_KEY: existing},
    )
    assert patch is not None
    updated = patch[_BINDING_KEY]
    assert updated["login_id"] == "backup"
    assert updated["login_root_id"] == _root(dirs["backup"])
    assert updated["login_model"] == "claude-opus-5-5"
    assert updated["login_override"]["login_id"] == "reserve"
    assert "acp-reserve-1" not in json.dumps(updated)
    world.agent.session_db.values[("sess-cold", _BINDING_KEY)] = dict(updated)
    world.agent.model = "claude-opus-5-5"
    world.write(cold._fake_config(session_id="acp-reserve-claude", reply="reserve claude"))
    notices2: list[tuple[str, str]] = []
    third = cold._run(world, world.agent, second["messages"], "reserve claude", notices2)
    report3 = world.report()
    assert third["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "reserve claude" in cold._prompt_text(report3)
    binding3 = _stored(world)
    assert binding3["login_id"] == "backup"
    assert binding3["login_override"]["login_id"] == "reserve"

    clock.now = NOW + timedelta(hours=31)
    _write_meter(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-backup-1", reply="backup reply"))
    notices3: list[tuple[str, str]] = []
    fourth = cold._run(
        world,
        world.agent,
        third["messages"] + cold._prior_messages(),
        "back to backup",
        notices3,
    )
    report4 = world.report()
    assert fourth["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["backup"]
    _assert_cold_report(report4, user="back to backup")
    assert notices3
    assert "Backup" in " ".join(msg for _, msg in notices3)
    final = _stored(world)
    assert final["login_id"] == "backup"
    assert "login_override" not in final
    assert final["login_history_crossed"] is True


def test_fresh_creation_while_primary_unavailable_does_not_pin_reserve(
    monkeypatch, tmp_path: Path, clock: _Clock, identity: _Identity
) -> None:
    world, dirs = _setup(
        monkeypatch,
        tmp_path,
        clock,
        name="fresh-grant",
        exhausted={"primary", "backup"},
    )
    identity.set("sess-cold", project="proj-a")
    _apply(world, dirs, clock)
    world.write(cold._fake_config(session_id="acp-reserve-fresh", reply="reserve fresh"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "fresh grant", notices)
    report = world.report()
    assert first["completed"] is True
    assert cold._gemini_dir(cold._argv(world)) == dirs["reserve"]
    assert "fresh grant" in cold._prompt_text(report)
    binding = _stored(world)
    assert binding.get("login_id") is None
    assert binding.get("login_root_id") is None
    assert binding["login_override"] == {
        "login_id": "reserve",
        "login_root_id": _root(dirs["reserve"]),
        "source": "grant",
    }
    assert binding["session_id"] == "acp-reserve-fresh"
    assert notices

    clock.now = NOW + timedelta(hours=31)
    _write_meter(world, dirs, clock, exhausted={"primary", "backup"})
    session_proc.close_all()
    agent2 = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(cold._fake_config(session_id="acp-never", reply="never"))
    spawns_before = world.spawns()
    notices2: list[tuple[str, str]] = []
    expired = cold._run(
        world,
        agent2,
        first["messages"] + cold._prior_messages(),
        "after expiry",
        notices2,
    )
    assert expired["completed"] is False
    assert str(expired.get("error", "")).startswith("login_unavailable:weekly")
    assert world.spawns() == spawns_before
    after = _stored_optional(world, agent2)
    assert isinstance(after, dict)
    assert after.get("login_id") is None
