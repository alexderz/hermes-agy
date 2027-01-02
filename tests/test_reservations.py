"""Explicit reservation store + read-only direct-operator command tests.

All data is synthetic (temporary homes, synthetic configs/meter/state);
fake time; no network, no agy process, no credentials or real HOME data.
External selector/core locations come from checked environment variables
(no manager or temp paths in this file).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import reservation_command as cmd
import reservation_store as store
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from gateway.config import Platform
from gateway.session import SessionSource
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.plugin_sdk.sessions import HostSessions
from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession, SessionLineageKind

import login_accounts

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _core_root() -> Path:
    raw = os.environ.get("GRANT_TEST_CORE_ROOT") or ""
    if raw:
        return Path(raw)
    import hermes_cli

    return Path(hermes_cli.__file__).resolve().parent.parent


def _selector_root() -> Path:
    raw = os.environ.get("GRANT_TEST_SELECTOR_ROOT") or ""
    if raw:
        root = Path(raw)
        expected = os.environ.get("GRANT_TEST_SELECTOR_SHA256") or ""
        if expected:
            actual = hashlib.sha256((root / "login_accounts.py").read_bytes()).hexdigest()
            assert actual == expected, "external selector origin hash mismatch"
        return root
    return Path(__file__).resolve().parents[1]


def _root(gemini_dir: Path) -> str:
    return hashlib.sha256(os.path.realpath(str(gemini_dir)).encode("utf-8")).hexdigest()


def _write_config(home: Path, *, reserve: bool | None = True, label: str = "Reserve",
                  with_reserve_two: bool = False) -> tuple[dict, Path, Path, Path | None]:
    reserve_dir = home / "gemini-reserve"
    primary_dir = home / "gemini-primary"
    reserve_dir.mkdir(parents=True, exist_ok=True)
    primary_dir.mkdir(parents=True, exist_ok=True)
    accounts = {
        "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(primary_dir)},
        "reserve": {"label": label, "priority": 1, "gemini_dir": str(reserve_dir)},
    }
    if reserve is not None:
        accounts["reserve"]["reserve"] = reserve
    other_dir = None
    if with_reserve_two:
        other_dir = home / "gemini-reserve-2"
        other_dir.mkdir(parents=True, exist_ok=True)
        accounts["reserve-2"] = {
            "label": "Reserve 2", "priority": 1, "gemini_dir": str(other_dir), "reserve": True,
        }
    cfg = {"plugins": {"entries": {"hermes-agy": {"config": {"accounts": accounts}}}}}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg, reserve_dir, primary_dir, other_dir


def _state(primary_dir: Path, reserve_dir: Path, *, primary_exhausted: bool = True,
           at: datetime = NOW, other_dir: Path | None = None) -> dict:
    observed = (at - timedelta(seconds=30)).isoformat()
    future = (at + timedelta(hours=5)).isoformat()

    def acct(d: Path, priority: int, exhausted: bool) -> dict:
        pool = {
            "health": "ok", "eligible": True,
            "weekly_left": 0.0 if exhausted else 80.0,
            "short_left": 0.0 if exhausted else 70.0,
            "weekly_reset_at": future if exhausted else None,
            "short_reset_at": future if exhausted else None,
            "pace": 10.0,
        }
        return {
            "label": "x", "priority": priority, "root_id": _root(d),
            "status": "ok", "observed_at": observed,
            "models": ["gemini-4-neon"], "pools": {"agy-gemini": pool, "agy-3p": pool},
        }

    accounts = {
        "primary": acct(primary_dir, 0, primary_exhausted),
        "reserve": acct(reserve_dir, 1, False),
    }
    if other_dir is not None:
        accounts["reserve-2"] = acct(other_dir, 1, False)
    return {"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": accounts}}


def _seed_sessions(home: Path) -> None:
    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        def mk(sid: str, **kw):
            db.sessions.create(NewSession(session_id=sid, **kw))

        base = {"source": "local", "chat_type": "dm", "user_id": "uid:1000", "cwd": str(home)}
        mk("s-op", **base)
        mk("s-projectless", **base)  # project_id stays NULL (verified absent)
        mk("s-other", **base)
        mk("s-branch", parent_session_id="s-op", lineage_kind=SessionLineageKind.BRANCH, **base)
        mk("s-cron", source="cron", chat_type="dm", user_id="uid:1000")
        mk("s-sub", source="subagent", chat_type="dm", user_id="uid:1000")
        mk("s-ended", **base)
        db.sessions.end("s-ended", "closed")
    finally:
        db.close()


def _read_row(home: Path, session_id: str):
    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        return db.sessions.get(session_id)
    finally:
        db.close()


class MiniCtx:
    """Read-only profile/session facade used by the command; never proof of owner origin."""

    def __init__(self, home: Path, profile: str = "default") -> None:
        self.plugin_id = "hermes-agy"
        self.profile_name = profile
        self._home = home
        self.commands: dict[str, object] = {}
        self.sessions = HostSessions(self, lambda: home)

    def register_command(self, name, handler, **kwargs):
        self.commands[name] = (handler, kwargs)
        return {"name": name}


@pytest.fixture
def env_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    (tmp_path / "user").mkdir()
    token = set_hermes_home_override(home)
    try:
        yield home
    finally:
        reset_hermes_home_override(token)
        cmd.uninstall()


def _source(**kw) -> SessionSource:
    base = dict(platform=Platform.LOCAL, chat_id="s-op", user_id="uid:1000", chat_type="dm")
    base.update(kw)
    return SessionSource(**base)


def _invoke(ctx: MiniCtx, args: str, *, source, session_id="s-op", platform="local") -> str:
    handler, _ = ctx.commands["agy-reserve"]
    return invoke_plugin_command(
        handler, args, source=source, session_id=session_id,
        session_key=f"local:{session_id}", platform=platform,
    )


# ---------------------------------------------------------------------------
# Store (independently testable)
# ---------------------------------------------------------------------------

def test_store_grant_status_expiry_release_and_reopen(tmp_path):
    home = tmp_path / "h"
    reserve_dir = home / "gemini-reserve"
    reserve_dir.mkdir(parents=True)
    root = _root(reserve_dir)
    p = tmp_path / "res.sqlite3"
    g = store.apply_grant(
        login_id="reserve", login_root_id=root, profile_id="default",
        scope_kind="project", scope_id="proj-a", hours=30,
        granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p,
    )
    assert g["state"] == "active"
    assert g["expires_at"] == (NOW + timedelta(hours=30)).isoformat()
    status = store.status(now=NOW, path=p)
    assert status["now"] == NOW.isoformat()
    assert [x["id"] for x in status["active"]] == [g["id"]]
    scope = store.authority_scope(profile_id="default", project_id="proj-a", session_id="s-op", now=NOW, path=p)
    assert scope["profile_id"] == "default" and scope["project_id"] == "proj-a"
    assert scope["valid_until"] == (NOW + timedelta(seconds=60)).isoformat()
    assert scope["grants"] == [{
        "login_id": "reserve", "login_root_id": root, "profile_id": "default",
        "scope_kind": "project", "scope_id": "proj-a", "granted_at": NOW.isoformat(),
        "expires_at": (NOW + timedelta(hours=30)).isoformat(), "revoked_at": None,
    }]
    reopened = store.status(now=NOW + timedelta(hours=29), path=p)
    assert reopened["active"][0]["id"] == g["id"]
    at_expiry = store.status(now=NOW + timedelta(hours=30), path=p)
    assert at_expiry["active"] == [] and at_expiry["grants"][0]["state"] == "expired"
    assert store.authority_scope(profile_id="default", project_id="proj-a", session_id="s-op",
                                 now=NOW + timedelta(hours=30), path=p)["grants"] == []
    g2 = store.apply_grant(
        login_id="reserve", login_root_id=root, profile_id="default",
        scope_kind="session", scope_id="s-other", hours=2,
        granted_by_actor="uid:1000", granted_by_session="s-other",
        now=NOW + timedelta(hours=31), path=p,
    )
    released = store.release_grants(profile_id="default", scope_kind="session", scope_id="s-other",
                                    now=NOW + timedelta(hours=31, minutes=5), path=p)
    assert [r["id"] for r in released] == [g2["id"]]
    after = store.status(now=NOW + timedelta(hours=31, minutes=6), path=p)
    assert after["active"] == []
    assert after["grants"][0]["state"] == "revoked"
    g3 = store.apply_grant(
        login_id="reserve", login_root_id=root, profile_id="default",
        scope_kind="session", scope_id="s-op", hours=1,
        granted_by_actor="uid:1000", granted_by_session="s-op",
        now=NOW + timedelta(hours=32), path=p,
    )
    assert g3["state"] == "active"


def test_store_conflict_and_concurrent_grants(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    root = _root(home)
    p = tmp_path / "res.sqlite3"
    common = dict(login_id="reserve", login_root_id=root, profile_id="default",
                  scope_kind="session", granted_by_actor="uid:1000", granted_by_session="s-op",
                  now=NOW, path=p)
    first = store.apply_grant(scope_id="s-op", hours=30, **common)
    with pytest.raises(store.ReservationConflict):
        store.apply_grant(scope_id="s-other", hours=5, **common)
    result_path = tmp_path / "race.json"
    race_path = tmp_path / "race.sqlite3"
    procs = []
    for i in range(2):
        procs.append(multiprocessing.Process(
            target=_race_grant,
            args=(race_path, root, "s-race-" + str(i), NOW.timestamp(), result_path.with_name(f"race{i}.json")),
        ))
        procs[-1].start()
    for proc in procs:
        proc.join(20)
    outcomes = [json.loads(result_path.with_name(f"race{i}.json").read_text()) for i in range(2)]
    assert sorted(o["outcome"] for o in outcomes) == ["conflict", "ok"]
    status = store.status(now=NOW, path=p)
    assert len(status["active"]) == 1 and status["active"][0]["id"] == first["id"]


def _race_grant(p: str, root: str, scope_id: str, now_epoch: float, out: Path) -> None:
    try:
        store.apply_grant(
            login_id="reserve", login_root_id=root, profile_id="default",
            scope_kind="session", scope_id=scope_id, hours=5,
            granted_by_actor="uid:1000", granted_by_session=scope_id,
            now=datetime.fromtimestamp(now_epoch, UTC), path=p,
        )
        out.write_text(json.dumps({"outcome": "ok"}))
    except store.ReservationConflict:
        out.write_text(json.dumps({"outcome": "conflict"}))
    except Exception as exc:  # pragma: no cover - diagnostic
        out.write_text(json.dumps({"outcome": "error", "error": type(exc).__name__}))


def test_store_release_only_matching_profile_and_scope(tmp_path):
    root = _root(tmp_path)
    p = tmp_path / "res.sqlite3"
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=3,
                      granted_by_actor="uid:1", granted_by_session="s-op", now=NOW, path=p)
    assert store.release_grants(profile_id="other", scope_kind="project", scope_id="proj-a",
                                now=NOW, path=p) == []
    assert store.release_grants(profile_id="default", scope_kind="session", scope_id="s-op",
                                now=NOW, path=p) == []
    assert len(store.active_grants(now=NOW, path=p)) == 1


def test_store_project_identity_explicit_none_vs_missing_or_malformed(tmp_path):
    p = tmp_path / "res.sqlite3"
    with pytest.raises(TypeError):
        store.authority_scope(profile_id="default", session_id="s-op", now=NOW, path=p)  # type: ignore[call-arg]
    scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                  now=NOW, path=p)
    assert "project_id" in scope and scope["project_id"] is None
    assert scope["grants"] == [] and "cross_account_permission" not in scope
    with pytest.raises(store.ReservationInvalid):
        store.authority_scope(profile_id="default", project_id="", session_id="s-projectless", now=NOW, path=p)
    with pytest.raises(store.ReservationInvalid):
        store.authority_scope(profile_id="default", project_id="   ", session_id="s-projectless", now=NOW, path=p)
    with pytest.raises(store.ReservationInvalid):
        store.authority_scope(profile_id="default", project_id=123, session_id="s-projectless", now=NOW, path=p)  # type: ignore[arg-type]
    with pytest.raises(store.ReservationInvalid):
        store.authority_scope(profile_id="default", project_id=None, session_id="", now=NOW, path=p)


# ---------------------------------------------------------------------------
# External hardened selector (paired disposable copy, checked origin)
# ---------------------------------------------------------------------------

def _consumer(cfg: dict, state: dict, *, scope, session_id: str, now: datetime,
              binding=None, gateway=None, current_override=None,
              profile_id: str = "default", project_id=None,
              tmp_path=BaseException) -> dict:
    selector = _selector_root()
    core = _core_root()
    payload = {
        "cfg": cfg, "state": state, "scope": scope, "session_id": session_id,
        "profile_id": profile_id, "project_id": project_id,
        "now": now.isoformat(), "binding": binding, "gateway": gateway,
        "current_override": current_override,
    }
    in_path = Path(tmp_path) / f"consumer-{uuid.uuid4().hex}.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    script = (
        "import json,sys\n"
        "from datetime import datetime\n"
        "from login_accounts import select_login, decide_turn_login, LoginUnavailable\n"
        "p=json.load(open(sys.argv[1]))\n"
        "now=datetime.fromisoformat(p['now'])\n"
        "out={}\n"
        "def kind(login): return {'id':login.id,'reserve':bool(getattr(login,'reserve',False))}\n"
        "try:\n"
        "  out['select']=kind(select_login('gemini-4-neon', config=p['cfg'], state_path=sys.argv[2], "
        "session_id=p['session_id'], profile_id=p['profile_id'], project_id=p['project_id'], "
        "now=now, authority_scope=p['scope']))\n"
        "except LoginUnavailable as e:\n"
        "  out['select']={'error':'LoginUnavailable','reason':e.reason,'login_id':getattr(e,'login_id',''),'message':getattr(e,'message','')}\n"
        "except TypeError as e:\n"
        "  out['select']={'error':'TypeError','message':str(e)}\n"
        "try:\n"
        "  d=decide_turn_login('gemini-4-neon', config=p['cfg'], state_path=sys.argv[2], "
        "session_id=p['session_id'], profile_id=p['profile_id'], project_id=p['project_id'], "
        "now=now, authority_scope=p['scope'], "
        "binding=p.get('binding'), gateway_eligibility=p.get('gateway'), "
        "current_override=p.get('current_override'))\n"
        "  out['decide']={'id':d.login.id,'source':d.source,'override':d.override,'notice':d.notice}\n"
        "except LoginUnavailable as e:\n"
        "  out['decide']={'error':'LoginUnavailable','reason':e.reason,'login_id':getattr(e,'login_id',''),'message':getattr(e,'message','')}\n"
        "except TypeError as e:\n"
        "  out['decide']={'error':'TypeError','message':str(e)}\n"
        "print(json.dumps(out))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{core}:{selector}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    state_path = Path(tmp_path) / f"state-{uuid.uuid4().hex}.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(in_path), str(state_path)],
        capture_output=True, text=True, env=env, timeout=60, cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _fresh_scope(p: Path, *, profile="default", project="proj-a", session="s-op",
                 at: datetime = NOW) -> dict:
    return store.authority_scope(
        profile_id=profile, project_id=project, session_id=session,
        now=at, lease_seconds=60, path=p,
    )


def test_projectless_round_trip_real_row_and_selector(tmp_path):
    home = tmp_path / "h"
    cfg, reserve_dir, primary_dir, _ = _write_config(home)
    root = _root(reserve_dir)
    _seed_sessions(home)
    row = _read_row(home, "s-projectless")
    assert row is not None and row.project_id is None
    exhausted = _state(primary_dir, reserve_dir, primary_exhausted=True)
    healthy = _state(primary_dir, reserve_dir, primary_exhausted=False)
    p = tmp_path / "res.sqlite3"

    no_grant = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                     now=NOW, path=p)
    assert no_grant["project_id"] is None and no_grant["grants"] == []
    assert "cross_account_permission" not in no_grant
    healthy_sel = _consumer(cfg, healthy, scope=no_grant, session_id="s-projectless", now=NOW,
                            project_id=None, tmp_path=tmp_path)
    assert healthy_sel["select"] == {"id": "primary", "reserve": False}
    assert healthy_sel["decide"]["source"] == "ordinary"
    exhausted_sel = _consumer(cfg, exhausted, scope=no_grant, session_id="s-projectless", now=NOW,
                              project_id=None, gateway={"role": "owner", "verified": True},
                              tmp_path=tmp_path)
    assert exhausted_sel["select"].get("error") == "LoginUnavailable"
    assert exhausted_sel["decide"].get("error") == "LoginUnavailable"

    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="session", scope_id="s-projectless", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-projectless",
                      now=NOW, path=p)
    granted = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                    now=NOW, path=p)
    assert granted["project_id"] is None
    assert [g["scope_kind"] for g in granted["grants"]] == ["session"]
    assert "cross_account_permission" not in granted
    chosen = _consumer(cfg, exhausted, scope=granted, session_id="s-projectless", now=NOW,
                       project_id=None, gateway={"role": "owner", "verified": True},
                       tmp_path=tmp_path)
    assert chosen["select"] == {"id": "reserve", "reserve": True}
    assert chosen["decide"]["id"] == "reserve" and chosen["decide"]["source"] == "grant"

    wrong_session = store.authority_scope(profile_id="default", project_id=None, session_id="s-other",
                                          now=NOW, path=p)
    ws = _consumer(cfg, exhausted, scope=wrong_session, session_id="s-projectless", now=NOW,
                   project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert ws["select"].get("error") == "LoginUnavailable"
    assert ws["decide"].get("error") == "LoginUnavailable"

    wrong_profile = store.authority_scope(profile_id="other", project_id=None, session_id="s-projectless",
                                          now=NOW, path=p)
    wp = _consumer(cfg, exhausted, scope=wrong_profile, session_id="s-projectless", now=NOW,
                   profile_id="default", project_id=None, gateway={"role": "owner", "verified": True},
                   tmp_path=tmp_path)
    assert wp["select"].get("error") == "LoginUnavailable"

    for bad_project in ("", "   ", 123, []):
        bad = dict(granted)
        bad["project_id"] = bad_project
        res = _consumer(cfg, exhausted, scope=bad, session_id="s-projectless", now=NOW,
                        project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
        assert res["select"].get("error") == "LoginUnavailable", bad_project
        assert res["decide"].get("error") == "LoginUnavailable", bad_project
    foreign_snap = dict(granted)
    foreign_snap["project_id"] = "proj-foreign"
    foreign_mismatch = _consumer(cfg, exhausted, scope=foreign_snap, session_id="s-projectless",
                                 now=NOW, project_id="proj-a", gateway={"role": "owner", "verified": True},
                                 tmp_path=tmp_path)
    assert foreign_mismatch["select"].get("error") == "LoginUnavailable"
    missing_key = {k: v for k, v in granted.items() if k != "project_id"}
    miss = _consumer(cfg, exhausted, scope=missing_key, session_id="s-projectless", now=NOW,
                     project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert miss["select"].get("error") == "LoginUnavailable"
    assert miss["decide"].get("error") == "LoginUnavailable"
    req_foreign = _consumer(cfg, exhausted, scope=no_grant, session_id="s-projectless", now=NOW,
                            project_id="proj-foreign", gateway={"role": "owner", "verified": True},
                            tmp_path=tmp_path)
    assert req_foreign["select"].get("error") == "LoginUnavailable"

    assert "cross_account_permission" not in granted
    for perm_project in (None, "proj-a"):
        injected = dict(no_grant)
        injected["cross_account_permission"] = {
            "permitted": True, "profile_id": "default", "project_id": perm_project,
            "session_id": "s-projectless",
        }
        denied = _consumer(cfg, exhausted, scope=injected, session_id="s-projectless", now=NOW,
                           project_id=None, gateway={"role": "owner", "verified": True},
                           tmp_path=tmp_path)
        assert denied["select"].get("error") == "LoginUnavailable", perm_project
        assert denied["decide"].get("error") == "LoginUnavailable", perm_project

    store.release_grants(profile_id="default", scope_kind="session", scope_id="s-projectless",
                         now=NOW + timedelta(hours=1), path=p)
    after = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                  now=NOW + timedelta(hours=2), path=p)
    assert after["project_id"] is None and after["grants"] == []
    after_state = _state(primary_dir, reserve_dir, primary_exhausted=False, at=NOW + timedelta(hours=2))
    rel = _consumer(cfg, after_state, scope=after, session_id="s-projectless", now=NOW + timedelta(hours=2),
                    project_id=None, tmp_path=tmp_path)
    assert rel["select"] == {"id": "primary", "reserve": False}
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="session", scope_id="s-projectless", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-projectless",
                      now=NOW + timedelta(hours=2), path=p)
    exp_at = NOW + timedelta(hours=32, seconds=1)
    expired = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                    now=exp_at, path=p)
    assert expired["project_id"] is None and expired["grants"] == []
    exp_state = _state(primary_dir, reserve_dir, primary_exhausted=False, at=exp_at)
    exp = _consumer(cfg, exp_state, scope=expired, session_id="s-projectless", now=exp_at,
                    project_id=None, tmp_path=tmp_path)
    assert exp["select"] == {"id": "primary", "reserve": False}
    late = NOW + timedelta(seconds=61)
    late_state = _state(primary_dir, reserve_dir, primary_exhausted=True, at=late)
    store.release_grants(profile_id="default", scope_kind="session", scope_id="s-projectless",
                         now=late, path=p)
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="session", scope_id="s-projectless", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-projectless",
                      now=late, path=p)
    stale_scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                        now=late, path=p)
    stale_sel = _consumer(cfg, late_state, scope=stale_scope, session_id="s-projectless",
                          now=late + timedelta(seconds=61), project_id=None,
                          gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert stale_sel["select"].get("error") == "LoginUnavailable"
    assert stale_sel["decide"].get("error") == "LoginUnavailable"


def test_project_scope_not_granted_to_unassigned_and_unrelated_ordinary(tmp_path):
    home = tmp_path / "h"
    cfg, reserve_dir, primary_dir, _ = _write_config(home)
    root = _root(reserve_dir)
    exhausted = _state(primary_dir, reserve_dir, primary_exhausted=True)
    healthy = _state(primary_dir, reserve_dir, primary_exhausted=False)
    p = tmp_path / "res.sqlite3"
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p)
    projectless = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                        now=NOW, path=p)
    assert projectless["project_id"] is None and len(projectless["grants"]) == 1
    res = _consumer(cfg, exhausted, scope=projectless, session_id="s-projectless", now=NOW,
                    project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert res["select"].get("error") == "LoginUnavailable"
    assert res["decide"].get("error") == "LoginUnavailable"
    scope_a = store.authority_scope(profile_id="default", project_id="proj-a", session_id="s-op",
                                    now=NOW, path=p)
    assert _consumer(cfg, exhausted, scope=scope_a, session_id="s-op", now=NOW,
                     project_id="proj-a", tmp_path=tmp_path)["select"] == {"id": "reserve", "reserve": True}
    scope_b = store.authority_scope(profile_id="default", project_id="proj-b", session_id="s-other",
                                    now=NOW, path=p)
    b_healthy = _consumer(cfg, healthy, scope=scope_b, session_id="s-other", now=NOW,
                          project_id="proj-b", tmp_path=tmp_path)
    assert b_healthy["select"] == {"id": "primary", "reserve": False}
    assert b_healthy["decide"]["source"] == "ordinary"


def test_owner_boundary_matrix_and_rename_barrier(tmp_path):
    home = tmp_path / "h"
    cfg, reserve_dir, primary_dir, other_dir = _write_config(home, with_reserve_two=True)
    root = _root(reserve_dir)
    other_root = _root(other_dir)
    exhausted = _state(primary_dir, reserve_dir, primary_exhausted=True, other_dir=other_dir)
    healthy = _state(primary_dir, reserve_dir, primary_exhausted=False, other_dir=other_dir)
    owner_gateway = {"role": "owner", "verified": True}
    p = tmp_path / "res.sqlite3"
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p)
    scope_a = _fresh_scope(p)
    assert "cross_account_permission" not in scope_a
    valid = _consumer(cfg, exhausted, scope=scope_a, session_id="s-op", now=NOW,
                      project_id="proj-a", gateway=owner_gateway, tmp_path=tmp_path)
    assert valid["select"] == {"id": "reserve", "reserve": True}
    assert valid["decide"]["source"] == "grant"
    scope_b = _fresh_scope(p, project="proj-b", session="s-other")
    foreign = _consumer(cfg, exhausted, scope=scope_b, session_id="s-other", now=NOW,
                        project_id="proj-b", gateway=owner_gateway, tmp_path=tmp_path)
    assert foreign["select"].get("error") == "LoginUnavailable"
    assert foreign["decide"].get("error") == "LoginUnavailable"
    for bad in (None, {}, {"grants": None},
                {"profile_id": "default", "project_id": "proj-a", "session_id": "s-op"}):
        h = _consumer(cfg, healthy, scope=bad, session_id="s-op", now=NOW,
                      project_id="proj-a", tmp_path=tmp_path)
        assert h["select"] == {"id": "primary", "reserve": False}, bad
        e = _consumer(cfg, exhausted, scope=bad, session_id="s-op", now=NOW,
                      project_id="proj-a", gateway=owner_gateway, tmp_path=tmp_path)
        assert e["select"].get("error") == "LoginUnavailable", bad
    store.release_grants(profile_id="default", scope_kind="project", scope_id="proj-a",
                         now=NOW + timedelta(hours=1), path=p)
    after = _fresh_scope(p, at=NOW + timedelta(hours=2))
    assert after["grants"] == []
    h2 = _state(primary_dir, reserve_dir, primary_exhausted=False, at=NOW + timedelta(hours=2),
                other_dir=other_dir)
    back = _consumer(cfg, h2, scope=after, session_id="s-op", now=NOW + timedelta(hours=2),
                     project_id="proj-a", tmp_path=tmp_path)
    assert back["select"] == {"id": "primary", "reserve": False}

    p2 = tmp_path / "rename.sqlite3"
    store.apply_grant(login_id="old-reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p2)
    with pytest.raises(store.ReservationConflict):
        store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                          scope_kind="project", scope_id="proj-b", hours=5,
                          granted_by_actor="uid:1000", granted_by_session="s-other", now=NOW, path=p2)
    stale_scope = _fresh_scope(p2, project="proj-a", session="s-op")
    assert [g["login_id"] for g in stale_scope["grants"]] == ["old-reserve"]
    stale_in = _consumer(cfg, exhausted, scope=stale_scope, session_id="s-op", now=NOW,
                         project_id="proj-a", gateway=owner_gateway, tmp_path=tmp_path)
    assert stale_in["select"].get("error") == "LoginUnavailable"
    assert stale_in["decide"].get("error") == "LoginUnavailable"
    stale_b = _fresh_scope(p2, project="proj-b", session="s-other")
    permitted_b = dict(stale_b)
    permitted_b["cross_account_permission"] = {
        "permitted": True, "profile_id": "default", "project_id": "proj-b", "session_id": "s-b",
    }
    # Without the second reserve configured, the stale barrier denies foreign owner fallback too.
    cfg_no2 = json.loads(json.dumps(cfg))
    del cfg_no2["plugins"]["entries"]["hermes-agy"]["config"]["accounts"]["reserve-2"]
    state_no2 = json.loads(json.dumps(exhausted))
    del state_no2["agy_accounts"]["accounts"]["reserve-2"]
    stale_out = _consumer(cfg_no2, state_no2, scope=permitted_b, session_id="s-b", now=NOW,
                          project_id="proj-b", gateway=owner_gateway, tmp_path=tmp_path)
    assert stale_out["select"].get("error") == "LoginUnavailable"
    assert stale_out["decide"].get("error") == "LoginUnavailable"
    store.apply_grant(login_id="reserve-2", login_root_id=other_root, profile_id="default",
                      scope_kind="project", scope_id="proj-b", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-other", now=NOW, path=p2)
    both = _fresh_scope(p2, project="proj-b", session="s-other")
    assert sorted(g["login_id"] for g in both["grants"]) == ["old-reserve", "reserve-2"]
    sep = _consumer(cfg, exhausted, scope=both, session_id="s-other", now=NOW,
                    project_id="proj-b", gateway=owner_gateway, tmp_path=tmp_path)
    assert sep["select"] == {"id": "reserve-2", "reserve": True}
    assert sep["decide"]["id"] == "reserve-2"
    store.release_grants(profile_id="default", scope_kind="project", scope_id="proj-a",
                         now=NOW + timedelta(hours=1), path=p2)
    etc = NOW + timedelta(hours=1, minutes=1)
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=5,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=etc, path=p2)
    renewed = _fresh_scope(p2, project="proj-a", session="s-op", at=etc)
    renewed_sel = _consumer(cfg, _state(primary_dir, reserve_dir, primary_exhausted=True, at=etc, other_dir=other_dir),
                            scope=renewed, session_id="s-op", now=etc, project_id="proj-a",
                            gateway=owner_gateway, tmp_path=tmp_path)
    assert renewed_sel["select"] == {"id": "reserve", "reserve": True}
    assert renewed_sel["decide"]["source"] == "grant"


# ---------------------------------------------------------------------------
# Command: read-only status/help; mutations unavailable; config validator reuse
# ---------------------------------------------------------------------------

def test_plugin_register_exposes_agy_reserve_command(monkeypatch):
    repo_root = str(Path(__file__).resolve().parents[1])
    module_name = "g3cmd_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(repo_root, "__init__.py"),
        submodule_search_locations=[repo_root],
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [repo_root]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    commands: dict = {}
    unloads: list = []

    class Ctx:
        def has_capability(self, name):
            return name == "delegated_runtime"
        def session_surface(self):
            return "cli"
        def register_delegated_runtime(self, spec_obj):
            pass
        def register_command(self, name, handler, **kwargs):
            commands[name] = handler
        def on_unload(self, fn):
            unloads.append(fn)

    try:
        module.register(Ctx())
        assert "agy-reserve" in commands and callable(commands["agy-reserve"])
    finally:
        for fn in unloads:
            try:
                fn()
            except Exception:
                pass
        from providers import unregister_provider

        unregister_provider("hermes-agy")
        for key in list(sys.modules):
            if key == module_name or key.startswith(module_name + "."):
                sys.modules.pop(key, None)


def test_command_reserve_identity_uses_hardened_config_validator(env_home):
    cfg, reserve_dir, primary_dir, _ = _write_config(env_home)
    logins = {item.id: item for item in login_accounts.configured_logins(cfg)}
    spec, err = cmd._reserve_login("reserve")
    assert err == "" and spec is not None
    assert spec["login_id"] == logins["reserve"].id
    assert spec["login_root_id"] == logins["reserve"].root_id == _root(reserve_dir)
    assert spec["label"] == logins["reserve"].label
    plain_cfg = {"plugins": {"entries": {"hermes-agy": {"config": {"accounts": {
        "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(primary_dir)},
        "plain": {"label": "Plain", "priority": 1, "gemini_dir": str(reserve_dir)},
    }}}}}}
    (env_home / "config.yaml").write_text(json.dumps(plain_cfg), encoding="utf-8")
    assert "not marked reserve: true" in cmd._reserve_login("plain")[1]
    assert "not configured" in cmd._reserve_login("missing")[1]
    bad_cfg = {"plugins": {"entries": {"hermes-agy": {"config": {"accounts": {
        "reserve": {"label": "R", "reserve": "yes", "gemini_dir": str(reserve_dir)},
    }}}}}}
    (env_home / "config.yaml").write_text(json.dumps(bad_cfg), encoding="utf-8")
    assert "configuration is invalid" in cmd._reserve_login("reserve")[1]


def test_independent_roots_session_grants_do_not_block_projectless_grant(tmp_path):
    home = tmp_path / "h"
    cfg, reserve_dir, primary_dir, other_dir = _write_config(home, with_reserve_two=True)
    root = _root(reserve_dir)
    other_root = _root(other_dir)
    exhausted = _state(primary_dir, reserve_dir, primary_exhausted=True, other_dir=other_dir)
    p = tmp_path / "independent.sqlite3"
    # Session grants on two independent roots; snapshot carries all active rows.
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="session", scope_id="s-other", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-other", now=NOW, path=p)
    store.apply_grant(login_id="reserve-2", login_root_id=other_root, profile_id="default",
                      scope_kind="session", scope_id="s-projectless", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-projectless", now=NOW, path=p)
    scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                  now=NOW, path=p)
    assert scope["project_id"] is None
    assert sorted(g["login_id"] for g in scope["grants"]) == ["reserve", "reserve-2"]
    assert "cross_account_permission" not in scope
    res = _consumer(cfg, exhausted, scope=scope, session_id="s-projectless", now=NOW,
                    project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert res["select"] == {"id": "reserve-2", "reserve": True}
    assert res["decide"]["id"] == "reserve-2" and res["decide"]["source"] == "grant"
    # The other session still resolves its own grant from a fresh snapshot.
    scope_other = store.authority_scope(profile_id="default", project_id=None, session_id="s-other",
                                        now=NOW, path=p)
    other = _consumer(cfg, exhausted, scope=scope_other, session_id="s-other", now=NOW,
                      project_id=None, gateway={"role": "owner", "verified": True}, tmp_path=tmp_path)
    assert other["select"] == {"id": "reserve", "reserve": True}
    assert other["decide"]["id"] == "reserve"


def test_independent_roots_project_on_R_exact_session_on_S_both_apis(tmp_path):
    """Positive round trip: project grant on R, exact session grant on S, unrelated caller denied."""
    home = tmp_path / "h"
    cfg, reserve_dir, primary_dir, other_dir = _write_config(home, with_reserve_two=True)
    root = _root(reserve_dir)
    other_root = _root(other_dir)
    exhausted = _state(primary_dir, reserve_dir, primary_exhausted=True, other_dir=other_dir)
    healthy = _state(primary_dir, reserve_dir, primary_exhausted=False, other_dir=other_dir)
    owner_gateway = {"role": "owner", "verified": True}
    p = tmp_path / "independent-roundtrip.sqlite3"
    store.apply_grant(login_id="reserve", login_root_id=root, profile_id="default",
                      scope_kind="project", scope_id="proj-a", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p)
    store.apply_grant(login_id="reserve-2", login_root_id=other_root, profile_id="default",
                      scope_kind="session", scope_id="s-projectless", hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-projectless", now=NOW, path=p)
    scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-projectless",
                                  now=NOW, path=p)
    assert scope["project_id"] is None
    assert sorted(g["login_id"] for g in scope["grants"]) == ["reserve", "reserve-2"]
    assert "cross_account_permission" not in scope
    chosen = _consumer(cfg, exhausted, scope=scope, session_id="s-projectless", now=NOW,
                       project_id=None, gateway=owner_gateway, tmp_path=tmp_path)
    assert chosen["select"] == {"id": "reserve-2", "reserve": True}
    assert chosen["decide"]["id"] == "reserve-2" and chosen["decide"]["source"] == "grant"
    # Unrelated project-less caller on another session is denied both reserve roots.
    other_scope = store.authority_scope(profile_id="default", project_id=None, session_id="s-other",
                                        now=NOW, path=p)
    other = _consumer(cfg, exhausted, scope=other_scope, session_id="s-other", now=NOW,
                      project_id=None, gateway=owner_gateway, tmp_path=tmp_path)
    assert other["select"].get("error") == "LoginUnavailable"
    assert other["decide"].get("error") == "LoginUnavailable"
    assert other["select"].get("id") not in ("reserve", "reserve-2")
    # Unrelated project caller is denied both reserve roots too; healthy ordinary still works.
    proj_scope = store.authority_scope(profile_id="default", project_id="proj-b", session_id="s-op",
                                       now=NOW, path=p)
    proj = _consumer(cfg, exhausted, scope=proj_scope, session_id="s-op", now=NOW,
                     project_id="proj-b", gateway=owner_gateway, tmp_path=tmp_path)
    assert proj["select"].get("error") == "LoginUnavailable"
    assert proj["decide"].get("error") == "LoginUnavailable"
    healthy_proj = _consumer(cfg, healthy, scope=proj_scope, session_id="s-op", now=NOW,
                             project_id="proj-b", tmp_path=tmp_path)
    assert healthy_proj["select"] == {"id": "primary", "reserve": False}


# ---------------------------------------------------------------------------
# Command privacy: no details/existence/status store access without host authority
# ---------------------------------------------------------------------------

def test_command_status_and_mutations_fail_closed_without_host_authority(env_home, monkeypatch):
    _write_config(env_home)
    _seed_sessions(env_home)
    ctx = MiniCtx(env_home)
    cmd.register_command(ctx)
    p = store.store_path(env_home)
    # Store must not be read or created for any unauthorized status/apply/release.
    origins = [
        (None, "s-op", "local"),
        (_source(), "s-op", "local"),
        (_source(chat_type="group", chat_id="group"), "s-op", "local"),
        (_source(is_bot=True), "s-op", "local"),
        (_source(user_id="bot:peer"), "s-op", "local"),
        (_source(profile="other"), "s-op", "local"),
        (type("Peer", (), {"platform": "peer", "chat_type": "dm", "user_id": "peer:1",
                           "is_bot": False, "profile": None})(), "s-op", "peer"),
    ]
    detail_markers = ("Login", "login", "expires", "Expires", "covered", "Account:",
                      "Scope:", "No recorded", "recorded reservation", "root", "session:")
    for src, sid, plat in origins:
        out = cmd.handle_command("status", source=src, session_id=sid, platform=plat, ctx=ctx, now=NOW)
        assert "requires a verified direct operator context" in out, (src, out)
        assert "No reservation information" not in out or "nothing was changed" in out
        for marker in detail_markers:
            assert marker not in out, (marker, out)
        assert not p.parent.exists(), "unauthorized status must not create/read the store"
    # Real host dispatch also refuses status and exposes no details/existence.
    dispatched = _invoke(ctx, "status", source=_source(), session_id="s-op")
    assert "requires a verified direct operator context" in dispatched
    assert "No recorded reservation" not in dispatched
    assert not p.parent.exists()
    # Apply/release remain unavailable and never create/read the store.
    for args in ("apply reserve 30", "release"):
        for src, sid, plat in origins:
            out = cmd.handle_command(args, source=src, session_id=sid, platform=plat, ctx=ctx, now=NOW)
            assert "requires a verified direct operator context" in out
            assert not p.parent.exists()
    # Help stays generic and store-free; unknown command returns usage only.
    help_out = cmd.handle_command("help", source=None, ctx=ctx)
    assert "/agy-reserve help" in help_out and "verified" in help_out
    assert not p.parent.exists()
    unknown = cmd.handle_command("bogus", source=None, ctx=ctx)
    assert "Unknown command" in unknown and not p.parent.exists()
    # Even with an existing grant, unauthorized status reveals neither details nor existence
    # and does not call store.status (no store read).
    store.apply_grant(login_id="reserve", login_root_id=_root(env_home / "gemini-reserve"),
                      profile_id="default", scope_kind="session", scope_id="s-projectless",
                      hours=30, granted_by_actor="uid:1000", granted_by_session="s-projectless",
                      now=NOW, path=p)
    import reservation_store as rstore

    def _must_not_read(*args, **kwargs):
        raise AssertionError("status must not read the store without verified host authority")

    monkeypatch.setattr(rstore, "status", _must_not_read)
    still = cmd.handle_command("status", source=_source(), session_id="s-projectless",
                               platform="local", ctx=ctx, now=NOW)
    assert "requires a verified direct operator context" in still
    assert "reserve" not in still.lower() and "no recorded" not in still.lower()
    assert "s-projectless" not in still
    # Store remains independently usable/releasable outside the command.
    monkeypatch.undo()
    active = store.active_grants(now=NOW, path=p)
    assert len(active) == 1
    released = store.release_grants(profile_id="default", scope_kind="session",
                                    scope_id="s-projectless", now=NOW, path=p)
    assert len(released) == 1


def test_command_old_host_without_verified_api_denies_all_operations(env_home):
    _write_config(env_home)
    _seed_sessions(env_home)
    ctx = MiniCtx(env_home)
    # Simulate an older HostSessions/plugin context without command_identity.
    ctx.sessions = object()
    cmd.register_command(ctx)
    p = store.store_path(env_home)
    for args in ("status", "apply reserve 1", "release"):
        out = _invoke(ctx, args, source=_source(), session_id="s-op")
        assert "verified host command identity is unavailable" in out
        assert not p.parent.exists()
    assert "/agy-reserve" in _invoke(ctx, "help", source=None, session_id="")


def test_authorized_status_formatter_hides_raw_handles_and_roots(tmp_path):
    home = tmp_path / "h"
    reserve_dir = home / "gemini-reserve"
    other_dir = home / "gemini-reserve-2"
    reserve_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)
    root_a = _root(reserve_dir)
    root_b = _root(other_dir)
    p = tmp_path / "fmt.sqlite3"
    raw_session = "raw-session-handle-xyz-123"
    raw_project = "raw-project-id-999"
    store.apply_grant(login_id="internal_acct_a", login_root_id=root_a, profile_id="default",
                      scope_kind="session", scope_id=raw_session, hours=30,
                      granted_by_actor="uid:1000", granted_by_session=raw_session, now=NOW, path=p)
    store.apply_grant(login_id="internal_acct_b", login_root_id=root_b, profile_id="default",
                      scope_kind="project", scope_id=raw_project, hours=30,
                      granted_by_actor="uid:1000", granted_by_session="s-op", now=NOW, path=p)
    status = store.status(now=NOW, path=p)
    text = cmd.format_authorized_status(
        status, profile_id="default", session_id=raw_session,
        login_labels={"internal_acct_a": "Reserve Pro", "internal_acct_b": "Reserve Backup"},
    )
    assert "Account: Reserve Pro" in text and "Scope: this session" in text
    assert "Account: Reserve Backup" in text and "Scope: project" in text
    assert "Expires: " in text and "Remaining: " in text
    assert "covered by a session reservation: yes" in text
    assert "effective account is chosen at the next turn" in text
    assert "no automatic quota permission" in text
    # Raw handles, hashes, ids and project ids never appear; labels stay distinct from scope.
    for secret in (raw_session, raw_project, root_a, root_b, root_a[:12], root_b[:12],
                   "internal_acct_a", "internal_acct_b", "uid:1000"):
        assert secret not in text, secret
    # Unknown login id renders generic account label, never the raw id.
    only_unknown = {"now": NOW.isoformat(), "active": [status["active"][0]]}
    text2 = cmd.format_authorized_status(
        only_unknown, profile_id="default", session_id=raw_session, login_labels={},
    )
    assert "Account: reserved account" in text2
    assert "internal_acct_a" not in text2
    # Another session scope is described as another session, not by raw identifier.
    text3 = cmd.format_authorized_status(
        status, profile_id="default", session_id="different-session",
        login_labels={"internal_acct_a": "Reserve Pro", "internal_acct_b": "Reserve Backup"},
    )
    assert "Scope: another session" in text3 and raw_session not in text3
    assert "covered by a session reservation: no" in text3
