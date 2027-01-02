"""End-to-end local gateway command path → real plugin handler → store → selector.

Synthetic profile/home and SQLite fixtures only; no live files, credentials,
network, providers or real accounts. Requires the grant-host core copy on
PYTHONPATH (provides HostSessions.command_identity and the gateway binding).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import types
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

import login_accounts
import reservation_command
import reservation_store as store
from gateway.owner_identity import host_owner_subject
from persistence.conversation.sessions import NewSession

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _root(d: Path) -> str:
    return hashlib.sha256(os.path.realpath(str(d)).encode("utf-8")).hexdigest()


def _config(home: Path) -> tuple[dict, Path, Path, Path]:
    primary = home / "gemini-primary"
    reserve = home / "gemini-reserve"
    reserve2 = home / "gemini-reserve-2"
    for d in (primary, reserve, reserve2):
        d.mkdir(parents=True, exist_ok=True)
    accounts = {
        "primary": {"label": "Primary", "priority": 0, "gemini_dir": str(primary)},
        "reserve": {"label": "Reserve", "priority": 1, "gemini_dir": str(reserve), "reserve": True},
        "reserve-2": {"label": "Reserve 2", "priority": 1, "gemini_dir": str(reserve2), "reserve": True},
    }
    cfg = {
        "model": {"provider": "custom", "default": "probe-model", "base_url": "http://127.0.0.1:9/v1"},
        "auxiliary": {"title_generation": {"enabled": False}},
        "platform_toolsets": {"cli": []},
        "gateway": {"multiplex_profiles": False},
        "plugins": {"entries": {"hermes-agy": {"config": {"accounts": accounts}}}},
    }
    return cfg, primary, reserve, reserve2


def _state(primary: Path, reserve: Path, reserve2: Path, *, exhausted: bool = True,
           at: datetime = NOW) -> dict:
    observed = (at - timedelta(seconds=30)).isoformat()
    future = (at + timedelta(hours=5)).isoformat()

    def acct(d: Path, priority: int, exhausted_flag: bool) -> dict:
        pool = {
            "health": "ok", "eligible": True,
            "weekly_left": 0.0 if exhausted_flag else 80.0,
            "short_left": 0.0 if exhausted_flag else 70.0,
            "weekly_reset_at": future if exhausted_flag else None,
            "short_reset_at": future if exhausted_flag else None,
            "pace": 10.0,
        }
        return {"label": "x", "priority": priority, "root_id": _root(d), "status": "ok",
                "observed_at": observed, "models": ["gemini-4-neon"],
                "pools": {"agy-gemini": pool, "agy-3p": pool}}

    return {"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": {
        "primary": acct(primary, 0, exhausted),
        "reserve": acct(reserve, 1, False),
        "reserve-2": acct(reserve2, 1, False),
    }}}


class World:
    def __init__(self, tmp_path: Path, monkeypatch):
        from gateway.config import GatewayConfig
        from gateway.session import SessionStore
        from gateway.session_authority import SessionAuthority
        from persistence_assembly import open_persistence, profile_scope
        from hermes_constants import set_hermes_home_override

        self.tmp = tmp_path
        self.hermes_home = tmp_path / "home"
        self.user_home = tmp_path / "user-home"
        self.hermes_home.mkdir(parents=True, exist_ok=True)
        self.user_home.mkdir(parents=True, exist_ok=True)
        self.cfg, self.primary_dir, self.reserve_dir, self.reserve2_dir = _config(self.hermes_home)
        (self.hermes_home / "config.yaml").write_text(json.dumps(self.cfg), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(self.hermes_home))
        monkeypatch.setenv("HOME", str(self.user_home))
        self._home_token = set_hermes_home_override(self.hermes_home)
        from gateway import run
        monkeypatch.setattr(run, "_hermes_home", self.hermes_home)
        self.store = SessionStore(self.hermes_home / "sessions", GatewayConfig())
        self.db = self.store.persistence
        runner = SimpleNamespace(
            session_store=self.store, _session_db=self.db, adapters={}, _draining=False,
            _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
            _handle_message=None, _peek_session_state=lambda key: None,
            config=GatewayConfig(),
        )
        runner._adapters_for_profile = lambda profile: runner.adapters
        runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
        runner._resident_agent_for = lambda *a, **k: None
        runner._session_key_for_source = lambda source: self.store._generate_session_key(source)
        runner._session_env_scope = lambda context: nullcontext()

        async def _run_in_executor_with_context(fn, *args):
            return await asyncio.to_thread(fn, *args)

        runner._run_in_executor_with_context = _run_in_executor_with_context
        from gateway.run import GatewayRunner
        runner._hm_run_plugin_handler = types.MethodType(GatewayRunner._hm_run_plugin_handler, runner)
        runner._hm_dispatch_plugin_command = types.MethodType(GatewayRunner._hm_dispatch_plugin_command, runner)
        self.runner = runner
        self._open = open_persistence(profile_scope(home=self.hermes_home))
        self.authority = SessionAuthority(
            runner, profile_id=str(self.hermes_home), instance_id="owner",
            persistence=self._open, epoch=self.db.runtime.begin_epoch(instance_id="owner"),
        )
        runner.session_authority = self.authority
        self.host_owner = host_owner_subject()
        self.caps = frozenset({
            "session:create", "session:read", "session:submit", "session:control",
            "session:approve", "session:respond", "session:operator",
        })

    def close(self) -> None:
        reservation_command.uninstall()
        try:
            self.store.close_all_db_handles()
            self._open.close()
        finally:
            from hermes_constants import reset_hermes_home_override

            reset_hermes_home_override(self._home_token)

    def actor(self, subject: str | None = None):
        from gateway.session_contract import SessionActor
        from gateway.owner_identity import same_owner
        who = subject or self.host_owner
        caps = self.caps if same_owner(who, self.host_owner) else self.caps - {"session:operator"}
        return SessionActor(who, str(self.hermes_home), caps, "transport-1")

    def connection(self, actor=None):
        return SimpleNamespace(authority=self.authority, actor=actor or self.actor(), subscriptions=set())

    def create_project(self, name: str, *, slug: str, folders: list[str] | None = None) -> str:
        from hermes_cli.projects_db import connect_closing, create_project
        with connect_closing(profile="default") as conn:
            return create_project(conn, name=name, slug=slug, agents=["default"],
                                  folders=folders, profile="default")

    def create_local(self, actor, request_id: str, *, project_id: str | None = None,
                     source: str = "gui", cwd: str | None = None, title: str | None = None):
        from gateway.session_local import create_local_session
        params = {"request_id": request_id, "source": source, "cwd": str(cwd or self.tmp),
                  "toolsets": [], "model": "probe-model"}
        if project_id is not None:
            params["project_id"] = project_id
        session = create_local_session(self.authority, actor, params)
        if title is not None:
            self.raw_update("UPDATE sessions SET title=? WHERE id=?", (title, session.session_id))
        return session

    def row(self, sid: str):
        return self.authority.persistence.sessions.get(sid)

    def raw_update(self, sql: str, params: tuple):
        holder = self.authority.persistence.sessions._store.holder()
        return holder._execute_write(lambda conn: conn.execute(sql, params))

    def set_project_membership_raw(self, sid: str, value) -> None:
        self.raw_update("UPDATE sessions SET project_id=? WHERE id=?", (value, sid))

    def target_facts(self, sid: str) -> tuple[str, str, str | None]:
        """Current target host facts: profile, exact session id, explicit project id or None."""
        row = self.row(sid)
        project_id = row.project_id if getattr(row, "project_id", None) else None
        return "default", sid, project_id

    def register_plugin(self, monkeypatch, *, home: Path | None = None, profile: str = "default"):
        from hermes_cli.plugin_sdk.sessions import HostSessions
        from hermes_cli import plugins as plugins_mod

        world = self

        class PluginCtx:
            def __init__(self):
                self.plugin_id = "hermes-agy"
                self.profile_name = profile
                self._home = home or world.hermes_home
                self.sessions = HostSessions(self, lambda: self._home)
                self.commands: dict[str, object] = {}

            def register_command(self, name, handler, **kwargs):
                self.commands[name] = handler
                return {"name": name}

        ctx = PluginCtx()
        reservation_command.register_command(ctx)
        handler = ctx.commands["agy-reserve"]
        monkeypatch.setattr(plugins_mod, "registered_plugin_command",
                            lambda name: "agy-reserve" if name == "agy-reserve" else None)
        monkeypatch.setattr(plugins_mod, "get_plugin_command_handler",
                            lambda name: handler if name == "agy-reserve" else None)
        self.plugin_ctx = ctx
        self.handler = handler
        return ctx

    async def command(self, sid: str, args: str, *, actor=None) -> str:
        from gateway.session_commands import execute_command
        from gateway.session_contract import SessionRef
        ref = SessionRef(self.authority.profile_id, sid)
        command = "/agy-reserve" + ((" " + args) if args else "")
        result = await execute_command(self.connection(actor), ref, {"command": command})
        assert result["type"] == "exec", result
        return result["output"]

    def selector_scope(self, sid: str, *, at: datetime = NOW) -> dict:
        profile, target_sid, project_id = self.target_facts(sid)
        return store.authority_scope(profile_id=profile, project_id=project_id,
                                     session_id=target_sid, now=at,
                                     path=store.store_path(self.hermes_home))

    def selector_select(self, sid: str, *, at: datetime = NOW, exhausted: bool = True):
        profile, target_sid, project_id = self.target_facts(sid)
        state_path = self.tmp / f"state-{sid}-{int(at.timestamp())}.json"
        state_path.write_text(json.dumps(_state(self.primary_dir, self.reserve_dir,
                                                self.reserve2_dir, exhausted=exhausted, at=at)),
                              encoding="utf-8")
        scope = self.selector_scope(sid, at=at)
        return login_accounts.select_login(
            "gemini-4-neon", config=self.cfg, state_path=state_path, session_id=target_sid,
            profile_id=profile, project_id=project_id, now=at, authority_scope=scope,
        )

    def selector_decide(self, sid: str, *, at: datetime = NOW, exhausted: bool = True,
                        gateway=None):
        profile, target_sid, project_id = self.target_facts(sid)
        state_path = self.tmp / f"state-{sid}-{int(at.timestamp())}.json"
        state_path.write_text(json.dumps(_state(self.primary_dir, self.reserve_dir,
                                                self.reserve2_dir, exhausted=exhausted, at=at)),
                              encoding="utf-8")
        scope = self.selector_scope(sid, at=at)
        return login_accounts.decide_turn_login(
            "gemini-4-neon", config=self.cfg, state_path=state_path, session_id=target_sid,
            profile_id=profile, project_id=project_id, now=at, authority_scope=scope,
            gateway_eligibility=gateway,
        )


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    monkeypatch.setattr(store, "utcnow", lambda: NOW)
    try:
        yield w
    finally:
        w.close()


def _assert_no_private(text: str, world: World, sid: str | None = None,
                       project_id: str | None = None) -> None:
    for secret in (str(world.reserve_dir), str(world.reserve2_dir),
                   _root(world.reserve_dir), _root(world.reserve2_dir),
                   _root(world.reserve_dir)[:12], _root(world.reserve2_dir)[:12]):
        assert secret not in text
    if sid:
        assert sid not in text
    if project_id:
        assert project_id not in text


@pytest.mark.asyncio
async def test_gateway_current_session_apply_status_release_and_selector_roundtrip(world, monkeypatch):
    world.register_plugin(monkeypatch)
    session = world.create_local(world.actor(), "owner-current")
    sid = session.session_id
    row = world.row(sid)
    assert row.project_id is None

    out = await world.command(sid, "apply reserve 30")
    assert "Reservation recorded" in out
    assert "Account: Reserve" in out and "Scope: this session" in out
    assert "Expires: 2027-01-02T18:00:00+00:00" in out and "Action: applied" in out
    assert "recorded reservation only" in out
    assert "effective account is chosen at the next turn" in out
    assert "no automatic quota permission" in out
    _assert_no_private(out, world, sid)
    assert "login" not in out.lower()

    p = store.store_path(world.hermes_home)
    active = store.active_grants(now=NOW, path=p)
    assert len(active) == 1
    assert active[0]["scope_kind"] == "session" and active[0]["scope_id"] == sid
    assert active[0]["profile_id"] == "default" and active[0]["login_id"] == "reserve"
    scope = world.selector_scope(sid)
    assert scope["profile_id"] == "default" and scope["session_id"] == sid
    assert scope["project_id"] is None and len(scope["grants"]) == 1
    assert "cross_account_permission" not in scope
    chosen = world.selector_select(sid)
    assert chosen.id == "reserve" and chosen.reserve is True
    decision = world.selector_decide(sid)
    assert decision.login.id == "reserve" and decision.source == "grant"

    status = await world.command(sid, "status")
    assert "Recorded reservations for this target:" in status
    assert "Account: Reserve" in status and "Scope: this session" in status
    assert "Action: recorded" in status and "recorded reservation only" in status
    _assert_no_private(status, world, sid)

    released = await world.command(sid, "release")
    assert "Reservation released" in released
    assert "Account: Reserve" in released and "Scope: this session" in released
    assert "Action: released" in released
    assert "effective account" not in released  # concise release; no false effective claim
    _assert_no_private(released, world, sid)
    assert store.active_grants(now=NOW, path=p) == []
    after_status = await world.command(sid, "status")
    assert "No recorded reservation for this target." in after_status
    assert "recorded reservation only" in after_status
    # Fresh snapshot after release no longer selects reserve; ordinary primary returns.
    assert world.selector_select(sid, exhausted=False).id == "primary"


@pytest.mark.asyncio
async def test_gateway_named_session_exact_target_and_no_profile_only_release(world, monkeypatch):
    world.register_plugin(monkeypatch)
    first = world.create_local(world.actor(), "owner-first")
    second = world.create_local(world.actor(), "owner-second")
    s1, s2 = first.session_id, second.session_id
    assert world.row(s1).project_id is None and world.row(s2).project_id is None

    out = await world.command(s1, f"apply reserve-2 5 session {s2}")
    assert "Reservation recorded" in out
    assert "Account: Reserve 2" in out and "Scope: selected session" in out
    assert "Action: applied" in out
    _assert_no_private(out, world, s2)
    assert s1 not in out
    p = store.store_path(world.hermes_home)
    active = store.active_grants(now=NOW, path=p)
    assert len(active) == 1 and active[0]["scope_id"] == s2 and active[0]["login_id"] == "reserve-2"
    # Selector for the named target session uses that target's own host facts.
    assert world.selector_select(s2).id == "reserve-2"
    assert world.selector_decide(s2).login.id == "reserve-2"
    # Issuer's own session is not covered.
    status_s1 = await world.command(s1, "status")
    assert "No recorded reservation for this target." in status_s1
    status_s2_named = await world.command(s1, f"status session {s2}")
    assert "Recorded reservations for this target:" in status_s2_named
    assert "Account: Reserve 2" in status_s2_named and "Scope: selected session" in status_s2_named
    _assert_no_private(status_s2_named, world, s2)
    status_s2_own = await world.command(s2, "status")
    assert "Scope: this session" in status_s2_own and "Account: Reserve 2" in status_s2_own
    _assert_no_private(status_s2_own, world, s2)

    # Add a reservation on the issuer's session; releasing one target must not release the other.
    own = await world.command(s1, "apply reserve 1")
    assert "Scope: this session" in own
    assert len(store.active_grants(now=NOW, path=p)) == 2
    released_s1 = await world.command(s1, "release")
    assert "Scope: this session" in released_s1
    remaining = store.active_grants(now=NOW, path=p)
    assert len(remaining) == 1 and remaining[0]["scope_id"] == s2 and remaining[0]["login_id"] == "reserve-2"
    # Releasing named target releases only that exact target.
    released_s2 = await world.command(s1, f"release session {s2}")
    assert "Scope: selected session" in released_s2
    assert store.active_grants(now=NOW, path=p) == []
    assert "No recorded reservation for this target." in await world.command(s1, "status")


@pytest.mark.asyncio
async def test_gateway_project_targets_unavailable_and_workspace_mismatch(world, monkeypatch):
    world.register_plugin(monkeypatch)
    p1 = world.create_project("Alpha", slug="alpha", folders=[str(world.tmp)])
    p2 = world.create_project("Beta", slug="beta")
    assigned = world.create_local(world.actor(), "assigned-alpha", project_id=p1)
    sid = assigned.session_id
    p = store.store_path(world.hermes_home)
    for args in (f"apply reserve 1 project {p1}", f"status project {p1}", f"release project {p1}"):
        out = await world.command(sid, args)
        assert "project-scoped reservations are unavailable" in out
        assert not p.exists(), "project refusal must not touch the store"
    # Auto (no project) session cannot target a project.
    auto = world.create_local(world.actor(), "auto-session")
    out_auto = await world.command(auto.session_id, f"apply reserve 1 project {p1}")
    assert "requires a verified direct operator context" in out_auto
    assert not p.exists()
    # Assigned project A cannot target foreign project B (membership/workspace mismatch).
    out_foreign = await world.command(sid, f"apply reserve 1 project {p2}")
    assert "requires a verified direct operator context" in out_foreign
    assert not p.exists()
    # Owner in project A cannot manage a named session in project B (workspace mismatch).
    other = world.create_local(world.actor(), "assigned-beta", project_id=p2)
    out_ws = await world.command(sid, f"apply reserve 1 session {other.session_id}")
    assert "requires a verified direct operator context" in out_ws
    assert not p.exists()
    # A named session in the same project workspace is allowed.
    same = world.create_local(world.actor(), "assigned-alpha-2", project_id=p1)
    ok = await world.command(sid, f"apply reserve 1 session {same.session_id}")
    assert "Reservation recorded" in ok and "Scope: selected session" in ok
    _assert_no_private(ok, world, same.session_id)
    assert len(store.active_grants(now=NOW, path=p)) == 1
    # Selector receives the target's own facts (assigned project p1, exact target session).
    assert world.selector_select(same.session_id).id == "reserve"
    assert world.selector_decide(same.session_id).login.id == "reserve"


@pytest.mark.asyncio
async def test_gateway_target_leaves_project_before_use(world, monkeypatch):
    world.register_plugin(monkeypatch)
    p1 = world.create_project("Alpha", slug="alpha", folders=[str(world.tmp)])
    session = world.create_local(world.actor(), "leaving-project", project_id=p1)
    sid = session.session_id
    p = store.store_path(world.hermes_home)
    # Project reservation on reserve root P1 (store API; project command unavailable).
    store.apply_grant(login_id="reserve", login_root_id=_root(world.reserve_dir),
                      profile_id="default", scope_kind="project", scope_id=p1, hours=30,
                      granted_by_actor=world.host_owner, granted_by_session=sid,
                      now=NOW, path=p)
    # While still in project: target's current facts project_id=p1 select reserve.
    assert world.target_facts(sid)[2] == p1
    assert world.selector_select(sid).id == "reserve"
    assert world.selector_decide(sid).login.id == "reserve"
    # Target leaves the project before use (auto / no project).
    world.set_project_membership_raw(sid, None)
    assert world.row(sid).project_id is None
    assert world.target_facts(sid)[2] is None
    # Fresh snapshot/request use target's current membership None: project grant cannot cover.
    try:
        chosen = world.selector_select(sid, exhausted=False)
        assert chosen.id == "primary"
    except login_accounts.LoginUnavailable:
        pass
    with pytest.raises(login_accounts.LoginUnavailable):
        world.selector_decide(sid, exhausted=True)
    # Detached ("") membership is also verified absence (None), not project p1.
    world.set_project_membership_raw(sid, "")
    assert world.target_facts(sid)[2] is None
    try:
        assert world.selector_select(sid, exhausted=False).id == "primary"
    except login_accounts.LoginUnavailable:
        pass
    # Exact session reservation recorded via command remains usable for the exact session
    # after leaving the project (selector receives current target facts None).
    store.release_grants(profile_id="default", scope_kind="project", scope_id=p1, now=NOW, path=p)
    out = await world.command(sid, "apply reserve-2 5")
    assert "Reservation recorded" in out and "Scope: this session" in out
    assert world.target_facts(sid)[2] is None
    assert world.selector_select(sid).id == "reserve-2"
    assert world.selector_decide(sid).login.id == "reserve-2"


@pytest.mark.asyncio
async def test_gateway_denies_unverified_foreign_peer_nonlocal_copied_and_automation(world, monkeypatch, tmp_path):
    world.register_plugin(monkeypatch)
    owner = world.create_local(world.actor(), "owner-main")
    sid = owner.session_id
    p = store.store_path(world.hermes_home)

    # Unverified foreign actor on own foreign session.
    foreign = world.actor("other-user")
    foreign_session = world.create_local(foreign, "foreign-session")
    out = await world.command(foreign_session.session_id, "apply reserve 1", actor=foreign)
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    # Foreign actor on owner session is refused by authority.
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        await world.command(sid, "apply reserve 1", actor=foreign)
    assert not p.exists()

    # Other profile: plugin HostSessions bound to a different profile store.
    other_home = tmp_path / "other-home"
    other_home.mkdir()
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope(home=other_home)) as other_store:
        other_store.ready()
    world.register_plugin(monkeypatch, home=other_home)
    out = await world.command(sid, "apply reserve 1")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    world.register_plugin(monkeypatch)

    # Direct invoke_plugin_command without gateway binding (unverified/copied caller).
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    out = invoke_plugin_command(world.handler, "apply reserve 1", session_id=sid,
                                source=SimpleNamespace(platform="local", chat_type="dm",
                                                       user_id=world.host_owner, is_bot=False))
    assert "requires a verified direct operator context" in out
    assert not p.exists()

    # Copied gateway context is inactive after the handler returns.
    import contextvars
    captured: dict = {}

    def capturing_handler(raw_args, **kwargs):
        captured["ctx"] = contextvars.copy_context()
        return world.handler(raw_args, **kwargs)

    from hermes_cli import plugins as plugins_mod
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler",
                        lambda name: capturing_handler if name == "agy-reserve" else None)
    assert "/agy-reserve" in await world.command(sid, "help")
    copied = captured["ctx"]
    out = copied.run(lambda: reservation_command.handle_command(
        "apply reserve 1", session_id=sid, ctx=world.plugin_ctx))
    assert "requires a verified direct operator context" in out
    assert not p.exists()

    # Peer/non-local caller through the real plugin handler binding.
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.platforms.event import MessageEvent
    source = SessionSource(platform=Platform.TELEGRAM, user_id=world.host_owner,
                           chat_id="c1", chat_type="dm", user_name="owner")
    event = MessageEvent(text="/agy-reserve apply reserve 1", source=source)
    now = datetime.now()
    entry = SessionEntry(session_key="k", session_id=sid, created_at=now, updated_at=now)
    out = await world.runner._hm_run_plugin_handler(
        world.handler, event, source, entry, args="apply reserve 1",
        command_actor=world.actor(), command_profile_id=str(world.hermes_home),
        command_source_authorized=True,
    )
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    # Peer platform object through direct handler also denied (no bound context).
    peer = SimpleNamespace(platform="peer", chat_type="dm", user_id="peer:1", is_bot=False)
    out = invoke_plugin_command(world.handler, "apply reserve 1", session_id=sid, source=peer)
    assert "requires a verified direct operator context" in out
    assert not p.exists()

    # Automation target (cron source) and ended target/current session.
    world.authority.persistence.sessions.create(NewSession(
        session_id="cron-target", source="cron", model="probe-model",
        user_id=world.host_owner, chat_type="dm", session_key="cron-key", chat_id="cron-chat",
    ))
    out = await world.command(sid, "apply reserve 1 session cron-target")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    ended_target = world.create_local(world.actor(), "ended-target")
    world.raw_update("UPDATE sessions SET ended_at=1, end_reason='session_reset' WHERE id=?",
                     (ended_target.session_id,))
    out = await world.command(sid, f"apply reserve 1 session {ended_target.session_id}")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    ended_current = world.create_local(world.actor(), "ended-current")
    world.raw_update("UPDATE sessions SET ended_at=1, end_reason='session_reset' WHERE id=?",
                     (ended_current.session_id,))
    out = await world.command(ended_current.session_id, "apply reserve 1")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    # Missing target and foreign-owned target.
    out = await world.command(sid, "apply reserve 1 session no-such-session")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    out = await world.command(sid, f"apply reserve 1 session {foreign_session.session_id}")
    assert "requires a verified direct operator context" in out
    assert not p.exists()
    # Ambiguous targets: both session and project, malformed target syntax.
    for args in (f"apply reserve 1 session {sid} project x", f"status session {sid} project x",
                 "apply reserve 1 session", "release session x extra"):
        out = await world.command(sid, args)
        assert "ambiguous or invalid target" in out
        assert not p.exists()
    # Help remains generic and store-free.
    help_out = await world.command(sid, "help")
    assert "/agy-reserve help" in help_out
    assert not p.exists()


@pytest.mark.asyncio
async def test_gateway_same_target_conflict_does_not_blame_wrong_account(world, monkeypatch):
    world.register_plugin(monkeypatch)
    first = world.create_local(world.actor(), "conflict-owner")
    sid = first.session_id
    out1 = await world.command(sid, "apply reserve 1")
    assert "Reservation recorded" in out1 and "Account: Reserve" in out1
    # A second login for the same exact target is refused atomically without
    # naming/blaming the requested account.
    out2 = await world.command(sid, "apply reserve-2 1")
    assert "this target already has an active reservation" in out2
    assert "Reserve 2" not in out2 and "Account:" not in out2
    p = store.store_path(world.hermes_home)
    active = store.active_grants(now=NOW, path=p)
    assert len(active) == 1 and active[0]["login_id"] == "reserve"
    # A distinct target scope can still use the other login on its own root.
    second = world.create_local(world.actor(), "other-target")
    out3 = await world.command(second.session_id, "apply reserve-2 1")
    assert "Reservation recorded" in out3 and "Account: Reserve 2" in out3
    active = store.active_grants(now=NOW, path=p)
    assert sorted(g["login_id"] for g in active) == ["reserve", "reserve-2"]
