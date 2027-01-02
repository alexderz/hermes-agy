"""Live cached-child compaction revalidation tests."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest

import session_proc

import test_cold_login_isolation as cold
import test_grant_runtime as gr
from test_override_clear import _reserve_only_turn


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Any:
    c = gr._Clock(gr.NOW)
    monkeypatch.setattr(session_proc, "_utcnow", c, raising=False)
    yield c
    session_proc.set_verified_host_identity_resolver(None)
    session_proc.close_all()


@pytest.fixture(autouse=True)
def host_identity() -> Any:
    ident = gr._Identity()
    session_proc.set_verified_host_identity_resolver(ident)
    yield ident
    session_proc.set_verified_host_identity_resolver(None)


def _report_text(world: Any) -> str:
    return cold._all_method_text(world.report())


def _prompt_count(world: Any) -> int:
    return len(cold._method_params(world.report(), "session/prompt"))


def _live_proc(agent: Any) -> Any:
    return session_proc._PROCS.get(session_proc._map_key(agent))


def _assert_preflight_refused(outcome: Any) -> None:
    assert isinstance(outcome, dict)
    assert outcome.get("noop") is True
    assert outcome.get("compacted") is False
    assert outcome.get("aborted") is False
    assert not outcome.get("error")
    assert outcome.get("headline") == "Compaction did not run."
    note = str(outcome.get("note") or "")
    assert "before any compaction was sent" in note
    assert "nothing changed" in note
    public = (str(outcome.get("headline") or "") + " " + note).lower()
    for detail in (
        "reserve",
        "primary",
        "login",
        "account",
        "root",
        "authority",
        "handle",
        "acp-",
    ):
        assert detail not in public


def test_released_grant_refuses_live_compact_without_bytes_or_spawn(monkeypatch, tmp_path, clock, host_identity):
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="live-released"
    )
    proc = _live_proc(world.agent)
    assert proc is not None and proc.login_id == "reserve"
    assert gr._release(world, clock)
    nonce = "released_live_compact_nonce_71"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    prompts_before = _prompt_count(world)
    spawns_before = world.spawns()
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    _assert_preflight_refused(outcome)
    assert nonce not in _report_text(world)
    assert _prompt_count(world) == prompts_before
    assert world.spawns() == spawns_before
    # Cached reserve child stays alive/unchanged; active-turn pin restored and no reassignment.
    current = _live_proc(world.agent)
    assert current is proc and session_proc._alive(proc)
    assert proc.active_turns == 0
    assert not any(k == session_proc._map_key(world.agent) for k in session_proc._ACTIVE_KEYS)
    binding = gr._stored(world)
    assert binding["login_override"]["login_id"] == "reserve"


def test_expired_grant_refuses_live_compact(monkeypatch, tmp_path, clock, host_identity):
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="live-expired"
    )
    clock.now = gr.NOW + timedelta(hours=31)
    nonce = "expired_live_compact_nonce_72"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    prompts_before = _prompt_count(world)
    spawns_before = world.spawns()
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    _assert_preflight_refused(outcome)
    assert nonce not in _report_text(world)
    assert _prompt_count(world) == prompts_before and world.spawns() == spawns_before


@pytest.mark.parametrize("scope", ["detached", "foreign", "no_host_context"])
def test_detached_foreign_or_unverifiable_reserve_refuses_live_compact(
    monkeypatch, tmp_path, clock, host_identity, scope
):
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name=f"live-{scope}"
    )
    if scope == "detached":
        host_identity.set("sess-cold", project=None)
    elif scope == "foreign":
        host_identity.set("sess-cold", project="proj-b")
    else:
        session_proc.set_verified_host_identity_resolver(None)
    nonce = f"refused_{scope}_live_compact_nonce_73"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    spawns_before = world.spawns()
    prompts_before = _prompt_count(world)
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    _assert_preflight_refused(outcome)
    assert nonce not in _report_text(world)
    assert _prompt_count(world) == prompts_before and world.spawns() == spawns_before


def test_active_grant_reuses_same_live_reserve_child_for_compact(monkeypatch, tmp_path, clock, host_identity):
    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="live-active"
    )
    proc = _live_proc(world.agent)
    assert proc is not None
    pid_before = proc.popen.pid
    spawns_before = world.spawns()
    nonce = "active_grant_live_compact_nonce_74"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    assert outcome["compacted"] is True
    assert cold._prompt_text(world.report()).count(nonce) == 1
    assert _prompt_count(world) == 2  # initial reserve turn + compact prompt
    assert world.spawns() == spawns_before
    assert _live_proc(world.agent) is proc
    assert proc.popen.pid == pid_before
    assert proc.active_turns == 0
    assert session_proc._map_key(world.agent) not in session_proc._ACTIVE_KEYS
    # Second legitimate compact reuses the same owner child again.
    outcome2 = session_proc.compact_session(world.agent, focus_topic=nonce + "_2", timeout=4)
    assert outcome2["compacted"] is True
    assert world.spawns() == spawns_before
    assert _live_proc(world.agent) is proc


def test_grant_after_primary_warmed_refuses_then_release_allows_primary(monkeypatch, tmp_path, clock, host_identity):
    world, dirs = gr._setup(
        monkeypatch, tmp_path, clock, name="live-warm-grant", exhausted=set()
    )
    host_identity.set("sess-cold", project="proj-a")
    world.write(cold._fake_config(session_id="acp-primary-warm", reply="primary"))
    notices: list[tuple[str, str]] = []
    first = cold._run(world, world.agent, [], "warm primary", notices)
    assert first["completed"] is True
    proc = _live_proc(world.agent)
    assert proc is not None and proc.login_id == "primary"
    # Grant arrives after primary warmed; cached primary is not the current authorized root.
    gr._apply(world, dirs, clock, scope_kind="project", scope_id="proj-a")
    nonce = "warm_primary_grant_compact_nonce_75"
    world.write(cold._fake_config(session_id="acp-primary-warm", reply="compacted"))
    spawns_before = world.spawns()
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    _assert_preflight_refused(outcome)
    assert nonce not in _report_text(world)
    assert world.spawns() == spawns_before
    assert _live_proc(world.agent) is proc and proc.active_turns == 0
    # Release returns authorization to primary; the same cached primary child can compact.
    gr._release(world, clock)
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    assert outcome["compacted"] is True
    assert nonce in cold._prompt_text(world.report())
    assert world.spawns() == spawns_before
    assert _live_proc(world.agent) is proc


def test_ordinary_and_legacy_live_compaction_still_work(monkeypatch, tmp_path):
    # Legacy unconfigured default live child.
    world = gr.boot(monkeypatch, tmp_path, name="live-legacy", session_id="sess-legacy", model="gemini-4-neon")
    world.write({"session_id": "acp-legacy", "prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    session_proc.ensure(world.agent)
    outcome = session_proc.compact_session(world.agent, focus_topic="legacy_compact_nonce_76", timeout=4)
    assert outcome["compacted"] is True
    assert "legacy_compact_nonce_76" in cold._prompt_text(world.report())
    proc = _live_proc(world.agent)
    assert proc is not None and proc.active_turns == 0


def test_both_gateway_compact_callers_refuse_released_grant_without_bytes(monkeypatch, tmp_path, clock, host_identity):
    from agent.delegated_runtime import DelegatedRuntimeSpec, register_delegated_runtime, unregister_delegated_runtime
    from gateway.slash_commands_session import _compress_delegated_runtime_outcome

    world, dirs, first, history = _reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="live-callers"
    )
    assert gr._release(world, clock)
    nonce = "gateway_callers_live_compact_nonce_77"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    spawns_before = world.spawns()
    prompts_before = _prompt_count(world)

    # Slash /compress caller.
    spec = DelegatedRuntimeSpec(
        api_mode="live_compact_gateway_test",
        run_turn=lambda *a, **k: {"final_response": "unused"},
        supports_hermes_compaction=False,
        compact_session=session_proc.compact_session,
    )
    register_delegated_runtime(spec, replace=True)
    try:
        class _Runner:
            persistence = world.agent.session_db

            def _cached_agent_for(self, session_key, lockless_fallback=False):
                return world.agent

            async def _run_in_executor_with_context(self, fn, *args):
                return fn(*args)

        runner = _Runner()
        outcome = asyncio.run(_compress_delegated_runtime_outcome(
            runner, "route", SimpleNamespace(session_id="sess-cold"),
            SimpleNamespace(preview=False, focus_topic=nonce),
            {"api_mode": "live_compact_gateway_test"},
        ))
        assert outcome is not None and outcome.status == "noop"
        assert "Compaction did not run." in outcome.text
        assert "before any compaction was sent" in outcome.text
        assert "may have taken effect" not in outcome.text
    finally:
        unregister_delegated_runtime("live_compact_gateway_test", expected=spec)
    assert nonce not in _report_text(world)
    assert _prompt_count(world) == prompts_before and world.spawns() == spawns_before

    # session.mutate compress caller (_run_delegated_compact).
    from gateway.session_mutation_compress import _run_delegated_compact

    authority = SimpleNamespace(runner=SimpleNamespace(_cached_agent_for=lambda route: world.agent))
    result = asyncio.run(_run_delegated_compact(
        authority,
        SimpleNamespace(route="route"),
        SimpleNamespace(focus_topic=nonce),
        {"target": "sess-cold"},
        None,
        SimpleNamespace(),
        SimpleNamespace(compact_session=session_proc.compact_session),
        prepared={"snapshot": {"target": "sess-cold"}},
    ))
    assert isinstance(result, dict) and result.get("status") == "noop"
    assert not result.get("error")
    summary = result.get("summary") or {}
    assert summary.get("noop") is True
    assert summary.get("compacted") is False
    assert summary.get("headline") == "Compaction did not run."
    assert "before any compaction was sent" in str(summary.get("note") or "")
    assert nonce not in _report_text(world)
    assert _prompt_count(world) == prompts_before and world.spawns() == spawns_before
