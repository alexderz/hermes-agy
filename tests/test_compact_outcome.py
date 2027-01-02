"""Known compact preflight refusal -> definite noop; uncertain failures stay ambiguous."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest

import session_proc

import test_cold_login_isolation as cold
import test_grant_runtime as gr
import test_live_compact_revalidate as lcr
import test_override_clear as oc

_BINDING_KEY = "hermes_agy_acp"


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


def _live_refused_world(monkeypatch, tmp_path: Any, clock: Any, host_identity: Any, name: str) -> tuple[Any, Any, Any]:
    world, dirs, first, history = oc._reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name=name
    )
    proc = lcr._live_proc(world.agent)
    assert proc is not None
    assert gr._release(world, clock)
    return world, proc, history


def test_preflight_refusal_shape_wording_and_lower_level_exceptions(
    monkeypatch, tmp_path: Any, clock: Any, host_identity: Any
) -> None:
    world, proc, history = _live_refused_world(
        monkeypatch, tmp_path, clock, host_identity, "outcome-live-shape"
    )
    nonce = "shape_preflight_nonce_91"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    prompts_before = lcr._prompt_count(world)
    spawns_before = world.spawns()
    outcome = session_proc.compact_session(world.agent, focus_topic=nonce, timeout=4)
    lcr._assert_preflight_refused(outcome)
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
    assert nonce not in lcr._report_text(world)
    assert lcr._prompt_count(world) == prompts_before
    assert world.spawns() == spawns_before
    assert proc.active_turns == 0
    assert session_proc._map_key(world.agent) not in session_proc._ACTIVE_KEYS

    # Lower-level checks keep raising for callers that need the exception.
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc._validate_live_compact_login(world.agent, proc)
    with pytest.raises(session_proc.LoginUnavailable):
        with session_proc._compact_turn(world.agent):
            raise AssertionError("must not enter compact turn")
    assert proc.active_turns == 0

    # Cold preflight also returns definite noop while helpers still raise.
    cold_world, dirs, first, history2 = oc._reserve_only_turn(
        monkeypatch, tmp_path, clock, host_identity, name="outcome-cold-shape"
    )
    session_proc.close_all()
    binding = dict(gr._stored(cold_world))
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc._resolve_login_for_ephemeral(binding)
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc._cold_compact(
            binding, "/compact", cwd=str(cold_world.work), timeout=4, agent=cold_world.agent
        )
    spawns_cold = cold_world.spawns()
    cold_outcome = session_proc.compact_session(cold_world.agent, focus_topic=nonce, timeout=4)
    lcr._assert_preflight_refused(cold_outcome)
    assert cold_world.spawns() == spawns_cold


class _FakeCompactStore:
    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self.configs = {"phys": dict(initial or {})}
        self.patches: list[dict[str, Any]] = []
        self.sessions = self

    def get(self, session_id: str) -> Any:
        current = self.configs.get(session_id)
        if current is None:
            return None
        return SimpleNamespace(model_config=dict(current))

    def patch_model_config(self, session_id: str, patch: dict[str, Any]) -> None:
        current = dict(self.configs.get(session_id) or {})
        for key, value in patch.items():
            if value is None:
                current.pop(key, None)
            else:
                current[key] = value
        self.configs[session_id] = current
        self.patches.append(dict(patch))


def test_gateway_session_mutate_clears_reservation_for_proven_noop(
    monkeypatch, tmp_path: Any, clock: Any, host_identity: Any
) -> None:
    from gateway.session_mutation_compress import _run_delegated_compact
    from persistence.sqlite.authority._mutation_publish import DELEGATED_COMPACT_RESERVATIONS

    world, proc, history = _live_refused_world(
        monkeypatch, tmp_path, clock, host_identity, "outcome-reservation"
    )
    nonce = "reservation_preflight_nonce_92"
    world.write(cold._fake_config(session_id="acp-reserve-1", reply="compacted"))
    store = _FakeCompactStore({DELEGATED_COMPACT_RESERVATIONS: {"other": {"status": "pending"}}})
    authority = SimpleNamespace(runner=SimpleNamespace(_cached_agent_for=lambda route: world.agent))
    spec = SimpleNamespace(compact_session=session_proc.compact_session)
    prepared = {
        "snapshot": {"target": "phys"},
        "request_id": "req-noop-1",
    }
    result = asyncio.run(
        _run_delegated_compact(
            authority,
            SimpleNamespace(route="route"),
            SimpleNamespace(focus_topic=nonce),
            {"target": "phys"},
            None,
            store,
            spec,
            prepared=prepared,
        )
    )
    assert result.get("status") == "noop"
    assert not result.get("error")
    summary = result.get("summary") or {}
    assert summary.get("noop") is True
    assert summary.get("headline") == "Compaction did not run."
    assert "before any compaction was sent" in str(summary.get("note") or "")
    ledger = store.configs["phys"].get(DELEGATED_COMPACT_RESERVATIONS) or {}
    assert "req-noop-1" not in ledger
    assert ledger.get("other") == {"status": "pending"}

    # Same request id is reusable because the proven no-op released it.
    second = asyncio.run(
        _run_delegated_compact(
            authority,
            SimpleNamespace(route="route"),
            SimpleNamespace(focus_topic=nonce),
            {"target": "phys"},
            None,
            store,
            spec,
            prepared=prepared,
        )
    )
    assert second.get("status") == "noop"
    assert not second.get("error")
    assert nonce not in lcr._report_text(world)
    assert proc.active_turns == 0


def test_post_send_login_unavailable_and_unknown_failure_stay_ambiguous(
    monkeypatch, tmp_path: Any, clock: Any, host_identity: Any
) -> None:
    from gateway.session_mutation_compress import _run_delegated_compact
    from persistence.sqlite.authority._mutation_publish import DELEGATED_COMPACT_RESERVATIONS

    # Plugin live path: a LoginUnavailable raised after entering the compact body
    # is re-raised, never turned into noop.
    world, proc, history = _live_refused_world(
        monkeypatch, tmp_path, clock, host_identity, "outcome-post-send"
    )
    # Make preflight pass by applying/keeping grant? Easier use ordinary primary world.
    world2, dirs2 = gr._setup(
        monkeypatch, tmp_path, clock, name="outcome-post-send-ok", exhausted=set()
    )
    world2.write(cold._fake_config(session_id="acp-primary-1", reply="compacted"))
    cold._run(world2, world2.agent, [], "warm", [])
    proc2 = lcr._live_proc(world2.agent)
    assert proc2 is not None

    def boom_prompt(*_args: Any, **_kwargs: Any) -> Any:
        raise session_proc.LoginUnavailable("weekly")

    original_prompt = session_proc.prompt
    monkeypatch.setattr(session_proc, "prompt", boom_prompt)
    with pytest.raises(session_proc.LoginUnavailable):
        session_proc.compact_session(world2.agent, focus_topic="post_send_nonce_93", timeout=4)
    assert proc2.active_turns == 0
    monkeypatch.setattr(session_proc, "prompt", original_prompt)

    # Core gateway: any unexpected exception remains ambiguous and keeps the
    # request reservation, including dedup of the retry.
    calls: list[str] = []

    def unknown_failure(agent: Any, **_kwargs: Any) -> Any:
        calls.append("called")
        raise RuntimeError("transport unknown after send")

    store = _FakeCompactStore()
    authority = SimpleNamespace(runner=SimpleNamespace(_cached_agent_for=lambda route: None))
    spec = SimpleNamespace(compact_session=unknown_failure)
    prepared = {"snapshot": {"target": "phys"}, "request_id": "req-unknown-1"}
    first = asyncio.run(
        _run_delegated_compact(
            authority,
            SimpleNamespace(route="route"),
            SimpleNamespace(focus_topic="unknown"),
            {"target": "phys"},
            None,
            store,
            spec,
            prepared=prepared,
        )
    )
    assert first.get("error") == "delegated_compact_ambiguous"
    assert first.get("summary", {}).get("error") == "delegated_compact_ambiguous"
    assert "may have taken effect" in first.get("summary", {}).get("headline", "")
    ledger = store.configs["phys"].get(DELEGATED_COMPACT_RESERVATIONS) or {}
    assert "req-unknown-1" in ledger
    second = asyncio.run(
        _run_delegated_compact(
            authority,
            SimpleNamespace(route="route"),
            SimpleNamespace(focus_topic="unknown"),
            {"target": "phys"},
            None,
            store,
            spec,
            prepared=prepared,
        )
    )
    assert second.get("error") == "delegated_compact_ambiguous"
    assert calls == ["called"]


def test_automatic_compaction_never_calls_or_falls_back_to_manual_compact() -> None:
    from agent.conversation_compression_delegated import route_delegated_compaction

    called: list[Any] = []

    def compact(*_args: Any, **_kwargs: Any) -> Any:
        called.append(1)
        return {"compacted": True}

    spec = SimpleNamespace(
        compact_session=compact,
        api_mode="auto_probe",
        owns_authoritative_thread=True,
        supports_hermes_compaction=False,
    )
    agent = SimpleNamespace(
        _cached_system_prompt="system",
        context_compressor=None,
        provider="hermes-agy",
        model="gemini-4-neon",
        session_id="sess-auto",
    )
    messages = [{"role": "user", "content": "keep"}]
    attempt = SimpleNamespace(started_at=time.monotonic(), seed=None)
    out_messages, out_system = route_delegated_compaction(
        agent,
        messages,
        "system",
        spec,
        commit_fence=None,
        attempt=attempt,
        approx_tokens=10,
        task_id="task",
        force=False,
        focus_topic=None,
    )
    assert out_messages is messages
    assert out_system == "system"
    assert called == []
