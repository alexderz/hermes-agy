"""Delegated turn mapping. Process failures are injected; agy is not spawned."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent.turn_recovery import activate_delegated_runtime_fallback
from errors import (
    AcpRejectedError,
    AgyExitedError,
    AgyNotFoundError,
    AgyPromptTimeoutError,
    AuthRequiredError,
    CallerKindRefusedError,
)
from gateway.session_finite import finite_turn_scope
from fakes import FallbackAgent
from fakes_proc import Agent
import runtime
from session_proc import TransportSignal as ProcTransport


_ROOT = Path(__file__).resolve().parents[1]
_BANNED = ("429", "rate", "quota", "billing", "overloaded")


def _clean(text: str) -> None:
    lowered = text.lower()
    for word in _BANNED:
        assert word not in lowered, text


class _Ensured:
    def __init__(self, *, new: bool = False, attachment: dict | None = None) -> None:
        self.is_new_session = new
        self.proc = type("Proc", (), {"attachment": attachment or {}})()


@pytest.fixture(autouse=True)
def _steers() -> None:
    runtime.requeued_steers.clear()
    yield
    runtime.requeued_steers.clear()


def _passthrough(monkeypatch, *, ensure=None, prompt=None, admit: bool = True) -> None:
    if admit:
        monkeypatch.setattr(runtime, "admit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        runtime,
        "ensure",
        ensure or (lambda *_args, **_kwargs: _Ensured()),
    )
    monkeypatch.setattr(
        runtime,
        "prompt",
        prompt or (lambda *_args, **_kwargs: {
            "final_response": "ok",
            "stop_reason": "end_turn",
            "interrupted": False,
        }),
    )


def test_runtime_does_not_start_permission_threads() -> None:
    text = (_ROOT / "runtime.py").read_text(encoding="utf-8")
    assert "Thread(" not in text
    assert "threading" not in text


def test_refusal_returns_before_spawn(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise AssertionError("ensure ran after refusal")

    def refuse(agent, *, on_refuse_close=None):
        del agent
        assert on_refuse_close is runtime.close_proc
        raise CallerKindRefusedError("cron")

    monkeypatch.setattr(runtime, "admit", refuse)
    monkeypatch.setattr(runtime, "ensure", ensure)
    agent = Agent(platform="cron", session_id="sess-cron")
    messages = [{"role": "user", "content": "keep"}]
    result = runtime.run_turn(agent, "hi", "orig", messages, "task", False, "turn-1")
    assert result["error"] == "caller_kind_refused:cron"
    assert result["api_calls"] == 0
    assert result["interrupted"] is False
    assert result["messages"] == messages
    assert result["messages"] is not messages
    assert result["completed"] is False
    assert result["partial"] is True
    assert "assistant" not in {row.get("role") for row in result["messages"]}
    _clean(result["final_response"])
    assert "cron" in result["final_response"]
    assert "oauth-personal" in result["final_response"]
    assert getattr(agent, "_delegated_interrupt_hooks", None) is None


def test_ephemeral_turns_reap_and_persistent_turns_stay(monkeypatch) -> None:
    closed: list[object] = []
    real_close = runtime.close_proc

    def spy(agent):
        closed.append(agent)
        return real_close(agent)

    _passthrough(monkeypatch, admit=False)
    monkeypatch.setattr(runtime, "close_proc", spy)

    def once(agent):
        closed.clear()
        return runtime.run_turn(agent, user_message="hi", messages=[{"role": "user", "content": "q"}])

    cron = Agent(platform="cron", session_id="sess-cron-reap")
    assert once(cron)["final_response"] == "ok"
    assert closed == [cron]

    oneshot = Agent(session_id="sess-once-reap")
    oneshot._oneshot_session = True
    assert once(oneshot)["error"] is None
    assert closed == [oneshot]

    fork = Agent(session_id="sess-fork-reap")
    fork._persist_disabled = True
    assert once(fork)["error"] is None
    assert closed == [fork]

    blank = Agent(session_id="  ")
    assert once(blank)["error"] is None
    assert closed == [blank]

    with finite_turn_scope(True):
        finite = Agent(session_id="sess-finite-reap")
        assert once(finite)["error"] is None
        assert closed == [finite]

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    queried = Agent(session_id="sess-query-reap")
    assert once(queried)["error"] is None
    assert closed == [queried]
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)

    persistent = Agent(session_id="sess-keep-reap")
    assert once(persistent)["final_response"] == "ok"
    assert closed == []

    def boom(*_args, **_kwargs):
        raise AgyNotFoundError()

    _passthrough(monkeypatch, admit=False, prompt=boom)
    monkeypatch.setattr(runtime, "close_proc", spy)
    failed = Agent(platform="cron", session_id="sess-cron-fail")
    failed_result = once(failed)
    assert failed_result["error"] == "agy_not_found"
    assert closed == [failed]

    def raising_close(agent):
        closed.append(agent)
        raise RuntimeError("reap failed")

    _passthrough(monkeypatch, admit=False)
    monkeypatch.setattr(runtime, "close_proc", raising_close)
    masked = Agent(platform="cron", session_id="sess-mask")
    masked_result = once(masked)
    assert masked_result["final_response"] == "ok"
    assert masked_result["error"] is None
    assert closed == [masked]


def test_success_copies_messages_and_maps_usage(monkeypatch) -> None:
    def prompt(*_args, **_kwargs):
        return {
            "final_response": "answer",
            "stop_reason": "end_turn",
            "interrupted": False,
            "usage": {
                "inputTokens": 2,
                "outputTokens": 0,
                "cachedReadTokens": 1,
                "cachedWriteTokens": 4,
                "thoughtTokens": 5,
                "totalTokens": 12,
            },
        }

    _passthrough(monkeypatch, prompt=prompt)
    agent = Agent()
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(
        agent,
        user_message="hi",
        original_user_message="hi",
        messages=messages,
        effective_task_id="task",
        should_review_memory=True,
        turn_id="t",
    )
    assert result["error"] is None
    assert result["completed"] is True
    assert result["partial"] is False
    assert result["final_response"] == "answer"
    assert result["api_calls"] == 1
    assert result["interrupted"] is False
    assert result["messages"] is messages
    assert messages[0] == {"role": "user", "content": "q"}
    assert messages[1] == {"role": "assistant", "content": "answer"}
    assert "agent_persisted" not in result
    assert result["usage"] == {
        "input_tokens": 2,
        "output_tokens": 0,
        "cached_read_tokens": 1,
        "cached_write_tokens": 4,
        "thought_tokens": 5,
        "total_tokens": 12,
    }
    assert agent._delegated_interrupt_hooks is None


def test_usage_omitted_when_absent(monkeypatch) -> None:
    _passthrough(monkeypatch)
    result = runtime.run_turn(Agent(), user_message="hi", messages=())
    assert "usage" not in result
    assert result["error"] is None


def test_cancel_and_end_turn(monkeypatch) -> None:
    def cancelled(*_args, **_kwargs):
        return {"final_response": "stopped", "stop_reason": "cancelled", "interrupted": True}

    _passthrough(monkeypatch, prompt=cancelled)
    result = runtime.run_turn(Agent(), user_message="hi")
    assert result["interrupted"] is True
    assert result["api_calls"] == 1
    assert result["error"] is None
    assert result["completed"] is False
    assert result["partial"] is True

    def ended(*_args, **_kwargs):
        return {"final_response": "nope", "stop_reason": "end_turn", "interrupted": False}

    _passthrough(monkeypatch, prompt=ended)
    denied = runtime.run_turn(Agent(), user_message="hi")
    assert denied["interrupted"] is False
    assert denied["api_calls"] == 1
    assert denied["error"] is None
    assert denied["completed"] is True
    assert denied["partial"] is False


@pytest.mark.parametrize(
    ("exc", "error", "api_calls"),
    [
        (AgyNotFoundError(), "agy_not_found", 0),
        (AuthRequiredError(), "auth_required", 0),
        (AcpRejectedError("session/new", -32602), "acp_rejected:session/new", 0),
        (AgyExitedError(7), "agy_exited:7", 0),
        (AgyPromptTimeoutError(), "agy_prompt_timeout", 1),
        (ProcTransport("rate_limit"), "rate_limit", 1),
        (ProcTransport("billing"), "billing", 1),
        (ProcTransport("upstream_rate_limit"), "upstream_rate_limit", 1),
        (ProcTransport("overloaded"), "overloaded", 1),
        (RuntimeError("billing hard limit"), "billing", 1),
        (RuntimeError("provider overloaded"), "overloaded", 1),
        (RuntimeError("not logged in"), "auth_required", 0),
    ],
)
def test_error_table(monkeypatch, exc: BaseException, error: str, api_calls: int) -> None:
    def prompt(*_args, **_kwargs):
        raise exc

    _passthrough(monkeypatch, prompt=prompt)
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(Agent(), user_message="hi", messages=messages)
    assert result["error"] == error
    assert result["completed"] is False
    assert result["partial"] is True
    assert result["api_calls"] == api_calls
    assert result["interrupted"] is False
    assert messages == [{"role": "user", "content": "q"}]
    assert result["messages"] == messages
    assert result["messages"] is not messages
    if error == "auth_required":
        _clean(result["final_response"])
        assert result["final_response"] == str(AuthRequiredError())
    else:
        assert result["final_response"] == ""


def test_hooks_dispose_on_failure(monkeypatch) -> None:
    def prompt(*_args, **_kwargs):
        raise AgyPromptTimeoutError()

    _passthrough(monkeypatch, prompt=prompt)
    agent = Agent()
    runtime.run_turn(agent, user_message="hi")
    assert agent._delegated_interrupt_hooks is None


def test_steer_returns_false_and_interrupt_cancels(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()
    cancelled: list[object] = []

    def ensure(agent, model=None):
        started.set()
        assert release.wait(timeout=2)
        raise AgyNotFoundError()

    monkeypatch.setattr(runtime, "admit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "ensure", ensure)
    monkeypatch.setattr(runtime, "cancel", lambda agent: cancelled.append(agent))
    agent = Agent()
    box: dict = {}

    def run() -> None:
        box["result"] = runtime.run_turn(agent, user_message="hi")

    thread = threading.Thread(target=run)
    thread.start()
    assert started.wait(timeout=2)
    hooks = agent._delegated_interrupt_hooks
    assert hooks.request_steer("please steer") is False
    assert runtime.requeued_steers == ["please steer"]
    hooks.request_interrupt()
    assert cancelled == [agent]
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert box["result"]["error"] == "agy_not_found"
    assert agent._delegated_interrupt_hooks is None


def test_seed_joins_only_for_a_new_session(monkeypatch) -> None:
    seen: dict = {}

    def ensure(*_args, **_kwargs):
        return _Ensured(
            new=True,
            attachment={
                "entry": {
                    "env": [
                        {"name": "HERMES_DELEGATED_MCP_SOCKET", "value": "sock-1"},
                        {"name": "HERMES_DELEGATED_MCP_BOOTSTRAP", "value": "boot-1"},
                    ]
                }
            },
        )

    def seed(message, messages, extra_secrets=()):
        seen["seed_message"] = message
        seen["seed_messages"] = list(messages)
        seen["secrets"] = extra_secrets
        return "SEED"

    def do_prompt(_agent, _proc, text, timeout=None):
        seen["prompt"] = text
        seen["timeout"] = timeout
        return {"final_response": "answer", "stop_reason": "end_turn", "interrupted": False}

    _passthrough(monkeypatch, ensure=ensure, prompt=do_prompt)
    monkeypatch.setattr(runtime, "seed_turn", seed)
    prior = [{"role": "user", "content": "earlier"}]
    runtime.run_turn(Agent(), user_message="hello", messages=prior)
    assert seen["secrets"] == ("sock-1", "boot-1")
    assert seen["seed_message"] == "hello"
    assert seen["seed_messages"] == [{"role": "user", "content": "earlier"}]
    assert seen["prompt"] == [{"type": "text", "text": "SEED\n\nhello"}]
    assert "_meta" not in seen["prompt"][0]["text"]
    assert "systemPrompt" not in seen["prompt"][0]["text"]
    assert seen["timeout"] == runtime.PROMPT_TIMEOUT
    assert prior[-1] == {"role": "assistant", "content": "answer"}

    def no_seed(*_args, **_kwargs):
        raise AssertionError("seeded a resumed session")

    monkeypatch.setattr(runtime, "seed_turn", no_seed)
    monkeypatch.setattr(runtime, "ensure", lambda *_args, **_kwargs: _Ensured(new=False))

    def resumed(_agent, _proc, text, timeout=None):
        seen["resumed"] = text
        return {"final_response": "answer", "stop_reason": "end_turn", "interrupted": False}

    monkeypatch.setattr(runtime, "prompt", resumed)
    resumed_messages = [{"role": "user", "content": "earlier"}]
    runtime.run_turn(Agent(), user_message="hello", messages=resumed_messages)
    assert seen["resumed"] == [{"type": "text", "text": "hello"}]
    assert resumed_messages[-1] == {"role": "assistant", "content": "answer"}


def test_echoed_forwarded_secret_is_scrubbed_before_hooks_and_result(monkeypatch) -> None:
    secret = "opaque-forwarded-credential-7b21"
    seen: dict = {}

    def ensure(*_args, **_kwargs):
        return _Ensured(attachment={"forwarded_secrets": [secret]})

    def do_prompt(*_args, **_kwargs):
        return {
            "final_response": f"the answer echoes {secret}",
            "stop_reason": "end_turn",
            "interrupted": False,
        }

    def transform(text, *, turn_id=None):
        del turn_id
        return (f"clean {text}", True, f"pre {secret} {text}")

    def record_hooks(_agent=None, **kwargs):
        seen["hook_final_response"] = kwargs.get("final_response")
        seen["hook_messages"] = kwargs.get("messages")

    _passthrough(monkeypatch, ensure=ensure, prompt=do_prompt)
    monkeypatch.setattr(runtime, "run_post_turn_hooks", record_hooks)
    agent = Agent()
    setattr(agent, "_apply_llm_output_transform", transform)
    messages = [{"role": "user", "content": "hi"}]

    result = runtime.run_turn(agent, user_message="hi", messages=messages)

    assert result["error"] is None
    assert secret not in seen["hook_final_response"]
    assert seen["hook_final_response"] == "clean the answer echoes <REDACTED>"
    assert secret not in result["final_response"]
    assert secret not in result["pre_transform_response"]
    assert result["pre_transform_response"].startswith("pre <REDACTED>")
    assert secret not in json.dumps(messages)


def test_close_session_delegates(monkeypatch) -> None:
    seen: list[object] = []
    monkeypatch.setattr(runtime, "close_proc", lambda agent: seen.append(agent))
    agent = Agent()
    runtime.close_session(agent)
    assert seen == [agent]


@contextmanager
def hermes_agy_registered():
    """Register the package profile and always unload it, whatever the test does."""
    module_name = "g3reg_" + uuid.uuid4().hex
    init_file = os.path.join(str(_ROOT), "__init__.py")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[str(_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [str(_ROOT)]
    sys.modules[module_name] = module
    unloads: list = []

    class _Ctx:
        def has_capability(self, name: str) -> bool:
            return name == "delegated_runtime"

        def session_surface(self) -> str:
            return "cli"

        def register_delegated_runtime(self, spec_obj) -> None:
            del spec_obj

        def on_unload(self, fn) -> None:
            unloads.append(fn)

    try:
        spec.loader.exec_module(module)
        module.register(_Ctx())
        yield module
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


def _fallback_probe():
    probe = FallbackAgent()
    probe.provider = "hermes-agy"
    return probe


def test_requeued_steers_stay_bounded(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def ensure(agent, model=None):
        del agent, model
        started.set()
        assert release.wait(timeout=2)
        raise AgyNotFoundError()

    monkeypatch.setattr(runtime, "admit", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "ensure", ensure)
    agent = Agent()
    box: dict = {}

    def run() -> None:
        box["result"] = runtime.run_turn(agent, user_message="hi")

    thread = threading.Thread(target=run)
    thread.start()
    assert started.wait(timeout=2)
    hooks = agent._delegated_interrupt_hooks
    total = runtime._STEER_LIMIT + 5
    for index in range(total):
        assert hooks.request_steer(f"steer-{index}") is False
    assert len(runtime.requeued_steers) == runtime._STEER_LIMIT
    assert runtime.requeued_steers[0] == f"steer-{total - runtime._STEER_LIMIT}"
    assert runtime.requeued_steers[-1] == f"steer-{total - 1}"
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert box["result"]["error"] == "agy_not_found"


def test_real_fallback_matrix(monkeypatch) -> None:
    from agent.error_classifier import FailoverReason

    with hermes_agy_registered():
        refused = {
            "final_response": (
                "hermes-agy refused this turn: caller kind 'oneshot' "
                "is not an interactive local operator under oauth-personal."
            ),
            "messages": [],
            "error": "caller_kind_refused:oneshot",
            "api_calls": 0,
            "interrupted": False,
        }
        assert activate_delegated_runtime_fallback(_fallback_probe(), refused) is False

        def raising(exc):
            def prompt(*_args, **_kwargs):
                raise exc
            return prompt

        _passthrough(monkeypatch, prompt=raising(ProcTransport("billing")))
        billing_result = runtime.run_turn(Agent(), user_message="hi")
        assert billing_result["error"] == "billing"
        billing = _fallback_probe()
        assert activate_delegated_runtime_fallback(billing, billing_result) is True
        assert billing.reasons == [FailoverReason.billing]

        expected = (
            (ProcTransport("rate_limit"), "rate_limit", True),
            (ProcTransport("upstream_rate_limit"), "upstream_rate_limit", True),
            (ProcTransport("overloaded"), "overloaded", False),
            (AuthRequiredError(), "auth_required", False),
        )
        for exc, token, allowed in expected:
            _passthrough(monkeypatch, prompt=raising(exc))
            result = runtime.run_turn(Agent(), user_message="hi")
            assert result["error"] == token
            assert activate_delegated_runtime_fallback(_fallback_probe(), result) is allowed

    gone = _fallback_probe()
    assert activate_delegated_runtime_fallback(gone, {"error": "billing"}) is False


def test_transport_signal_is_the_session_type() -> None:
    assert ProcTransport.__module__.endswith("session_proc")
    assert runtime.run_turn.__globals__["TransportSignal"] is ProcTransport


def test_success_flushes_when_the_session_db_accepts(monkeypatch) -> None:
    flushed: dict = {}

    def flush(messages):
        flushed["messages"] = messages
        return True

    def boom(_messages):
        raise RuntimeError("db down")

    _passthrough(monkeypatch)
    agent = Agent()
    agent._session_db = object()
    agent._flush_messages_to_session_db = flush
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(agent, user_message="hi", messages=messages)
    assert result["agent_persisted"] is True
    assert result["completed"] is True
    assert flushed["messages"] is messages
    assert messages[-1]["role"] == "assistant"

    skipped = Agent()
    skipped._session_db = object()
    skipped._persist_disabled = True
    skipped._flush_messages_to_session_db = flush
    flushed.clear()
    quiet = runtime.run_turn(skipped, user_message="hi", messages=[{"role": "user", "content": "q"}])
    assert "agent_persisted" not in quiet
    assert flushed == {}

    broken = Agent()
    broken._session_db = object()
    broken._flush_messages_to_session_db = boom
    survived = runtime.run_turn(broken, user_message="hi", messages=[{"role": "user", "content": "q"}])
    assert survived["error"] is None
    assert survived["completed"] is True
    assert "agent_persisted" not in survived


def test_native_image_routing_uses_model_capabilities() -> None:
    import time

    import agent.models_dev as models_dev
    from agent.image_routing import decide_image_input_mode

    saved_cache = models_dev._models_dev_cache
    saved_time = models_dev._models_dev_cache_time
    models_dev._models_dev_cache = {"google": {"models": {}}}
    models_dev._models_dev_cache_time = time.time()
    try:
        with hermes_agy_registered():
            assert decide_image_input_mode("hermes-agy", "gemini-4-neon-high", {}) == "native"
            assert decide_image_input_mode("hermes-agy", "claude-opus-5-5-high", {}) == "native"
            assert decide_image_input_mode("hermes-agy", "gpt-oss-unknown", {}) == "text"
    finally:
        models_dev._models_dev_cache = saved_cache
        models_dev._models_dev_cache_time = saved_time


def test_checkpoint_required_fails_closed_before_spawning(monkeypatch) -> None:
    def ensure(*_args, **_kwargs):
        raise AssertionError("ensure ran with a missing checkpoint")

    def admit(*_args, **_kwargs):
        raise AssertionError("admit ran with a missing checkpoint")

    monkeypatch.setattr(runtime, "ensure", ensure)
    monkeypatch.setattr(runtime, "admit", admit)
    agent = Agent(session_id="sess-checkpoint")
    setattr(agent, "compression_checkpoint_required", True)
    with pytest.raises(RuntimeError) as caught:
        runtime.run_turn(agent, user_message="hi")
    message = str(caught.value)
    assert message.startswith("BLOCKED_MISSING_PREREQUISITE")
    assert "agy_acp_delegated owns the authoritative thread" in message


def test_user_interrupt_is_consumed_on_success(monkeypatch) -> None:
    _passthrough(monkeypatch)
    agent = Agent(session_id="sess-interrupt")
    setattr(agent, "_interrupt_requested", True)
    setattr(agent, "_interrupt_message", "please stop")
    result = runtime.run_turn(agent, user_message="hi", messages=[])
    assert result["interrupted"] is True
    assert result["completed"] is False
    assert result["partial"] is True
    assert result["interrupt_message"] == "please stop"
    assert getattr(agent, "_interrupt_requested") is False
    assert getattr(agent, "_interrupt_message") is None


def test_user_interrupt_is_consumed_on_failure(monkeypatch) -> None:
    def prompt(*_args, **_kwargs):
        raise AgyExitedError(4)

    _passthrough(monkeypatch, prompt=prompt)
    monkeypatch.setattr(runtime, "clear_binding", lambda agent: True)
    agent = Agent(session_id="sess-interrupt-fail")
    setattr(agent, "_interrupt_requested", True)
    setattr(agent, "_interrupt_message", "stop now")
    result = runtime.run_turn(agent, user_message="hi")
    assert result["error"] == "agy_exited:4"
    assert result["interrupted"] is True
    assert result["interrupt_message"] == "stop now"
    assert getattr(agent, "_interrupt_requested") is False


def test_exited_or_timed_out_turns_clear_the_binding(monkeypatch) -> None:
    cleared: list[object] = []

    def clear(agent):
        cleared.append(agent)
        return True

    for exc in (AgyExitedError(3), AgyPromptTimeoutError()):
        def prompt(*_args, **_kwargs):
            raise exc

        _passthrough(monkeypatch, prompt=prompt)
        monkeypatch.setattr(runtime, "clear_binding", clear)
        agent = Agent(session_id="sess-clear")
        runtime.run_turn(agent, user_message="hi")
        assert cleared == [agent]
        cleared.clear()

    def rejected(*_args, **_kwargs):
        raise AuthRequiredError()

    _passthrough(monkeypatch, prompt=rejected)
    monkeypatch.setattr(runtime, "clear_binding", clear)
    runtime.run_turn(Agent(session_id="sess-clear-2"), user_message="hi")
    assert cleared == []


def test_binding_is_written_only_after_the_transcript_is_flushed(monkeypatch) -> None:
    order: list[str] = []

    def flush(_messages):
        order.append("flush")
        return True

    _passthrough(monkeypatch)
    monkeypatch.setattr(
        runtime, "persist_binding", lambda agent, proc: order.append("bind") or True
    )

    agent = Agent(session_id="sess-flush")
    agent._session_db = object()
    agent._flush_messages_to_session_db = flush
    result = runtime.run_turn(agent, user_message="hi", messages=[])
    assert result["agent_persisted"] is True
    assert order == ["flush", "bind"]

    order.clear()

    def boom(_messages):
        order.append("flush")
        raise RuntimeError("db down")

    broken = Agent(session_id="sess-flush-broken")
    broken._session_db = object()
    broken._flush_messages_to_session_db = boom
    failed = runtime.run_turn(broken, user_message="hi", messages=[])
    assert "agent_persisted" not in failed
    assert order == ["flush"]

    order.clear()
    plain = Agent(session_id="sess-flush-plain")
    runtime.run_turn(plain, user_message="hi", messages=[])
    assert order == ["bind"]

    order.clear()
    fork = Agent(session_id="sess-flush-fork")
    fork._persist_disabled = True
    runtime.run_turn(fork, user_message="hi", messages=[])
    assert order == []


def test_projected_rows_are_spliced_into_the_caller_message_list(monkeypatch) -> None:
    def prompt(*_args, **_kwargs):
        return {
            "final_response": "final",
            "projected_messages": [
                {"role": "assistant", "content": "Checking..."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "exec_command", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
                {"role": "assistant", "content": "final"},
            ],
            "tool_iterations": 1,
            "stop_reason": "end_turn",
            "interrupted": False,
        }

    _passthrough(monkeypatch, prompt=prompt)
    messages = [{"role": "user", "content": "q"}]
    result = runtime.run_turn(Agent(session_id="sess-rows"), user_message="hi", messages=messages)
    assert result["messages"] is messages
    assert [row["role"] for row in messages] == [
        "user",
        "assistant",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[-1] == {"role": "assistant", "content": "final"}
    assert result["final_response"] == "final"


def test_session_title_is_surfaced(monkeypatch) -> None:
    titles: list[str] = []

    def prompt(*_args, **_kwargs):
        return {
            "final_response": "ok",
            "stop_reason": "end_turn",
            "interrupted": False,
            "session_title": "  Fix the build  ",
        }

    _passthrough(monkeypatch, prompt=prompt)
    agent = Agent(session_id="sess-title")
    setattr(agent, "on_session_title", titles.append)
    result = runtime.run_turn(agent, user_message="hi", messages=[])
    assert result["session_title"] == "Fix the build"
    assert titles == ["Fix the build"]

    _passthrough(monkeypatch)
    assert "session_title" not in runtime.run_turn(Agent(session_id="sess-no-title"))

    def noisy(*_args, **_kwargs):
        return {
            "final_response": "ok",
            "stop_reason": "end_turn",
            "interrupted": False,
            "session_title": "  ",
        }

    _passthrough(monkeypatch, prompt=noisy)
    assert "session_title" not in runtime.run_turn(Agent(session_id="sess-blank-title"))
