"""Viewer-prompt idle pause: open prompts must not trip the idle timeout."""

from __future__ import annotations

import importlib.util
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from errors import AgyPromptTimeoutError
from fakes_proc import boot
from providers import unregister_provider
import session_proc
from session_config import HERMES_TOOL_GUIDANCE


_ROOT = Path(__file__).resolve().parents[1]


def _agent(session_id: str):
    return type("ViewerAgent", (), {"session_id": session_id})()


def _turn_proc() -> session_proc.Proc:
    return session_proc.Proc(popen=type("Live", (), {"poll": lambda self: None})(), client=None, cwd="/tmp", dirs_fingerprint="fp")


@pytest.fixture(autouse=True)
def _clear_viewer_prompts():
    session_proc.clear_viewer_prompts()
    yield
    session_proc.clear_viewer_prompts()


def test_tool_guidance_mentions_nonblocking_questions_and_masked_secrets() -> None:
    assert "session_question_register" in HERMES_TOOL_GUIDANCE
    assert "non-blocking" in HERMES_TOOL_GUIDANCE
    assert "secret_capture" in HERMES_TOOL_GUIDANCE
    assert "plain chat" in HERMES_TOOL_GUIDANCE
    assert "run_command" in HERMES_TOOL_GUIDANCE


def test_overlapping_prompt_ids_stay_open_until_all_settle() -> None:
    session_proc.note_viewer_prompt_opened("sess-a", "p1", "secret")
    session_proc.note_viewer_prompt_opened("sess-a", "p2", "clarify")
    assert session_proc.has_open_viewer_prompt("sess-a") is True
    session_proc.note_viewer_prompt_settled("sess-a", "p1")
    assert session_proc.has_open_viewer_prompt("sess-a") is True
    session_proc.note_viewer_prompt_settled("sess-a", "missing")
    session_proc.note_viewer_prompt_settled("other", "p1")
    assert session_proc.has_open_viewer_prompt("sess-a") is True
    session_proc.note_viewer_prompt_settled("sess-a", "p2")
    assert session_proc.has_open_viewer_prompt("sess-a") is False


def test_close_all_clears_tracked_viewer_prompts() -> None:
    session_proc.note_viewer_prompt_opened("sess-a", "p1", "secret")
    session_proc.note_viewer_prompt_opened("sess-b", "p2", "approval")
    session_proc.close_all()
    assert session_proc.has_open_viewer_prompt("sess-a") is False
    assert session_proc.has_open_viewer_prompt("sess-b") is False


def test_tracked_prompt_ids_are_capped_per_session() -> None:
    for index in range(40):
        session_proc.note_viewer_prompt_opened("sess-cap", f"p{index}", "secret")
    assert session_proc.has_open_viewer_prompt("sess-cap") is True
    with session_proc._GUARD:
        assert len(session_proc._VIEWER_PROMPTS["sess-cap"]) == session_proc._MAX_VIEWER_PROMPTS
        assert session_proc._VIEWER_PROMPT_OVERFLOW["sess-cap"] == 8
    # Settling one tracked id frees a slot; overflow ids stay open.
    session_proc.note_viewer_prompt_settled("sess-cap", "p0")
    assert session_proc.has_open_viewer_prompt("sess-cap") is True
    for index in range(1, 40):
        session_proc.note_viewer_prompt_settled("sess-cap", f"p{index}")
    assert session_proc.has_open_viewer_prompt("sess-cap") is False


def test_overflow_prompt_stays_open_until_every_id_settles() -> None:
    sid = "sess-overflow"
    for index in range(33):
        session_proc.note_viewer_prompt_opened(sid, f"p{index}", "secret")
    with session_proc._GUARD:
        assert len(session_proc._VIEWER_PROMPTS[sid]) == 32
        assert session_proc._VIEWER_PROMPT_OVERFLOW[sid] == 1
    before = session_proc.viewer_prompt_state(sid)[1]
    session_proc.note_viewer_prompt_opened(sid, "p0", "secret")
    with session_proc._GUARD:
        assert session_proc._VIEWER_PROMPT_OVERFLOW[sid] == 1
    assert session_proc.viewer_prompt_state(sid)[1] == before
    for index in range(32):
        session_proc.note_viewer_prompt_settled(sid, f"p{index}")
    assert session_proc.has_open_viewer_prompt(sid) is True
    session_proc.note_viewer_prompt_settled(sid, "p32")
    assert session_proc.has_open_viewer_prompt(sid) is False
    session_proc.note_viewer_prompt_settled(sid, "missing")
    assert session_proc.has_open_viewer_prompt(sid) is False

    session_proc.clear_viewer_prompts(sid)
    for index in range(33):
        session_proc.note_viewer_prompt_opened(sid, f"q{index}", "clarify")
    session_proc.note_viewer_prompt_settled(sid, "q32")
    for index in range(31):
        session_proc.note_viewer_prompt_settled(sid, f"q{index}")
    assert session_proc.has_open_viewer_prompt(sid) is True
    session_proc.note_viewer_prompt_settled(sid, "q31")
    assert session_proc.has_open_viewer_prompt(sid) is False


def test_close_all_drops_overflow_epoch_and_drain_refs() -> None:
    session_proc.note_viewer_prompt_opened("sess-a", "p1", "secret")
    for index in range(33):
        session_proc.note_viewer_prompt_opened("sess-over", f"p{index}", "secret")
    generation = session_proc._enter_active_drain("sess-a")
    session_proc.close_all()
    assert session_proc.has_open_viewer_prompt("sess-a") is False
    assert session_proc.has_open_viewer_prompt("sess-over") is False
    with session_proc._GUARD:
        assert session_proc._VIEWER_PROMPT_OVERFLOW == {}
        assert session_proc._VIEWER_PROMPT_EPOCH == {}
        assert session_proc._ACTIVE_DRAIN_SESSIONS == {}
    session_proc._leave_active_drain("sess-a", generation)
    with session_proc._GUARD:
        assert "sess-a" not in session_proc._ACTIVE_DRAIN_SESSIONS


def test_session_cap_spares_active_drain_and_live_proc() -> None:
    live_id = "sess-live-drain"
    proc_id = "sess-live-proc"
    agent = _agent(live_id)
    session_proc.note_viewer_prompt_opened("sess-inactive-old", "p-old", "secret")
    session_proc.note_viewer_prompt_opened(live_id, "p-live", "secret")
    session_proc.note_viewer_prompt_opened(proc_id, "p-proc", "approval")
    proc = _turn_proc()
    proc.hermes_session_id = proc_id
    key = session_proc._map_key(_agent(proc_id))
    session_proc._procs_put(key, proc)
    turn_queue: queue.Queue = queue.Queue()
    outcome: dict = {}

    def _run() -> None:
        try:
            outcome["result"] = session_proc._drain_turn(  # pyright: ignore[reportArgumentType]
                agent, _turn_proc(), None, turn_queue, 0.2, max_timeout=3.0
            )
        except Exception as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    deadline = time.monotonic() + 2.0
    registered = False
    while time.monotonic() < deadline:
        with session_proc._GUARD:
            registered = session_proc._ACTIVE_DRAIN_SESSIONS.get(live_id, 0) > 0
        if registered:
            break
        time.sleep(0.01)
    try:
        assert registered, outcome
        filler_ids = [f"sess-filler-{index}" for index in range(129)]
        for sid in filler_ids:
            session_proc.note_viewer_prompt_opened(sid, "p", "secret")
        overflow_id = "sess-overflow-open"
        for index in range(33):
            session_proc.note_viewer_prompt_opened(overflow_id, f"o{index}", "secret")
        assert session_proc.has_open_viewer_prompt(live_id) is True
        assert session_proc.has_open_viewer_prompt(proc_id) is True
        assert session_proc.has_open_viewer_prompt("sess-inactive-old") is True
        assert session_proc.has_open_viewer_prompt(overflow_id) is True
        for sid in filler_ids:
            state = session_proc.viewer_prompt_state(sid)
            assert state != (False, 0)
            assert state[0] is True
        overflow_state = session_proc.viewer_prompt_state(overflow_id)
        assert overflow_state != (False, 0)
        assert overflow_state[0] is True
        with session_proc._GUARD:
            assert len(session_proc._VIEWER_PROMPTS) > session_proc._MAX_VIEWER_SESSIONS
            assert live_id in session_proc._VIEWER_PROMPTS
            assert proc_id in session_proc._VIEWER_PROMPTS
            assert "sess-inactive-old" in session_proc._VIEWER_PROMPTS
            assert overflow_id in session_proc._VIEWER_PROMPTS
            assert session_proc._VIEWER_PROMPT_OVERFLOW.get(overflow_id, 0) > 0
        for sid in filler_ids:
            session_proc.note_viewer_prompt_settled(sid, "p")
        session_proc.note_viewer_prompt_settled("sess-inactive-old", "p-old")
        for index in range(33):
            session_proc.note_viewer_prompt_settled(overflow_id, f"o{index}")
        with session_proc._GUARD:
            assert len(session_proc._VIEWER_PROMPT_EPOCH) <= session_proc._MAX_VIEWER_SESSIONS
            assert live_id in session_proc._VIEWER_PROMPTS
            assert proc_id in session_proc._VIEWER_PROMPTS
        session_proc.note_viewer_prompt_settled(live_id, "p-live")
        turn_queue.put(("done", {"stopReason": "end_turn"}))
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert outcome.get("error") is None
        assert outcome["result"]["stop_reason"] == "end_turn"
    finally:
        session_proc._procs_pop(key)
        if worker.is_alive():
            session_proc.note_viewer_prompt_settled(live_id, "p-live")
            turn_queue.put(("done", {"stopReason": "end_turn"}))
            worker.join(timeout=2.0)


def test_close_session_evicts_settled_epochs_after_child_protection_drops() -> None:
    """Closing the last child must cap settled epochs without a new prompt event.

    While each session has a mapped child, settling its prompt cannot evict the
    epoch. Retiring every child through ``close_session`` is the event that
    drops that protection.
    """
    count = 201
    agents = []
    procs = []
    try:
        for index in range(count):
            sid = f"sess-retired-{index}"
            agent = _agent(sid)
            proc = _turn_proc()
            proc.hermes_session_id = sid
            session_proc._procs_put(session_proc._map_key(agent), proc)
            agents.append(agent)
            procs.append(proc)
            session_proc.note_viewer_prompt_opened(sid, "p", "secret")
            session_proc.note_viewer_prompt_settled(sid, "p")
        with session_proc._GUARD:
            assert len(session_proc._PROCS) >= 200
            assert session_proc._VIEWER_PROMPTS == {}
            assert session_proc._VIEWER_PROMPT_OVERFLOW == {}
            assert session_proc._ACTIVE_DRAIN_SESSIONS == {}
            assert len(session_proc._VIEWER_PROMPT_EPOCH) >= 200
        for agent, proc in zip(agents, procs):
            session_proc.close_session(agent, proc=proc)
        with session_proc._GUARD:
            assert session_proc._PROCS == {}
            assert session_proc._ACTIVE_DRAIN_SESSIONS == {}
            assert session_proc._VIEWER_PROMPTS == {}
            assert len(session_proc._VIEWER_PROMPT_EPOCH) <= session_proc._MAX_VIEWER_SESSIONS
    finally:
        for agent, proc in zip(agents, procs):
            key = session_proc._map_key(agent)
            session_proc._procs_discard(key, proc)
            with session_proc._GUARD:
                session_proc._DETACHED_PROCS.discard(proc)
        session_proc.clear_viewer_prompts()


class _SettleInsideGet(queue.Queue):
    """Open and settle one prompt inside the first ``get``, before it returns."""

    def __init__(self, session_id: str, hold_s: float, *, deliver_done: bool) -> None:
        super().__init__()
        self.session_id = session_id
        self.hold_s = hold_s
        self.deliver_done = deliver_done
        self.calls = 0
        self.first_timeout: float | None = None
        self.settled_inside_get = False

    def get(self, block: bool = True, timeout: float | None = None):
        self.calls += 1
        if self.calls == 1:
            self.first_timeout = None if timeout is None else float(timeout)
            session_proc.note_viewer_prompt_opened(self.session_id, "gap-1", "secret")
            session_proc.note_viewer_prompt_settled(self.session_id, "gap-1")
            self.settled_inside_get = session_proc.has_open_viewer_prompt(self.session_id) is False
            time.sleep(self.hold_s)
            raise queue.Empty
        if self.deliver_done:
            return ("done", {"stopReason": "end_turn"})
        return super().get(block=block, timeout=timeout)


def test_open_and_settle_inside_one_wait_grants_fresh_idle_window() -> None:
    idle = 0.30
    hold_s = 0.50
    agent = _agent("sess-gap-done")
    turn_queue = _SettleInsideGet("sess-gap-done", hold_s, deliver_done=True)
    started = time.monotonic()
    result = session_proc._drain_turn(  # pyright: ignore[reportArgumentType]
        agent, _turn_proc(), None, turn_queue, idle, max_timeout=2.5
    )
    elapsed = time.monotonic() - started
    assert turn_queue.settled_inside_get is True
    assert turn_queue.first_timeout is not None
    assert turn_queue.first_timeout < idle
    assert turn_queue.calls >= 2
    assert elapsed >= hold_s - 0.05
    assert elapsed < 1.5
    assert result["stop_reason"] == "end_turn"
    assert result["interrupted"] is False
    assert session_proc.has_open_viewer_prompt("sess-gap-done") is False


def test_fresh_window_after_hidden_settle_still_expires() -> None:
    idle = 0.30
    hold_s = 0.50
    agent = _agent("sess-gap-expire")
    turn_queue = _SettleInsideGet("sess-gap-expire", hold_s, deliver_done=False)
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError) as raised:
        session_proc._drain_turn(  # pyright: ignore[reportArgumentType]
            agent, _turn_proc(), None, turn_queue, idle, max_timeout=3.0
        )
    elapsed = time.monotonic() - started
    assert turn_queue.settled_inside_get is True
    assert turn_queue.first_timeout is not None
    assert turn_queue.first_timeout < idle
    assert raised.value.hit_hard is False
    assert elapsed >= hold_s + idle - 0.08
    assert elapsed < 2.0
    assert session_proc.has_open_viewer_prompt("sess-gap-expire") is False


def test_open_and_settle_between_second_sample_and_expiry_does_not_reuse_stale_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open-and-settle after the second idle sample must not reach Queue.get.

    The prompt changes after ``_sync_viewer_idle`` has already sampled and
    before ``_expired`` runs, while ``remaining`` is already nonpositive.
    A refresh inside ``_expired`` has to restart the loop. Reusing that
    ``remaining`` makes ``queue.Queue.get`` raise ``ValueError``.
    """
    sid = "sess-gap-before-expiry"
    idle = 0.40
    agent = _agent(sid)
    turn_queue: queue.Queue = queue.Queue()
    released = threading.Event()

    def _deliver() -> None:
        if not released.wait(timeout=2.0):
            return
        turn_queue.put(("done", {"stopReason": "end_turn"}))

    worker = threading.Thread(target=_deliver, daemon=True)
    worker.start()

    real_state = session_proc.viewer_prompt_state
    real_monotonic = time.monotonic
    samples = 0
    armed = False
    injected = False
    epoch_moved = False
    origin: float | None = None

    def _state(session_id: str):
        nonlocal samples, armed
        result = real_state(session_id)
        if session_id == sid:
            samples += 1
            # Pre-loop sample, then the two in-loop samples. The next
            # monotonic read computes ``remaining`` just before ``_expired``.
            if samples == 3:
                armed = True
        return result

    def _monotonic() -> float:
        nonlocal armed, injected, epoch_moved, origin
        now = real_monotonic()
        if origin is None:
            origin = now
        if armed and not injected:
            injected = True
            armed = False
            _open, before_epoch = real_state(sid)
            session_proc.note_viewer_prompt_opened(sid, "gap-expire", "secret")
            session_proc.note_viewer_prompt_settled(sid, "gap-expire")
            open_now, after_epoch = real_state(sid)
            epoch_moved = (not open_now) and after_epoch != before_epoch
            released.set()
            # Past the idle deadline taken at drain start, so remaining < 0.
            return origin + idle + 1.0
        return now

    monkeypatch.setattr(session_proc, "viewer_prompt_state", _state)
    monkeypatch.setattr(time, "monotonic", _monotonic)
    started = real_monotonic()
    try:
        result = session_proc._drain_turn(  # pyright: ignore[reportArgumentType]
            agent, _turn_proc(), None, turn_queue, idle, max_timeout=2.0
        )
    finally:
        released.set()
        worker.join(timeout=2.0)
    elapsed = real_monotonic() - started
    assert injected is True
    assert epoch_moved is True
    assert samples >= 3
    assert result["stop_reason"] == "end_turn"
    assert result["interrupted"] is False
    assert turn_queue.empty()
    assert elapsed < idle + 0.5
    assert session_proc.has_open_viewer_prompt(sid) is False


def test_open_viewer_prompt_pauses_idle_until_settled() -> None:
    agent = _agent("sess-pause")
    session_proc.note_viewer_prompt_opened("sess-pause", "secret-1", "secret")
    turn_queue: queue.Queue = queue.Queue()

    def _settle_then_finish() -> None:
        time.sleep(0.45)
        session_proc.note_viewer_prompt_settled("sess-pause", "secret-1")
        turn_queue.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_settle_then_finish, daemon=True).start()
    started = time.monotonic()
    result = session_proc._drain_turn(
        agent, _turn_proc(), None, turn_queue, 0.15, max_timeout=2.0
    )
    elapsed = time.monotonic() - started
    assert elapsed >= 0.4
    assert elapsed < 1.5
    assert result["stop_reason"] == "end_turn"
    assert result["interrupted"] is False


def test_other_session_viewer_prompt_does_not_pause_idle() -> None:
    session_proc.note_viewer_prompt_opened("sess-b", "secret-b", "secret")
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError) as raised:
        session_proc._drain_turn(
            _agent("sess-a"), _turn_proc(), None, queue.Queue(), 0.15, max_timeout=2.0
        )
    elapsed = time.monotonic() - started
    assert raised.value.hit_hard is False
    assert elapsed < 0.8
    assert session_proc.has_open_viewer_prompt("sess-b") is True


def test_hard_deadline_still_fires_while_viewer_prompt_is_open() -> None:
    session_proc.note_viewer_prompt_opened("sess-hard", "secret-1", "secret")
    started = time.monotonic()
    with pytest.raises(AgyPromptTimeoutError) as raised:
        session_proc._drain_turn(
            _agent("sess-hard"),
            _turn_proc(),
            None,
            queue.Queue(),
            0.15,
            max_timeout=0.45,
        )
    elapsed = time.monotonic() - started
    assert raised.value.hit_hard is True
    assert elapsed >= 0.4
    assert elapsed < 1.2
    assert session_proc.has_open_viewer_prompt("sess-hard") is True


def test_no_hard_ceiling_keeps_open_viewer_prompt_alive_past_many_idle_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = "sess-no-hard-viewer"
    monkeypatch.setattr(session_proc, "resolve_prompt_max_timeout", lambda *, default=0.0: 0.0)
    agent = _agent(sid)
    session_proc.note_viewer_prompt_opened(sid, "secret-1", "secret")
    turn_queue: queue.Queue = queue.Queue()

    def _settle_then_finish() -> None:
        time.sleep(0.8)  # more than four 0.15s idle windows
        session_proc.note_viewer_prompt_settled(sid, "secret-1")
        time.sleep(0.05)
        turn_queue.put(("done", {"stopReason": "end_turn"}))

    threading.Thread(target=_settle_then_finish, daemon=True).start()
    started = time.monotonic()
    result = session_proc._drain_turn(
        agent,
        _turn_proc(),
        None,  # pyright: ignore[reportArgumentType]
        turn_queue,
        0.15,
        allow_short_shortcut=False,
    )
    elapsed = time.monotonic() - started
    assert result["stop_reason"] == "end_turn"
    assert elapsed >= 0.7
    assert elapsed < 2.0
    assert session_proc.has_open_viewer_prompt(sid) is False


def test_cancel_during_open_viewer_prompt_exits_without_waiting() -> None:
    agent = _agent("sess-cancel")
    notices: list[tuple[str, dict]] = []

    class _Client:
        def notify(self, method: str, params: dict, write_timeout: float | None = None) -> None:
            del write_timeout
            notices.append((method, params))

        def fail_unclaimed(self, outcome: str, write_timeout: float | None = None) -> None:
            del outcome, write_timeout

        def wake_writer(self) -> None:
            return None

    proc = _turn_proc()
    proc.client = _Client()
    proc.acp_session_id = "acp-cancel"
    proc.hermes_session_id = "sess-cancel"
    turn_queue: queue.Queue = queue.Queue()
    proc.active_prompt = session_proc._ActivePromptState(
        turn_queue=turn_queue,
        client=proc.client,
        acp_session_id="acp-cancel",
    )
    key = session_proc._map_key(agent)
    session_proc._procs_put(key, proc)
    session_proc.note_viewer_prompt_opened("sess-cancel", "secret-1", "secret")
    try:
        def _cancel() -> None:
            time.sleep(0.05)
            session_proc.cancel(agent)

        worker = threading.Thread(target=_cancel, daemon=True)
        worker.start()
        started = time.monotonic()
        result = session_proc._drain_turn(
            agent, proc, proc.client, turn_queue, 0.15, max_timeout=2.0
        )
        elapsed = time.monotonic() - started
        worker.join(timeout=2.0)
        assert elapsed < 1.0
        assert result["interrupted"] is True
        assert result["stop_reason"] == "cancelled"
        assert ("session/cancel", {"sessionId": "acp-cancel"}) in notices
        assert session_proc.has_open_viewer_prompt("sess-cancel") is True
    finally:
        session_proc._procs_pop(key)


def _load_entry():
    module_name = "viewerpkg_" + uuid.uuid4().hex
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
    spec.loader.exec_module(module)
    return module, module_name


def _drop(module_name: str) -> None:
    for key in list(sys.modules):
        if key == module_name or key.startswith(module_name + "."):
            sys.modules.pop(key, None)


def test_register_hooks_track_prompts_and_unload_clears() -> None:
    module, module_name = _load_entry()
    hooks: dict[str, object] = {}
    try:
        class Ctx:
            def has_capability(self, name: str) -> bool:
                return name == "delegated_runtime"

            def session_surface(self) -> str:
                return "cli"

            def register_delegated_runtime(self, spec_obj) -> None:
                self.spec = spec_obj

            def on_unload(self, fn) -> None:
                self.unload = fn

            def register_hook(self, name: str, fn, **kwargs) -> None:
                del kwargs
                hooks[name] = fn

        ctx = Ctx()
        module.register(ctx)
        assert hooks["on_session_prompt"].__name__
        assert set(hooks) == {"on_session_prompt", "on_session_prompt_settled"}
        tracked = sys.modules[f"{module_name}.session_proc"]
        hooks["on_session_prompt"](
            session_id="sess-hook",
            prompt_id="p-hook",
            kind="secret",
            execution_generation=3,
            params={"masked": True},
        )
        assert tracked.has_open_viewer_prompt("sess-hook") is True
        hooks["on_session_prompt"](session_id=None, prompt_id="p-hook")
        hooks["on_session_prompt_settled"](
            session_id="sess-hook",
            prompt_id="p-hook",
            kind="secret",
            reason="settled",
        )
        assert tracked.has_open_viewer_prompt("sess-hook") is False
        hooks["on_session_prompt"](session_id="sess-hook", prompt_id="p-left", kind="clarify")
        ctx.unload()
        assert tracked.has_open_viewer_prompt("sess-hook") is False
    finally:
        unregister_provider("hermes-agy")
        _drop(module_name)


def test_register_without_register_hook_still_succeeds() -> None:
    module, module_name = _load_entry()
    try:
        class Ctx:
            def has_capability(self, name: str) -> bool:
                return name == "delegated_runtime"

            def session_surface(self) -> str:
                return "cli"

            def register_delegated_runtime(self, spec_obj) -> None:
                del spec_obj

            def on_unload(self, fn) -> None:
                self.unload = fn

        ctx = Ctx()
        module.register(ctx)
        assert not hasattr(ctx, "register_hook")
        ctx.unload()
    finally:
        unregister_provider("hermes-agy")
        _drop(module_name)


def _projected_text(outcome: dict) -> str:
    parts = [str(outcome.get("final_response") or "")]
    for row in outcome.get("projected_messages") or []:
        if isinstance(row, dict):
            parts.append(str(row.get("content") or ""))
    return "\n".join(parts)


def test_early_viewer_cancel_reaps_unfinished_child_before_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancel while a viewer prompt is open must not leave the child reusable.

    The terminal ``session/prompt`` response is still outstanding. A reused
    child delivers the cancelled turn's late ``session/update`` into the next
    turn because those notifications are not tied to the prompt id.
    """
    world = boot(monkeypatch, tmp_path, session_id="sess-viewer-cancel-reuse")
    world.write(
        {
            "session_id": "acp-viewer-cancel",
            "prompts": [{"late_update_on_reuse": "OLD TURN OUTPUT"}],
        }
    )
    first = session_proc.ensure(world.agent)
    proc = first.proc
    session_proc.note_viewer_prompt_opened("sess-viewer-cancel-reuse", "secret-1", "secret")
    box: dict = {}

    def _run() -> None:
        try:
            box["result"] = session_proc.prompt(world.agent, proc, "turn one", timeout=8.0)
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        world.wait(lambda report: report.get("held_prompt") is True, timeout=8.0)
        session_proc.cancel(world.agent)
        worker.join(timeout=8.0)
        assert not worker.is_alive()
        assert box.get("error") is None, box
        result = box["result"]
        assert result["stop_reason"] == "cancelled"
        assert result["interrupted"] is True
        assert "OLD TURN OUTPUT" not in _projected_text(result)
        assert proc.stale is True
        assert proc.reaped is True
        assert proc.popen.poll() is not None
        assert session_proc._lookup(world.agent) is None
        assert session_proc.has_live(world.agent) is False

        world.write(
            {
                "session_id": "acp-viewer-fresh",
                "prompts": [{"updates_before": ["fresh turn"], "stopReason": "end_turn"}],
            }
        )
        second = session_proc.ensure(world.agent)
        assert second.proc is not proc
        assert second.proc.popen.pid != proc.popen.pid
        outcome = session_proc.prompt(world.agent, second.proc, "turn two", timeout=8.0)
        leaked = _projected_text(outcome)
        assert "OLD TURN OUTPUT" not in leaked
        assert "fresh turn" in outcome["final_response"]
        assert outcome["stop_reason"] == "end_turn"
        assert outcome["interrupted"] is False
        assert world.spawns() == 2
    finally:
        if worker.is_alive():
            session_proc.cancel(world.agent)
            worker.join(timeout=2.0)
        session_proc.close_all()


def test_settled_inactive_epochs_stay_within_session_cap() -> None:
    """Settled sessions must not retain an epoch entry past the session cap.

    An in-flight drain and a live child keep their epoch so a prompt that
    opens and settles between polls is still visible. Everyone else is evicted.
    """
    drain_id = "sess-epoch-drain"
    proc_id = "sess-epoch-proc"
    agent = _agent(drain_id)
    turn_queue: queue.Queue = queue.Queue()
    outcome: dict = {}

    def _run() -> None:
        try:
            outcome["result"] = session_proc._drain_turn(  # pyright: ignore[reportArgumentType]
                agent, _turn_proc(), None, turn_queue, 2.0, max_timeout=5.0
            )
        except Exception as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    deadline = time.monotonic() + 2.0
    registered = False
    while time.monotonic() < deadline:
        with session_proc._GUARD:
            registered = session_proc._ACTIVE_DRAIN_SESSIONS.get(drain_id, 0) > 0
        if registered:
            break
        time.sleep(0.01)
    proc = _turn_proc()
    proc.hermes_session_id = proc_id
    key = session_proc._map_key(_agent(proc_id))
    session_proc._procs_put(key, proc)
    try:
        assert registered, outcome
        session_proc.note_viewer_prompt_opened(drain_id, "p-drain", "secret")
        session_proc.note_viewer_prompt_settled(drain_id, "p-drain")
        session_proc.note_viewer_prompt_opened(proc_id, "p-proc", "approval")
        session_proc.note_viewer_prompt_settled(proc_id, "p-proc")
        for index in range(1000):
            sid = f"sess-epoch-settled-{index}"
            session_proc.note_viewer_prompt_opened(sid, "p", "secret")
            session_proc.note_viewer_prompt_settled(sid, "p")
        assert session_proc.has_open_viewer_prompt(drain_id) is False
        assert session_proc.has_open_viewer_prompt(proc_id) is False
        with session_proc._GUARD:
            assert len(session_proc._VIEWER_PROMPTS) == 0
            assert len(session_proc._VIEWER_PROMPT_OVERFLOW) == 0
            assert len(session_proc._VIEWER_PROMPT_EPOCH) <= session_proc._MAX_VIEWER_SESSIONS
            assert session_proc._MAX_VIEWER_SESSIONS == 128
            assert drain_id in session_proc._VIEWER_PROMPT_EPOCH
            assert proc_id in session_proc._VIEWER_PROMPT_EPOCH
            assert session_proc._VIEWER_PROMPT_EPOCH[drain_id] > 0
        turn_queue.put(("done", {"stopReason": "end_turn"}))
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert outcome.get("error") is None
        assert outcome["result"]["stop_reason"] == "end_turn"
        with session_proc._GUARD:
            assert session_proc._ACTIVE_DRAIN_SESSIONS.get(drain_id, 0) == 0
            assert len(session_proc._VIEWER_PROMPTS) == 0
            assert len(session_proc._VIEWER_PROMPT_OVERFLOW) == 0
            assert len(session_proc._VIEWER_PROMPT_EPOCH) <= session_proc._MAX_VIEWER_SESSIONS
            assert proc_id in session_proc._VIEWER_PROMPT_EPOCH
    finally:
        session_proc._procs_pop(key)
        if worker.is_alive():
            turn_queue.put(("done", {"stopReason": "end_turn"}))
            worker.join(timeout=2.0)
