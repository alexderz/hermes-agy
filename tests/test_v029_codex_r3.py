"""Regression tests for the Codex round-3 startup ordering finding."""

from __future__ import annotations

import inspect
import json
import threading
import time
from typing import Any

import session_proc
from acp_client import AcpClient
from fakes import StdioPeer


OLDER_MODE = {
    "update": {"sessionUpdate": "current_mode_update", "currentModeId": "default"},
}
OLDER_FAMILY = {
    "update": {
        "sessionUpdate": "config_option_update",
        "configOptions": [
            {"id": "model", "currentValue": "gemini-test"},
            {
                "id": "thought_level",
                "currentValue": "high",
                "options": ["low", "high"],
            },
        ],
    },
}
NEWER_AUTO = {
    "update": {"sessionUpdate": "current_mode_update", "currentModeId": "auto"},
}
NEWER_NULL = {
    "update": {"sessionUpdate": "current_mode_update", "currentModeId": None},
}
NEWER_FAMILY = {
    "update": {
        "sessionUpdate": "config_option_update",
        "configOptions": [{"id": "model", "currentValue": "claude-test"}],
    },
}
NEWER = (NEWER_AUTO, NEWER_NULL, NEWER_FAMILY)


class _Live:
    pid = 4242

    def poll(self) -> None:
        return None


class _Client:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.handler: Any = None
        self.replies: list[tuple] = []

    def set_idle_handler(self, handler: Any) -> None:
        self.handler = handler

    def register_queue(self, _queue: Any) -> None:
        return None

    def _enqueue_reader_reply(self, job: tuple) -> None:
        self.replies.append(job)


def _proc(**kwargs: Any) -> session_proc.Proc:
    client = kwargs.pop("client", _Client())
    return session_proc.Proc(
        popen=kwargs.pop("popen", _Live()),
        client=client,
        cwd=kwargs.pop("cwd", "/tmp"),
        dirs_fingerprint=kwargs.pop("dirs_fingerprint", "fp"),
        acp_session_id=kwargs.pop("acp_session_id", "acp-1"),
        **kwargs,
    )


def _delivery(client: Any | None = None) -> session_proc._OrderedIdleDelivery:
    return session_proc._OrderedIdleDelivery(client if client is not None else _Client())


def _buffer_older(delivery: session_proc._OrderedIdleDelivery) -> None:
    delivery.buffer_update(OLDER_MODE)
    delivery.buffer_update(OLDER_FAMILY)


def _assert_newest(proc: session_proc.Proc) -> None:
    """Newest invalid mode and Family B, not a rollback to the startup pair."""
    assert proc.applied_mode is None
    assert proc.reported_mode == ""
    assert proc.reported_model_family == "claude-test"
    assert proc.reported_model_id == "claude-test"
    # Family A installed the ladder; Family B cleared it. () means both applied,
    # in that order. None would mean Family B never saw Family A.
    assert proc.advertised_thought_levels == ()
    assert proc.reported_thought_level is None


def _assert_apply_locks_free(delivery: session_proc._OrderedIdleDelivery, client: Any) -> None:
    assert delivery._lock.acquire(blocking=False) is True
    delivery._lock.release()
    lock = getattr(client, "_lock", None)
    if lock is not None:
        assert lock.acquire(blocking=False) is True
        lock.release()


def test_older_payloads_are_distinct_from_the_newer_state() -> None:
    """The assertions above are not vacuous: applying the startup pair last really rolls state back."""
    older = _proc()
    session_proc._replay_startup_update(older, OLDER_MODE)
    session_proc._replay_startup_update(older, OLDER_FAMILY)
    assert older.applied_mode == "default"
    assert older.reported_mode == "default"
    assert older.reported_model_family == "gemini-test"
    assert older.advertised_thought_levels == ("low", "high")

    rolled = _proc()
    for payload in (*NEWER, OLDER_MODE, OLDER_FAMILY):
        session_proc._replay_startup_update(rolled, payload)
    assert rolled.applied_mode == "default"
    assert rolled.reported_model_family == "gemini-test"
    assert rolled.advertised_thought_levels == ("low", "high")


def test_bind_window_keeps_newer_mode_and_model(monkeypatch) -> None:
    """Pause after bind sets proc and before the caller drains.

    Newer unsafe mode, non-string mode, and Family B are already in the FIFO.
    The caller's drain must not restore ``default`` or Family A.
    """
    client = _Client()
    delivery = _delivery(client)
    proc = _proc(client=client)
    _buffer_older(delivery)
    applied: list[Any] = []
    real = session_proc._replay_startup_update

    def _spy(bound: session_proc.Proc, payload: Any) -> None:
        _assert_apply_locks_free(delivery, client)
        applied.append(payload)
        real(bound, payload)

    monkeypatch.setattr(session_proc, "_replay_startup_update", _spy)

    def _hook(bound: session_proc.Proc) -> None:
        assert bound is proc
        assert delivery._proc is proc
        delivery.buffer_update(NEWER_AUTO)
        delivery.buffer_update(NEWER_NULL)
        delivery.buffer_update(NEWER_FAMILY)

    delivery._after_bind = _hook
    delivery.bind_and_drain(proc)
    _assert_newest(proc)
    assert applied.index(OLDER_MODE) < applied.index(NEWER_NULL)
    assert applied.index(OLDER_FAMILY) < applied.index(NEWER_FAMILY)
    assert applied.index(NEWER_AUTO) < applied.index(NEWER_NULL)


def test_arm_idle_handoff_keeps_the_ordered_handler_and_newest_state() -> None:
    client = _Client()
    delivery = _delivery(client)
    client.set_idle_handler(delivery)
    proc = _proc(client=client, idle_delivery=delivery)
    _buffer_older(delivery)
    swapped: list[Any] = []
    original = client.set_idle_handler

    def _record(handler: Any) -> None:
        swapped.append(handler)
        original(handler)

    client.set_idle_handler = _record  # type: ignore[method-assign]

    def _hook(bound: session_proc.Proc) -> None:
        assert bound is proc
        delivery("update", NEWER_AUTO)
        delivery("update", NEWER_NULL)
        delivery("update", NEWER_FAMILY)

    delivery._after_bind = _hook
    session_proc._arm_idle(proc)
    assert swapped == []
    assert client.handler is delivery
    _assert_newest(proc)


def test_live_reader_during_arm_idle_cannot_restore_startup_state() -> None:
    """Real reader thread delivers Family B while ``_arm_idle`` is past bind."""
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    delivery = session_proc._OrderedIdleDelivery(client)
    client.set_idle_handler(delivery)
    client.register_queue(None)
    proc = _proc(client=client, idle_delivery=delivery)
    _buffer_older(delivery)
    bound = threading.Event()
    release = threading.Event()
    arrived = threading.Event()
    original = delivery.buffer_update

    def _count(payload: Any) -> None:
        original(payload)
        update = payload.get("update") if isinstance(payload, dict) else None
        model = ""
        if isinstance(update, dict):
            options = update.get("configOptions")
            if isinstance(options, list) and options and isinstance(options[0], dict):
                model = str(options[0].get("currentValue") or "")
        if model == "claude-test":
            arrived.set()

    delivery.buffer_update = _count  # type: ignore[method-assign]

    def _hook(_bound: session_proc.Proc) -> None:
        bound.set()
        assert release.wait(timeout=3)

    delivery._after_bind = _hook
    arm = threading.Thread(target=session_proc._arm_idle, args=(proc,))
    try:
        arm.start()
        assert bound.wait(timeout=3)
        for payload in NEWER:
            peer.send({"jsonrpc": "2.0", "method": "session/update", "params": payload})
        assert arrived.wait(timeout=3)
        release.set()
        arm.join(timeout=3)
        assert not arm.is_alive()
        delivery.drain()
        _assert_newest(proc)
    finally:
        release.set()
        client.close()
        peer.close()


def test_concurrent_bind_and_live_delivery_keeps_newest() -> None:
    for _ in range(32):
        client = _Client()
        delivery = _delivery(client)
        proc = _proc(client=client, idle_delivery=delivery)
        _buffer_older(delivery)
        bound = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        def _hook(_bound: session_proc.Proc) -> None:
            bound.set()
            if not release.wait(timeout=3):
                errors.append(TimeoutError("live delivery did not release the handoff"))

        delivery._after_bind = _hook

        def _bind() -> None:
            try:
                session_proc._arm_idle(proc)
            except Exception as exc:
                errors.append(exc)
                release.set()

        def _reader() -> None:
            try:
                assert bound.wait(timeout=3)
                for payload in NEWER:
                    delivery("update", payload)
            except Exception as exc:
                errors.append(exc)
            finally:
                release.set()

        threads = [
            threading.Thread(target=_bind),
            threading.Thread(target=_reader),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
            assert not thread.is_alive()
        assert errors == []
        _assert_newest(proc)


def test_ordered_delivery_cancels_permission_off_the_read_loop() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="0.2.9")
    delivery = session_proc._OrderedIdleDelivery(client)
    client.set_idle_handler(delivery)
    client.register_queue(None)
    try:
        client._on_server_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "session/request_permission",
                "params": {"toolCall": {"name": "shell"}},
            }
        )
        raw = peer.queue.get(timeout=2)
        assert isinstance(raw, str)
        cancel = json.loads(raw)
        assert cancel["id"] == 7
        assert cancel["result"] == {"outcome": {"outcome": "cancelled"}}
        assert peer.queue.empty()
    finally:
        client.close()
        peer.close()


def test_prompt_drains_idle_updates_before_the_turn_queue() -> None:
    source = inspect.getsource(session_proc.prompt)
    register_at = source.index("register_queue(turn_queue)")
    drain_at = source.index("_drain_idle_delivery(proc)")
    turn_at = source.index("_drain_turn(")
    assert register_at < drain_at < turn_at

    proc = _proc(idle_delivery=_delivery())
    delivery = proc.idle_delivery
    delivery.bind(proc)
    delivery.buffer_update(OLDER_MODE)
    session_proc._drain_idle_delivery(proc)
    assert proc.applied_mode == "default"
    delivery.buffer_update(NEWER_NULL)
    delivery.buffer_update(NEWER_FAMILY)
    assert proc.reported_mode == "default"
    session_proc._drain_idle_delivery(proc)
    assert proc.applied_mode is None
    assert proc.reported_mode == ""
    assert proc.reported_model_family == "claude-test"
