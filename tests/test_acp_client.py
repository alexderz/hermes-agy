"""Offline NDJSON ACP client tests. No ``agy`` process is spawned."""

from __future__ import annotations

import ast
import json
import queue
import threading
import time
from pathlib import Path

import pytest

import acp_client
from acp_client import AcpClient, AcpRpcError, MAX_FRAME_BYTES
from fakes import StdioPeer

_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pair():
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout, version="1.2.3")
    try:
        yield peer, client
    finally:
        client.close()
        peer.close()


def _permission(req_id: int, options: list[dict] | None = None) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/request_permission",
        "params": {"options": options or []},
    }


def test_acp_client_imports_nothing_from_hermes() -> None:
    tree = ast.parse((_ROOT / "acp_client.py").read_text(encoding="utf-8"))
    banned = {"agent", "hermes_cli", "hermes_constants", "hermes_state", "tools", "plugins"}
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        for module in modules:
            assert module.split(".")[0] not in banned


def test_initialize_params_use_integer_protocol_version(pair) -> None:
    _peer, client = pair
    params = client.initialize_params()
    assert type(params["protocolVersion"]) is int
    assert params["protocolVersion"] == 1
    assert params["clientCapabilities"] == {}
    assert params["clientInfo"] == {"name": "hermes-agy", "version": "1.2.3"}


def test_initialize_request_is_compact_ndjson_without_content_length(pair) -> None:
    peer, client = pair

    def _reply() -> None:
        raw = peer.queue.get(timeout=2)
        assert raw is not None
        message = json.loads(raw)
        peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": 1}})

    threading.Thread(target=_reply, daemon=True).start()
    result = client.request("initialize", client.initialize_params(), timeout=2)
    assert result == {"protocolVersion": 1}
    line = peer.snapshot()[0]
    assert "Content-Length" not in line
    assert ", " not in line
    assert ": " not in line
    message = json.loads(line)
    assert type(message["id"]) is int
    assert message["id"] == 1
    assert type(message["params"]["protocolVersion"]) is int
    assert message["params"]["protocolVersion"] == 1
    assert message["params"]["clientCapabilities"] == {}
    assert message["params"]["clientInfo"] == {"name": "hermes-agy", "version": "1.2.3"}


@pytest.mark.parametrize("method", ["newSession", "session/create", "session/steer"])
def test_forbidden_methods_are_not_written(pair, method: str) -> None:
    peer, client = pair
    with pytest.raises(ValueError):
        client.notify(method, {})
    with pytest.raises(ValueError):
        client.request(method, {}, timeout=0.2)
    with pytest.raises(ValueError):
        client.send_request(method, {})
    time.sleep(0.05)
    assert peer.snapshot() == []


def test_notify_has_no_id(pair) -> None:
    peer, client = pair
    client.notify("session/cancel", {"sessionId": "s"})
    raw = peer.queue.get(timeout=2)
    assert raw is not None
    message = json.loads(raw)
    assert "id" not in message
    assert message["method"] == "session/cancel"
    assert message["params"] == {"sessionId": "s"}


def test_reader_delivers_permission_update_and_done_without_approval(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    prompt_id = client.send_request("session/prompt", {"text": "hi"})
    peer.send(_permission(7, [{"kind": "allow_once", "optionId": "allow"}]))
    peer.send({"jsonrpc": "2.0", "method": "session/update", "params": {"text": "partial"}})
    peer.send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
    events = [turn.get(timeout=2) for _ in range(3)]
    assert events[0][0] == "permission"
    assert events[0][1] == 7
    assert events[1] == ("update", {"text": "partial"})
    assert events[2] == ("done", {"stopReason": "end_turn"})
    time.sleep(0.05)
    written = [json.loads(line) for line in peer.snapshot()]
    assert [message.get("method") for message in written] == ["session/prompt"]
    assert all(message.get("id") != 7 for message in written)


def test_bad_json_is_skipped(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    peer.send_bytes(b"not-json\n")
    peer.send({"jsonrpc": "2.0", "method": "session/update", "params": {"k": 1}})
    assert turn.get(timeout=2) == ("update", {"k": 1})


def test_request_raises_rpc_error(pair) -> None:
    peer, client = pair

    def _reply() -> None:
        raw = peer.queue.get(timeout=2)
        assert raw is not None
        message = json.loads(raw)
        peer.send({
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {"code": -32601, "message": "nope"},
        })

    threading.Thread(target=_reply, daemon=True).start()
    with pytest.raises(AcpRpcError) as caught:
        client.request("session/load", {}, timeout=2)
    assert caught.value.code == -32601
    assert caught.value.method == "session/load"


def test_turn_queue_receives_error_and_eof(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    prompt_id = client.send_request("session/prompt", {})
    peer.send({"jsonrpc": "2.0", "id": prompt_id, "error": {"code": 1, "message": "bad"}})
    kind, exc = turn.get(timeout=2)
    assert kind == "error"
    assert isinstance(exc, AcpRpcError)
    peer.close_stdout()
    kind, exc = turn.get(timeout=2)
    assert kind == "eof"
    assert isinstance(exc, EOFError)


def test_iter_server_requests_yields_then_stops(pair) -> None:
    peer, client = pair
    found: queue.Queue = queue.Queue()

    def _consume() -> None:
        found.put(list(client.iter_server_requests()))

    threading.Thread(target=_consume, daemon=True).start()
    peer.send(_permission(3))
    peer.close_stdout()
    messages = found.get(timeout=2)
    assert [message["id"] for message in messages] == [3]
    assert messages[0]["method"] == "session/request_permission"


def test_claim_is_once_and_false_after_close_stdin(pair) -> None:
    _peer, client = pair
    assert client.claim_permission(4) is True
    assert client.claim_permission(4) is False
    client.close_stdin()
    assert client.claim_permission(4) is False
    assert client.claim_permission(5) is False


def test_only_owner_thread_writes_permission_result(pair) -> None:
    peer, client = pair
    assert client.claim_permission(9) is True
    holder: dict[str, bool] = {}

    def _other() -> None:
        holder["ok"] = client.send_permission_result(
            9, {"outcome": {"outcome": "cancelled"}}
        )

    thread = threading.Thread(target=_other)
    thread.start()
    thread.join()
    assert holder["ok"] is False
    time.sleep(0.05)
    assert peer.snapshot() == []
    assert client.send_permission_result(9, {"outcome": {"outcome": "cancelled"}}) is True
    assert client.send_permission_result(9, {"outcome": {"outcome": "cancelled"}}) is False
    raw = peer.queue.get(timeout=2)
    assert raw is not None
    message = json.loads(raw)
    assert message == {"jsonrpc": "2.0", "id": 9, "result": {"outcome": {"outcome": "cancelled"}}}
    with pytest.raises(queue.Empty):
        peer.queue.get(timeout=0.15)


def test_fail_unclaimed_writes_only_still_unclaimed_ids(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    peer.send(_permission(1, [{"kind": "allow_once", "optionId": "allow"}]))
    peer.send(_permission(2, [{"kind": "allow_once", "optionId": "allow"}]))
    assert turn.get(timeout=2)[0] == "permission"
    assert turn.get(timeout=2)[0] == "permission"
    assert client.claim_permission(1) is True
    client.fail_unclaimed("cancelled")
    raw = peer.queue.get(timeout=2)
    assert raw is not None
    assert json.loads(raw) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"outcome": {"outcome": "cancelled"}},
    }
    with pytest.raises(queue.Empty):
        peer.queue.get(timeout=0.15)
    assert client.send_permission_result(
        1, {"outcome": {"outcome": "selected", "optionId": "allow"}}
    ) is True
    second = peer.queue.get(timeout=2)
    assert second is not None
    assert json.loads(second)["id"] == 1


def test_fail_unclaimed_reject_once_selects_matching_option(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    peer.send(_permission(8, [
        {"kind": "allow_once", "optionId": "allow"},
        {"kind": "reject_once", "optionId": "deny"},
    ]))
    assert turn.get(timeout=2)[1] == 8
    client.fail_unclaimed("reject_once")
    raw = peer.queue.get(timeout=2)
    assert raw is not None
    assert json.loads(raw)["result"] == {"outcome": {"outcome": "selected", "optionId": "deny"}}


def test_fail_unclaimed_after_close_writes_nothing(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    peer.send(_permission(6))
    assert turn.get(timeout=2)[1] == 6
    client.close_stdin()
    client.fail_unclaimed("cancelled")
    time.sleep(0.05)
    assert peer.snapshot() == []
    with pytest.raises(ValueError):
        client.fail_unclaimed("allow_always")


def test_two_workers_and_cancel_write_exactly_one_result() -> None:
    for _ in range(40):
        _assert_one_permission_write()


def _assert_one_permission_write() -> None:
    peer = StdioPeer()
    client = AcpClient(peer.stdin, peer.stdout)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    errors: list[BaseException] = []
    try:
        peer.send(_permission(7, [{"kind": "reject_once", "optionId": "deny"}]))
        assert turn.get(timeout=2)[0] == "permission"
        barrier = threading.Barrier(3)

        def _worker() -> None:
            try:
                barrier.wait(timeout=2)
                if client.claim_permission(7):
                    client.send_permission_result(
                        7, {"outcome": {"outcome": "selected", "optionId": "allow"}}
                    )
            except BaseException as exc:
                errors.append(exc)

        def _cancel() -> None:
            try:
                barrier.wait(timeout=2)
                client.fail_unclaimed("cancelled")
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker),
            threading.Thread(target=_worker),
            threading.Thread(target=_cancel),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)
        assert errors == []
        assert not any(thread.is_alive() for thread in threads)
        first = peer.queue.get(timeout=2)
        assert first is not None
        try:
            extra = peer.queue.get(timeout=0.2)
        except queue.Empty:
            extra = None
        assert extra is None
        message = json.loads(first)
        assert message["id"] == 7
        assert "result" in message
        assert "error" not in message
        results = [
            json.loads(line)
            for line in peer.snapshot()
            if "result" in json.loads(line)
        ]
        assert len(results) == 1
    finally:
        client.close()
        peer.close()


def test_max_frame_bytes_constant_and_validation() -> None:
    assert MAX_FRAME_BYTES == 16 * 1024 * 1024
    assert "MAX_FRAME_BYTES" in acp_client.__all__
    peer = StdioPeer()
    try:
        for bad in (0, -1, -100, True, False, "1024"):
            with pytest.raises(ValueError):
                AcpClient(peer.stdin, peer.stdout, max_frame_bytes=bad)  # type: ignore[arg-type]
    finally:
        peer.close()


def test_frame_at_exact_max_frame_bytes_succeeds() -> None:
    peer = StdioPeer()
    payload = {"jsonrpc": "2.0", "method": "session/update", "params": {"text": "x" * 40}}
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    client = AcpClient(peer.stdin, peer.stdout, max_frame_bytes=len(encoded))
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    try:
        peer.send_bytes(encoded + b"\n")
        assert turn.get(timeout=2) == ("update", {"text": "x" * 40})
    finally:
        client.close()
        peer.close()


def test_oversized_complete_line_fails_closed_before_json_loads(monkeypatch) -> None:
    peer = StdioPeer()
    limit = 64
    parsed: list[str] = []
    real_loads = acp_client.json.loads

    def spy_loads(s, *args, **kwargs):
        parsed.append(s)
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(acp_client.json, "loads", spy_loads)
    client = AcpClient(peer.stdin, peer.stdout, max_frame_bytes=limit)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    try:
        oversized = b'{"jsonrpc":"2.0","method":"session/update","params":{"text":"' + (b"a" * 80) + b'"}}\n'
        assert len(oversized) - 1 > limit
        peer.send_bytes(oversized)
        kind, exc = turn.get(timeout=2)
        assert kind == "eof"
        assert isinstance(exc, EOFError)
        assert f"{limit} bytes" in str(exc)
        assert parsed == []
    finally:
        client.close()
        peer.close()


def test_oversized_unterminated_stream_fails_closed_without_reading_further() -> None:
    gate = threading.Event()

    class _ChunkedStream:
        def __init__(self, chunk_size: int) -> None:
            self.chunk_size = chunk_size
            self.reads = 0
            self.closed = False

        def read(self, n: int = 65536) -> bytes:
            gate.wait(timeout=2)
            if self.closed:
                return b""
            self.reads += 1
            return b"a" * min(n, self.chunk_size)

        def close(self) -> None:
            self.closed = True
            gate.set()

    class _Sink:
        def write(self, data: Any) -> int:
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    stream = _ChunkedStream(chunk_size=32)
    client = AcpClient(_Sink(), stream, max_frame_bytes=64)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    gate.set()
    try:
        kind, exc = turn.get(timeout=2)
        assert kind == "eof"
        assert isinstance(exc, EOFError)
        assert "64 bytes" in str(exc)
        client._reader.join(timeout=2)
        assert not client._reader.is_alive()
        # 32 -> 64 -> 96 (> 64): stops immediately on read 3 without reading further.
        assert stream.reads == 3
    finally:
        client.close()


def test_overflow_before_register_queue_delivers_eof_and_blocks_subsequent_ops() -> None:
    peer = StdioPeer()
    limit = 64
    client = AcpClient(peer.stdin, peer.stdout, max_frame_bytes=limit)
    try:
        # Trigger overflow BEFORE registering any turn queue.
        oversized = b'{"jsonrpc":"2.0","method":"session/update","params":{"text":"' + (b"x" * 80) + b'"}}\n'
        peer.send_bytes(oversized)
        client._reader.join(timeout=2)
        assert not client._reader.is_alive()

        # Registering a queue after termination immediately delivers the stored EOFError.
        turn: queue.Queue = queue.Queue()
        client.register_queue(turn)
        kind, exc = turn.get(timeout=1)
        assert kind == "eof"
        assert isinstance(exc, EOFError)
        assert f"{limit} bytes" in str(exc)

        # Subsequent request() and send_request() fail immediately with EOFError (no timeout).
        start = time.monotonic()
        with pytest.raises(EOFError, match=f"{limit} bytes"):
            client.request("initialize", client.initialize_params(), timeout=5.0)
        with pytest.raises(EOFError, match=f"{limit} bytes"):
            client.send_request("session/prompt", {"text": "late"})
        assert time.monotonic() - start < 1.0

        # Subsequent notify(), claim_permission(), and send_permission_result() fail closed.
        with pytest.raises(ConnectionError):
            client.notify("session/cancel", {})
        assert client.claim_permission(42) is False
        assert client.send_permission_result(42, {"outcome": {"outcome": "cancelled"}}) is False
        assert peer.snapshot() == []
    finally:
        client.close()
        peer.close()


def test_outstanding_sync_request_and_permission_fail_on_overflow() -> None:
    peer = StdioPeer()
    limit = 256
    client = AcpClient(peer.stdin, peer.stdout, max_frame_bytes=limit)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    try:
        # Deliver a permission request before overflow and claim it.
        peer.send(_permission(11, [{"kind": "allow_once", "optionId": "allow"}]))
        assert turn.get(timeout=2)[1] == 11
        assert client.claim_permission(11) is True

        # Start a synchronous request that blocks waiting for a reply.
        outcome: dict[str, BaseException] = {}

        def _call() -> None:
            try:
                client.request("session/load", {}, timeout=5.0)
            except BaseException as exc:
                outcome["exc"] = exc

        worker = threading.Thread(target=_call, daemon=True)
        worker.start()
        raw_req = peer.queue.get(timeout=2)
        assert raw_req is not None

        # Trigger oversized frame while synchronous request is in flight.
        peer.send_bytes((b"z" * 300) + b"\n")
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert isinstance(outcome.get("exc"), EOFError)
        assert f"{limit} bytes" in str(outcome["exc"])

        # Previously claimed permission cannot write a result after overflow.
        assert client.send_permission_result(11, {"outcome": {"outcome": "selected", "optionId": "allow"}}) is False
        # Unclaimed permission also cannot be claimed after overflow.
        assert client.claim_permission(12) is False
    finally:
        client.close()
        peer.close()


def test_permission_write_paused_before_io_writes_zero_bytes_after_overflow(
    monkeypatch,
) -> None:
    # Sub-case 1: pause right after send_permission_result claims/checks state
    # under _lock and before _write_message executes.
    peer1 = StdioPeer()
    limit = 256
    client1 = AcpClient(peer1.stdin, peer1.stdout, max_frame_bytes=limit)
    turn1: queue.Queue = queue.Queue()
    client1.register_queue(turn1)
    try:
        peer1.send(_permission(21, [{"kind": "allow_once", "optionId": "allow"}]))
        assert turn1.get(timeout=2)[1] == 21

        paused = threading.Event()
        release = threading.Event()
        real_write = client1._write_message

        def _paused_write(message: dict) -> bool:
            paused.set()
            release.wait(timeout=2.0)
            return real_write(message)

        monkeypatch.setattr(client1, "_write_message", _paused_write)
        outcome1: dict[str, bool] = {}

        def _writer1() -> None:
            assert client1.claim_permission(21) is True
            outcome1["ok"] = client1.send_permission_result(
                21, {"outcome": {"outcome": "selected", "optionId": "allow"}}
            )

        t1 = threading.Thread(target=_writer1, daemon=True)
        t1.start()
        assert paused.wait(timeout=2.0)

        # Trigger frame-size overflow while writer is paused after state check.
        peer1.send_bytes((b"x" * 300) + b"\n")
        kind, exc = turn1.get(timeout=2.0)
        assert kind == "eof"
        assert isinstance(exc, EOFError)

        # Release writer after terminal EOF is published: 0 bytes may be written.
        release.set()
        t1.join(timeout=2.0)
        assert not t1.is_alive()
        assert outcome1.get("ok") is False
        assert peer1.queue.get(timeout=2.0) is None
        assert peer1.snapshot() == []
    finally:
        client1.close()
        peer1.close()

    # Sub-case 2: pause inside _write_selectable AFTER select() returned writable
    # and BEFORE _write_lock / os.write() runs.
    peer2 = StdioPeer()
    client2 = AcpClient(peer2.stdin, peer2.stdout, max_frame_bytes=limit)
    turn2: queue.Queue = queue.Queue()
    client2.register_queue(turn2)
    try:
        peer2.send(_permission(22, [{"kind": "allow_once", "optionId": "allow"}]))
        assert turn2.get(timeout=2)[1] == 22

        after_select = threading.Event()
        release2 = threading.Event()
        real_select = acp_client.select.select

        def _paused_select(rlist, wlist, xlist, *args, **kwargs):
            res = real_select(rlist, wlist, xlist, *args, **kwargs)
            if wlist and not after_select.is_set():
                after_select.set()
                release2.wait(timeout=2.0)
            return res

        monkeypatch.setattr(acp_client.select, "select", _paused_select)
        outcome2: dict[str, bool] = {}

        def _writer2() -> None:
            assert client2.claim_permission(22) is True
            outcome2["ok"] = client2.send_permission_result(
                22, {"outcome": {"outcome": "selected", "optionId": "allow"}}
            )

        t2 = threading.Thread(target=_writer2, daemon=True)
        t2.start()
        assert after_select.wait(timeout=2.0)

        # Overflow completes cleanly without blocking on the paused writer.
        peer2.send_bytes((b"y" * 300) + b"\n")
        kind2, exc2 = turn2.get(timeout=2.0)
        assert kind2 == "eof"
        assert isinstance(exc2, EOFError)

        release2.set()
        t2.join(timeout=2.0)
        assert not t2.is_alive()
        assert outcome2.get("ok") is False
        assert peer2.queue.get(timeout=2.0) is None
        assert peer2.snapshot() == []
    finally:
        client2.close()
        peer2.close()


def test_overflow_does_not_deadlock_when_writer_blocked_on_full_pipe() -> None:
    import os

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin = os.fdopen(in_w, "wb", buffering=0)
    stdout = os.fdopen(out_r, "rb", buffering=0)
    peer_out = os.fdopen(out_w, "wb", buffering=0)
    # Fill the kernel pipe buffer so stdin_fd is genuinely unwritable.
    os.set_blocking(in_w, False)
    chunk = b"F" * 65536
    while True:
        try:
            os.write(in_w, chunk)
        except BlockingIOError:
            break

    client = AcpClient(stdin, stdout, max_frame_bytes=128)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    try:
        outcome: dict[str, bool] = {}

        def _blocked_writer() -> None:
            outcome["ok"] = client.send_permission_result(
                99, {"outcome": {"outcome": "selected", "optionId": "allow"}}
            )

        worker = threading.Thread(target=_blocked_writer, daemon=True)
        worker.start()
        time.sleep(0.05)
        assert worker.is_alive()

        # Trigger frame-size overflow on stdout while writer is blocked on full stdin pipe.
        peer_out.write((b"z" * 200) + b"\n")
        peer_out.flush()

        start = time.monotonic()
        kind, exc = turn.get(timeout=2.0)
        worker.join(timeout=2.0)
        assert time.monotonic() - start < 2.0
        assert kind == "eof"
        assert isinstance(exc, EOFError)
        assert not worker.is_alive()
        assert outcome.get("ok") is False
    finally:
        client.close()
        for handle in (peer_out, stdin, stdout):
            try:
                handle.close()
            except OSError:
                pass
        try:
            os.close(in_r)
        except OSError:
            pass


def test_register_queue_during_in_flight_write_receives_eof_only_after_write_and_stdin_close(
    monkeypatch,
) -> None:
    peer = StdioPeer()
    limit = 256
    client = AcpClient(peer.stdin, peer.stdout, max_frame_bytes=limit)
    events: list[str] = []
    events_lock = threading.Lock()
    in_os_write = threading.Event()
    release_write = threading.Event()
    real_os_write = acp_client.os.write
    target_fd = client._stdin_fd
    assert target_fd >= 0

    def _paused_os_write(fd: int, data) -> int:
        if fd == target_fd and not in_os_write.is_set():
            # Writer holds _write_lock and already passed its final state check;
            # pause immediately before the actual kernel write.
            assert client._write_lock.locked()
            in_os_write.set()
            release_write.wait(timeout=2.0)
            written = real_os_write(fd, data)
            with events_lock:
                events.append("write_done")
            return written
        return real_os_write(fd, data)

    monkeypatch.setattr(acp_client.os, "write", _paused_os_write)
    outcome: dict[str, bool] = {}

    def _writer() -> None:
        assert client.claim_permission(31) is True
        outcome["ok"] = client.send_permission_result(
            31, {"outcome": {"outcome": "selected", "optionId": "allow"}}
        )

    try:
        writer = threading.Thread(target=_writer, daemon=True)
        writer.start()
        assert in_os_write.wait(timeout=2.0)

        # Trigger frame-size overflow while writer is paused inside _write_lock.
        peer.send_bytes((b"w" * 300) + b"\n")

        # Wait until _finish() enters terminating state and blocks on _write_lock.
        deadline = time.monotonic() + 2.0
        while not client._terminating and time.monotonic() < deadline:
            time.sleep(0.005)
        assert client._terminating is True
        assert client._eof_published is False

        # Registering a queue during termination must NOT publish EOF before the
        # paused writer finishes and stdin is closed.
        late_turn: queue.Queue = queue.Queue()
        client.register_queue(late_turn)
        with pytest.raises(queue.Empty):
            late_turn.get(timeout=0.1)
        assert client._stdin_closed is False

        # Release the paused writer: write finishes first, then stdin closes,
        # and only then does late_turn receive ("eof", ...).
        release_write.set()
        kind, exc = late_turn.get(timeout=2.0)
        with events_lock:
            events.append("eof_received")
        writer.join(timeout=2.0)

        assert not writer.is_alive()
        assert kind == "eof"
        assert isinstance(exc, EOFError)
        assert f"{limit} bytes" in str(exc)
        assert outcome.get("ok") is True
        assert client._stdin_closed is True
        assert client._eof_published is True
        assert events == ["write_done", "eof_received"]

        # Exactly one write reached the peer before stdin closed, and zero writes
        # can start after EOF was delivered.
        first_line = peer.queue.get(timeout=2.0)
        assert first_line is not None
        assert json.loads(first_line)["id"] == 31
        assert peer.queue.get(timeout=2.0) is None
        assert client.claim_permission(32) is False
        assert client.send_permission_result(
            32, {"outcome": {"outcome": "selected", "optionId": "allow"}}
        ) is False
        with pytest.raises(ConnectionError):
            client.notify("session/cancel", {})
        assert len(peer.snapshot()) == 1
    finally:
        release_write.set()
        client.close()
        peer.close()
