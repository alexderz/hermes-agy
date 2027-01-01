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
    assert events[2] == ("done", {"stopReason": "end_turn"}, prompt_id)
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
    kind, exc, err_id = turn.get(timeout=2)
    assert kind == "error"
    assert isinstance(exc, AcpRpcError)
    assert err_id == prompt_id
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


def test_concurrent_send_request_tags_done_and_error_with_msg_id(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)

    id1 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "one"}]})
    id2 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "two"}]})
    id3 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "three"}]})
    assert id1 != id2 != id3

    # Resolve out of order with both done and error frames; each carries its own msg_id.
    peer.send({"jsonrpc": "2.0", "id": id1, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10}}})
    peer.send({"jsonrpc": "2.0", "id": id2, "error": {"code": -32000, "message": "superseded"}})
    peer.send({"jsonrpc": "2.0", "id": id3, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 20}}})

    ev1 = turn.get(timeout=2)
    ev2 = turn.get(timeout=2)
    ev3 = turn.get(timeout=2)
    assert ev1 == ("done", {"stopReason": "end_turn", "usage": {"inputTokens": 10}}, id1)
    assert ev2[0] == "error"
    assert isinstance(ev2[1], AcpRpcError)
    assert ev2[1].method == "session/prompt"
    assert ev2[2] == id2
    assert ev3 == ("done", {"stopReason": "end_turn", "usage": {"inputTokens": 20}}, id3)

    # Synchronous request() still uses its 2-tuple waiter cleanly alongside send_request.
    def _reply_sync() -> None:
        while True:
            raw = peer.queue.get(timeout=2)
            assert raw is not None
            msg = json.loads(raw)
            if msg.get("method") == "session/set_model":
                peer.send({"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}})
                return

    threading.Thread(target=_reply_sync, daemon=True).start()
    assert client.request("session/set_model", {"sessionId": "s1", "modelId": "m"}, timeout=2) == {"ok": True}


def test_discard_turn_ids_drops_late_responses_without_emitting(pair) -> None:
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)

    id1 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "one"}]})
    id2 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "two"}]})
    id3 = client.send_request("session/prompt", {"sessionId": "s1", "prompt": [{"type": "text", "text": "three"}]})

    client.discard_turn_ids([id1, id3, None])
    assert id1 not in client._turn_ids
    assert id3 not in client._turn_ids
    assert id1 not in client._methods
    assert id3 not in client._methods
    assert id2 in client._turn_ids

    # Late done and error frames for discarded ids must be silently dropped.
    peer.send({"jsonrpc": "2.0", "id": id1, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 99}}})
    peer.send({"jsonrpc": "2.0", "id": id3, "error": {"code": -32000, "message": "late error"}})
    peer.send({"jsonrpc": "2.0", "id": id2, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 7}}})

    ev = turn.get(timeout=2)
    assert ev == ("done", {"stopReason": "end_turn", "usage": {"inputTokens": 7}}, id2)
    with pytest.raises(queue.Empty):
        turn.get(timeout=0.1)


def test_send_request_enqueues_pre_write_event_before_writing_bytes(pair, monkeypatch) -> None:
    """R4-3: pre_write_event lands on turn_queue strictly before any bytes hit stdin."""
    peer, client = pair
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)

    real_write = client._write_message

    def _racing_write(message: dict) -> bool:
        # Before even writing a single byte to stdin, the pre_write_event MUST already be queued.
        assert not turn.empty()
        ok = real_write(message)
        # Simulate an instant post-write update + done arriving BEFORE send_request returns.
        peer.send({"jsonrpc": "2.0", "method": "session/update", "params": {"chunk": "fast"}})
        peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {"stopReason": "end_turn"}})
        # Wait until the reader thread has enqueued both peer frames behind the boundary.
        deadline = time.monotonic() + 2.0
        while turn.qsize() < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        return ok

    monkeypatch.setattr(client, "_write_message", _racing_write)
    msg_id = client.send_request(
        "session/prompt",
        {"sessionId": "s1", "prompt": [{"type": "text", "text": "steer"}]},
        pre_write_event=("steer_boundary",),
    )
    events = [turn.get(timeout=2.0) for _ in range(3)]
    assert events[0] == ("steer_boundary", msg_id)
    assert events[1] == ("update", {"chunk": "fast"})
    assert events[2] == ("done", {"stopReason": "end_turn"}, msg_id)


def test_write_certainty_distinguishes_pre_write_from_partial_and_flush_failures(
    monkeypatch,
) -> None:
    """R4-4: offset==0 / pre-write failures raise ConnectionError; partial write or post-write flush raises AcpWriteUncertainError."""
    from acp_client import AcpWriteUncertainError

    # Subcase 1: selectable fd fails at offset == 0 -> plain ConnectionError (not uncertain).
    peer1 = StdioPeer()
    client1 = AcpClient(peer1.stdin, peer1.stdout)
    try:
        real_os_write = acp_client.os.write

        def _fail_at_zero(fd: int, data: bytes) -> int:
            if fd == client1._stdin_fd:
                raise BrokenPipeError("broken before first byte")
            return real_os_write(fd, data)

        monkeypatch.setattr(acp_client.os, "write", _fail_at_zero)
        with pytest.raises(ConnectionError) as exc1:
            client1.send_request("session/prompt", {"sessionId": "s1", "prompt": []})
        assert not isinstance(exc1.value, AcpWriteUncertainError)
    finally:
        monkeypatch.undo()
        client1.close()
        peer1.close()

    # Subcase 2: selectable fd fails at offset > 0 (partial write) -> AcpWriteUncertainError.
    peer2 = StdioPeer()
    client2 = AcpClient(peer2.stdin, peer2.stdout)
    try:
        real_os_write = acp_client.os.write
        calls = {"n": 0}

        def _partial_then_fail(fd: int, data: bytes) -> int:
            if fd == client2._stdin_fd:
                calls["n"] += 1
                if calls["n"] == 1:
                    return real_os_write(fd, bytes(data[:4]))
                raise BrokenPipeError("broken mid-frame")
            return real_os_write(fd, data)

        monkeypatch.setattr(acp_client.os, "write", _partial_then_fail)
        with pytest.raises(AcpWriteUncertainError):
            client2.send_request("session/prompt", {"sessionId": "s2", "prompt": []})
        assert calls["n"] == 2
    finally:
        monkeypatch.undo()
        client2.close()
        peer2.close()

    # Subcase 3: non-fd stream where write() succeeds then flush() fails -> AcpWriteUncertainError.
    class _FlushFailStream:
        def __init__(self) -> None:
            self.written: list[Any] = []

        def write(self, data: Any) -> int:
            self.written.append(data)
            return len(data)

        def flush(self) -> None:
            raise BrokenPipeError("flush failed after write")

        def close(self) -> None:
            pass

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    out3 = _BlockingEmptyStdout()
    client3 = AcpClient(_FlushFailStream(), out3)
    try:
        with pytest.raises(AcpWriteUncertainError):
            client3.send_request("session/prompt", {"sessionId": "s3", "prompt": []})
    finally:
        out3.close()
        client3.close()

    # Subcase 4: non-fd stream where write() itself fails -> AcpWriteUncertainError
    # (R5-1: once stdin.write() is invoked, a buffered/file-like writer may have
    # delivered a prefix before raising). Pre-write refusal (stdin already closed)
    # remains plain ConnectionError.
    class _WriteFailStream:
        def write(self, _data: Any) -> int:
            raise BrokenPipeError("pipe closed mid-write")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    out4 = _BlockingEmptyStdout()
    client4 = AcpClient(_WriteFailStream(), out4)
    try:
        with pytest.raises(AcpWriteUncertainError):
            client4.send_request("session/prompt", {"sessionId": "s4", "prompt": []})
        client4.close_stdin()
        with pytest.raises(ConnectionError) as exc4_closed:
            client4.send_request("session/prompt", {"sessionId": "s4", "prompt": []})
        assert not isinstance(exc4_closed.value, AcpWriteUncertainError)
    finally:
        out4.close()
        client4.close()


def test_r5_1_write_stream_certainty_short_writes_and_zero_progress() -> None:
    """R5-1: fallback _write_stream loops on short writes, treats any post-invoke error or zero write as AcpWriteUncertainError, and keeps pre-write refusal as plain ConnectionError."""
    from acp_client import AcpWriteUncertainError

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    # 1. Partial prefix delivered then OSError/BrokenPipeError -> AcpWriteUncertainError.
    class _PrefixThenFailStream:
        def __init__(self) -> None:
            self.delivered = bytearray()
            self.calls = 0

        def write(self, data: bytes) -> int:
            self.calls += 1
            self.delivered.extend(data[:6])
            raise OSError("broken after prefix")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    s1 = _PrefixThenFailStream()
    out1 = _BlockingEmptyStdout()
    c1 = AcpClient(s1, out1)
    try:
        with pytest.raises(AcpWriteUncertainError):
            c1.send_request("session/prompt", {"sessionId": "s1", "prompt": []})
        assert len(s1.delivered) == 6
    finally:
        out1.close()
        c1.close()

    # 2. Short integer writes (bytes mode) loop until entire frame is delivered.
    class _ShortBytesStream:
        def __init__(self) -> None:
            self.buf = bytearray()
            self.write_calls = 0
            self.flushed = 0

        def write(self, data: bytes) -> int:
            self.write_calls += 1
            chunk = data[:5]
            self.buf.extend(chunk)
            return len(chunk)

        def flush(self) -> None:
            self.flushed += 1

        def close(self) -> None:
            pass

    s2 = _ShortBytesStream()
    out2 = _BlockingEmptyStdout()
    c2 = AcpClient(s2, out2)
    try:
        msg_id = c2.send_request("session/prompt", {"sessionId": "s2", "prompt": [{"type": "text", "text": "hello"}]})
        assert s2.write_calls > 1
        assert s2.flushed == 1
        decoded = json.loads(s2.buf.decode("utf-8"))
        assert decoded["id"] == msg_id
        assert decoded["method"] == "session/prompt"
    finally:
        out2.close()
        c2.close()

    # 3. Short integer writes in text mode (detected via .encoding before write) loop cleanly.
    class _ShortTextStream:
        encoding = "utf-8"

        def __init__(self) -> None:
            self.parts: list[str] = []
            self.write_calls = 0

        def write(self, data: Any) -> int:
            if isinstance(data, (bytes, bytearray, memoryview)):
                raise AssertionError("text stream should receive str on first write without TypeError retry")
            self.write_calls += 1
            chunk = data[:7]
            self.parts.append(chunk)
            return len(chunk)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    s3 = _ShortTextStream()
    out3 = _BlockingEmptyStdout()
    c3 = AcpClient(s3, out3)
    try:
        msg_id3 = c3.send_request("session/prompt", {"sessionId": "s3", "prompt": []})
        assert s3.write_calls > 1
        assert json.loads("".join(s3.parts))["id"] == msg_id3
    finally:
        out3.close()
        c3.close()

    # 4. Zero-progress write (returns 0) -> AcpWriteUncertainError.
    class _ZeroWriteStream:
        def write(self, _data: Any) -> int:
            return 0

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    out4 = _BlockingEmptyStdout()
    c4 = AcpClient(_ZeroWriteStream(), out4)
    try:
        with pytest.raises(AcpWriteUncertainError):
            c4.send_request("session/prompt", {"sessionId": "s4", "prompt": []})
    finally:
        out4.close()
        c4.close()

    # 5. Stream returning None from write() -> AcpWriteUncertainError (never treated as success).
    class _NoneReturnStream:
        def write(self, _data: bytes) -> None:
            return None

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    s5 = _NoneReturnStream()
    out5 = _BlockingEmptyStdout()
    c5 = AcpClient(s5, out5)
    try:
        with pytest.raises(AcpWriteUncertainError):
            c5.send_request("session/prompt", {"sessionId": "s5", "prompt": []})
    finally:
        out5.close()
        c5.close()


def test_r5_3_selectable_write_wakes_on_cancel_event_and_respects_write_timeout() -> None:
    """R5-3: _write_selectable wakes immediately on cancel_event + wake_writer(), honors write_timeout, and runs on_allocated outside _lock."""
    import os
    from acp_client import AcpWriteUncertainError

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin = os.fdopen(in_w, "wb", buffering=0)
    stdout = os.fdopen(out_r, "rb", buffering=0)
    peer_out = os.fdopen(out_w, "wb", buffering=0)
    os.set_blocking(in_r, False)
    os.set_blocking(in_w, False)

    # Fill the kernel pipe buffer so stdin_fd is genuinely non-writable.
    filler = b"X" * 65536
    while True:
        try:
            os.write(in_w, filler)
        except BlockingIOError:
            break

    client = AcpClient(stdin, stdout)
    turn: queue.Queue = queue.Queue()
    client.register_queue(turn)
    try:
        # Subcase A: on_allocated runs outside client._lock, before pre_write_event,
        # and raising inside on_allocated cleans up msg_id without writing.
        seen_lock_state: list[bool] = []
        allocated_ids: list[Any] = []

        class _AbortAlloc(RuntimeError):
            pass

        def _aborting_alloc(mid: Any) -> None:
            seen_lock_state.append(client._lock.locked())
            allocated_ids.append(mid)
            raise _AbortAlloc("refused before write")

        with pytest.raises(_AbortAlloc):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-abort", "prompt": []},
                pre_write_event=("steer_boundary",),
                on_allocated=_aborting_alloc,
            )
        assert seen_lock_state == [False]
        assert allocated_ids
        assert allocated_ids[0] not in client._turn_ids
        assert allocated_ids[0] not in client._methods
        assert turn.empty()

        # Subcase B: blocked selectable write wakes immediately on cancel_event + wake_writer().
        cancel_ev = threading.Event()
        entered_alloc = threading.Event()
        box: dict[str, Any] = {}

        def _blocked_send() -> None:
            try:
                box["id"] = client.send_request(
                    "session/prompt",
                    {"sessionId": "s-cancel", "prompt": [{"type": "text", "text": "blocked"}]},
                    pre_write_event=("steer_boundary",),
                    on_allocated=lambda _mid: entered_alloc.set(),
                    cancel_event=cancel_ev,
                    write_timeout=10.0,
                )
            except BaseException as exc:
                box["exc"] = exc

        worker = threading.Thread(target=_blocked_send, daemon=True)
        worker.start()
        assert entered_alloc.wait(timeout=2.0)
        time.sleep(0.05)
        assert worker.is_alive()

        t0 = time.monotonic()
        cancel_ev.set()
        client.wake_writer()
        worker.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not worker.is_alive()
        assert elapsed < 0.5, f"wake_writer took {elapsed:.2f}s"
        assert isinstance(box.get("exc"), ConnectionError)
        assert not isinstance(box.get("exc"), AcpWriteUncertainError)
        assert not client._turn_ids

        # Subcase C: write_timeout bounds a full-pipe write even without cancel_event.
        t1 = time.monotonic()
        with pytest.raises(ConnectionError) as timeout_exc:
            client.send_request(
                "session/prompt",
                {"sessionId": "s-timeout", "prompt": []},
                write_timeout=0.15,
            )
        timeout_elapsed = time.monotonic() - t1
        assert not isinstance(timeout_exc.value, AcpWriteUncertainError)
        assert 0.1 <= timeout_elapsed < 1.0
        assert not client._turn_ids

        # Subcase D: draining the pipe afterwards allows a fresh request to succeed
        # (proving stale wake bytes on _write_wake_r were drained cleanly).
        while True:
            try:
                if not os.read(in_r, 65536):
                    break
            except BlockingIOError:
                break
        ok_id = client.send_request(
            "session/prompt",
            {"sessionId": "s-after-drain", "prompt": []},
            write_timeout=2.0,
        )
        assert ok_id in client._turn_ids
        raw = os.read(in_r, 65536)
        assert json.loads(raw.decode("utf-8"))["id"] == ok_id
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


def test_r6_1_frame_lock_bounded_and_permission_write_cancellable() -> None:
    """R6-1: _frame_lock acquisition shares the single write deadline, and send_permission_result is bounded and wakes on turn cancel_event."""
    import os

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin = os.fdopen(in_w, "wb", buffering=0)
    stdout = os.fdopen(out_r, "rb", buffering=0)
    peer_out = os.fdopen(out_w, "wb", buffering=0)
    os.set_blocking(in_r, False)
    os.set_blocking(in_w, False)

    filler = b"P" * 65536
    while True:
        try:
            os.write(in_w, filler)
        except BlockingIOError:
            break

    client = AcpClient(stdin, stdout)
    turn_cancel = threading.Event()
    client.set_turn_cancel_event(turn_cancel)
    try:
        perm_result: dict[str, Any] = {}

        def _perm_worker() -> None:
            perm_result["ok"] = client.send_permission_result(
                77, {"outcome": {"outcome": "selected", "optionId": "allow"}}
            )

        t_perm = threading.Thread(target=_perm_worker, daemon=True)
        t_perm.start()
        # Wait until _frame_lock is actually held by the blocked permission worker.
        wait_deadline = time.monotonic() + 2.0
        while not client._frame_lock.locked():
            assert time.monotonic() < wait_deadline
            time.sleep(0.01)

        # A concurrent bounded notify() must respect its write_timeout even while
        # another thread holds _frame_lock (never hanging indefinitely on _frame_lock).
        t0 = time.monotonic()
        with pytest.raises(ConnectionError):
            client.notify(
                "session/cancel",
                {"sessionId": "s-r6-1"},
                write_timeout=0.15,
            )
        notify_elapsed = time.monotonic() - t0
        assert 0.1 <= notify_elapsed < 0.8, f"bounded notify took {notify_elapsed:.2f}s"

        # Now fire the turn cancel_event + wake_writer(): the blocked permission
        # worker must abort immediately and release _frame_lock.
        t1 = time.monotonic()
        turn_cancel.set()
        client.wake_writer()
        t_perm.join(timeout=2.0)
        cancel_elapsed = time.monotonic() - t1
        assert not t_perm.is_alive()
        assert cancel_elapsed < 0.5, f"permission cancel wake took {cancel_elapsed:.2f}s"
        assert perm_result.get("ok") is False
        assert not client._frame_lock.locked()

        # Clearing turn cancel event and calling send_permission_result with a short
        # explicit write_timeout must still finish within its bound even without cancel.
        client.set_turn_cancel_event(None)
        t2 = time.monotonic()
        ok_bounded = client.send_permission_result(
            78,
            {"outcome": {"outcome": "cancelled"}},
            write_timeout=0.15,
        )
        perm_timeout_elapsed = time.monotonic() - t2
        assert ok_bounded is False
        assert 0.1 <= perm_timeout_elapsed < 0.8
    finally:
        client.set_turn_cancel_event(None)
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


def test_r6_4_write_stream_strict_certainty_contract() -> None:
    """R6-4: fallback _write_stream rejects None/bool/non-int/out-of-range counts, does not retry TypeError, and classifies all post-write/flush errors as AcpWriteUncertainError."""
    import io
    from acp_client import AcpWriteUncertainError

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    # 1. None without consuming data -> AcpWriteUncertainError (NOT success).
    class _DropNoneStream:
        def __init__(self) -> None:
            self.calls = 0

        def write(self, _data: Any) -> None:
            self.calls += 1
            return None

    s_none = _DropNoneStream()
    out1 = _BlockingEmptyStdout()
    c1 = AcpClient(s_none, out1)
    try:
        with pytest.raises(AcpWriteUncertainError):
            c1.send_request("session/prompt", {"sessionId": "s1", "prompt": []})
        assert s_none.calls == 1
    finally:
        out1.close()
        c1.close()

    # 2. Invalid return counts (True, False, over-length, negative, string) -> AcpWriteUncertainError.
    for bad_ret in (True, False, 999999, -1, "ok"):
        class _BadRetStream:
            def __init__(self, ret: Any) -> None:
                self._ret = ret

            def write(self, _data: Any) -> Any:
                return self._ret

        out_bad = _BlockingEmptyStdout()
        c_bad = AcpClient(_BadRetStream(bad_ret), out_bad)
        try:
            with pytest.raises(AcpWriteUncertainError):
                c_bad.send_request("session/prompt", {"sessionId": "s-bad", "prompt": []})
        finally:
            out_bad.close()
            c_bad.close()

    # 3. Prefix accepted then RuntimeError or TypeError -> AcpWriteUncertainError, single call (no TypeError retry!).
    for exc_cls in (RuntimeError, TypeError):
        class _PrefixThenExcStream:
            def __init__(self, err_type: type[Exception]) -> None:
                self._err_type = err_type
                self.calls = 0
                self.delivered = bytearray()

            def write(self, data: bytes) -> int:
                self.calls += 1
                self.delivered.extend(data[:4])
                raise self._err_type("boom after prefix")

        s_err = _PrefixThenExcStream(exc_cls)
        out_err = _BlockingEmptyStdout()
        c_err = AcpClient(s_err, out_err)
        try:
            with pytest.raises(AcpWriteUncertainError):
                c_err.send_request("session/prompt", {"sessionId": "s-err", "prompt": []})
            assert s_err.calls == 1
            assert len(s_err.delivered) == 4
        finally:
            out_err.close()
            c_err.close()

    # 4. flush() raising unexpected RuntimeError after full write -> AcpWriteUncertainError.
    class _FlushRuntimeErrorStream:
        def __init__(self) -> None:
            self.buf = bytearray()

        def write(self, data: bytes) -> int:
            self.buf.extend(data)
            return len(data)

        def flush(self) -> None:
            raise RuntimeError("flush boom after full delivery")

    s_flush = _FlushRuntimeErrorStream()
    out_fl = _BlockingEmptyStdout()
    c_fl = AcpClient(s_flush, out_fl)
    try:
        with pytest.raises(AcpWriteUncertainError):
            c_fl.send_request("session/prompt", {"sessionId": "s-fl", "prompt": []})
        assert s_flush.buf.endswith(b"\n")
    finally:
        out_fl.close()
        c_fl.close()

    # 5. Standard io.StringIO (TextIOBase) receives text directly on first call and succeeds.
    s_txt = io.StringIO()
    out_txt = _BlockingEmptyStdout()
    c_txt = AcpClient(s_txt, out_txt)
    try:
        mid = c_txt.send_request("session/prompt", {"sessionId": "s-txt", "prompt": []})
        assert json.loads(s_txt.getvalue())["id"] == mid
    finally:
        out_txt.close()
        c_txt.close()


def test_r7_1_fallback_repeated_short_writes_respect_deadline_and_cancel() -> None:
    """R7-1: fallback _write_stream checks deadline and cancel_event between short writes, raises AcpWriteUncertainError, and retires transport."""
    from acp_client import AcpWriteUncertainError

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    # Subcase A: 1-byte short writes with a per-write delay hit write_timeout mid-frame.
    class _SlowShortWriteStream:
        def __init__(self, delay: float = 0.025) -> None:
            self._delay = delay
            self.written = bytearray()
            self.calls = 0
            self.flushed = 0

        def write(self, data: bytes) -> int:
            self.calls += 1
            self.written.extend(data[:1])
            time.sleep(self._delay)
            return 1

        def flush(self) -> None:
            self.flushed += 1

    s_deadline = _SlowShortWriteStream(delay=0.025)
    out_d = _BlockingEmptyStdout()
    c_d = AcpClient(s_deadline, out_d)
    try:
        t0 = time.monotonic()
        with pytest.raises(AcpWriteUncertainError):
            c_d.send_request(
                "session/prompt",
                {"sessionId": "s-r7-short-deadline", "prompt": [{"type": "text", "text": "slow short write payload"}]},
                write_timeout=0.12,
            )
        elapsed = time.monotonic() - t0
        assert 0.08 <= elapsed < 0.7, f"short-write deadline took {elapsed:.2f}s"
        assert s_deadline.calls >= 1
        assert s_deadline.flushed == 0
        assert c_d.transport_retired is True
        assert c_d._fallback_abandoned is True
        assert not c_d._frame_lock.locked()
        assert not c_d._write_lock.locked()

        # Permanently retired: subsequent writes fail fast without touching stdin.
        calls_after_abort = s_deadline.calls
        assert c_d._write_message({"jsonrpc": "2.0", "method": "noop"}) is False
        with pytest.raises(ConnectionError) as post_exc:
            c_d.send_request("session/prompt", {"sessionId": "s-r7-short-deadline", "prompt": []})
        assert not isinstance(post_exc.value, AcpWriteUncertainError)
        # Allow any in-flight 25ms sleep to settle, then verify no further frame writes occur.
        time.sleep(0.05)
        assert s_deadline.calls <= calls_after_abort + 1
    finally:
        out_d.close()
        t_close = time.monotonic()
        c_d.close()
        assert time.monotonic() - t_close < 0.5

    # Subcase B: 1-byte short writes abort promptly when cancel_event fires mid-frame.
    class _CancelShortWriteStream:
        def __init__(self) -> None:
            self.first_byte = threading.Event()
            self.calls = 0
            self.flushed = 0

        def write(self, data: bytes) -> int:
            self.calls += 1
            if self.calls == 1:
                self.first_byte.set()
            time.sleep(0.02)
            return 1

        def flush(self) -> None:
            self.flushed += 1

    s_cancel = _CancelShortWriteStream()
    out_c = _BlockingEmptyStdout()
    c_c = AcpClient(s_cancel, out_c)
    cancel_ev = threading.Event()
    box: dict[str, Any] = {}
    try:
        def _send() -> None:
            try:
                c_c.send_request(
                    "session/prompt",
                    {"sessionId": "s-r7-short-cancel", "prompt": [{"type": "text", "text": "cancel short write payload"}]},
                    cancel_event=cancel_ev,
                    write_timeout=5.0,
                )
            except BaseException as exc:
                box["exc"] = exc

        worker = threading.Thread(target=_send, daemon=True)
        worker.start()
        assert s_cancel.first_byte.wait(timeout=2.0)
        t1 = time.monotonic()
        cancel_ev.set()
        c_c.wake_writer()
        worker.join(timeout=2.0)
        cancel_elapsed = time.monotonic() - t1
        assert not worker.is_alive()
        assert cancel_elapsed < 0.5, f"short-write cancel took {cancel_elapsed:.2f}s"
        assert isinstance(box.get("exc"), AcpWriteUncertainError)
        assert s_cancel.flushed == 0
        assert c_c.transport_retired is True
        assert c_c._fallback_abandoned is True
        assert c_c._write_message({"jsonrpc": "2.0", "method": "noop"}) is False
    finally:
        out_c.close()
        t_close = time.monotonic()
        c_c.close()
        assert time.monotonic() - t_close < 0.5


def test_r7_1_fallback_blocked_flush_aborts_within_deadline_and_retires_transport() -> None:
    """R7-1: fallback stream blocking indefinitely inside flush() aborts within write_timeout, retires transport, and lets close() complete without hanging."""
    from acp_client import AcpWriteUncertainError

    class _BlockingEmptyStdout:
        def __init__(self) -> None:
            self.closed = threading.Event()

        def read(self, _n: int = 4096) -> bytes:
            self.closed.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed.set()

    class _IndefiniteFlushStream:
        def __init__(self) -> None:
            self.write_calls = 0
            self.flush_entered = threading.Event()
            self.release_flush = threading.Event()
            self.close_calls = 0

        def write(self, data: bytes) -> int:
            self.write_calls += 1
            return len(data)

        def flush(self) -> None:
            self.flush_entered.set()
            self.release_flush.wait(timeout=30.0)

        def close(self) -> None:
            self.close_calls += 1

    stream = _IndefiniteFlushStream()
    out = _BlockingEmptyStdout()
    client = AcpClient(stream, out)
    try:
        t0 = time.monotonic()
        with pytest.raises(AcpWriteUncertainError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-r7-flush", "prompt": [{"type": "text", "text": "blocked flush"}]},
                write_timeout=0.15,
            )
        elapsed = time.monotonic() - t0
        assert 0.10 <= elapsed < 0.8, f"blocked flush abort took {elapsed:.2f}s"
        assert stream.flush_entered.is_set()
        assert client.transport_retired is True
        assert client._fallback_abandoned is True
        assert not client._frame_lock.locked()
        assert not client._write_lock.locked()

        # Future writes fail fast immediately without acquiring locks or invoking write().
        assert client._write_message({"jsonrpc": "2.0", "method": "noop"}) is False
        with pytest.raises(ConnectionError) as post_notify:
            client.notify("session/cancel", {"sessionId": "s-r7-flush"}, write_timeout=0.5)
        assert not isinstance(post_notify.value, AcpWriteUncertainError)
        assert stream.write_calls == 1

        # client.close() completes promptly while flush() is still blocked on the abandoned worker.
        out.close()
        t_close = time.monotonic()
        client.close()
        close_elapsed = time.monotonic() - t_close
        assert close_elapsed < 0.5, f"client.close() took {close_elapsed:.2f}s"
        assert stream.close_calls == 0
    finally:
        stream.release_flush.set()
        out.close()
        client.close()


def test_consume_same_chunk_buffers_trailing_update_before_waking_waiter(pair) -> None:
    peer, client = pair
    events: list[tuple] = []

    class _SeqIdle:
        def __call__(self, _kind: str, _payload: dict) -> None:
            pass

        def buffer_update_seq(self, payload: dict, rx_seq: int) -> None:
            events.append(("buffer", rx_seq, payload))

        def drain(self) -> None:
            events.append(("drain", client.update_rx_seq))

    client.set_idle_handler(_SeqIdle())
    result_box: list[tuple[dict, int]] = []

    def _call() -> None:
        result_box.append(client.request_with_seq("session/set_config_option", {"configId": "mode"}, timeout=2))

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    raw = peer.queue.get(timeout=2)
    assert raw is not None
    req = json.loads(raw)
    # Deliver RPC reply and trailing unsafe update in the exact same chunk.
    chunk = (
        json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {"configOptions": [{"id": "mode", "currentValue": "default"}]}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}}})
        + "\n"
    ).encode("utf-8")
    peer._out_w_raw(chunk) if hasattr(peer, "_out_w_raw") else client._consume(bytearray(chunk))
    t.join(timeout=2)
    assert len(result_box) == 1
    body, reply_seq = result_box[0]
    assert body == {"configOptions": [{"id": "mode", "currentValue": "default"}]}
    assert reply_seq >= 1
    assert client.update_rx_seq > reply_seq
    assert events[0][0] == "buffer"
    assert events[0][1] == client.update_rx_seq
    assert events[1] == ("drain", client.update_rx_seq)


def test_send_request_require_update_seq_aborts_zero_bytes_on_pipe_and_stream() -> None:
    import os

    # 1) Selectable OS pipe: update arrives during on_allocated AND during _frame_lock contention.
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_stream = os.fdopen(in_w, "wb", buffering=0)
    out_stream = os.fdopen(out_r, "rb", buffering=0)
    client = AcpClient(in_stream, out_stream, version="1.2.3")
    try:
        turn_q: queue.Queue = queue.Queue()
        client.register_queue(turn_q)
        snap = client.update_rx_seq

        def _alloc(_msg_id: int) -> None:
            upd = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}},
            }).encode("utf-8") + b"\n"
            os.write(out_w, upd)
            item = turn_q.get(timeout=2)
            assert item[0] == "update"

        with pytest.raises(acp_client.AcpUpdateSeqChangedError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s1", "prompt": [{"type": "text", "text": "x"}]},
                on_allocated=_alloc,
                require_update_seq=snap,
                write_timeout=2.0,
            )
        # Zero bytes reached the pipe; reader/transport remain healthy.
        import select
        ready, _, _ = select.select([in_r], [], [], 0.0)
        assert ready == []
        assert client.transport_retired is False

        # Contention window: hold _frame_lock while a new update arrives.
        snap2 = client.update_rx_seq
        entered = threading.Event()
        err_box: list[BaseException] = []

        def _contend() -> None:
            entered.set()
            try:
                client.send_request(
                    "session/prompt",
                    {"sessionId": "s1", "prompt": [{"type": "text", "text": "y"}]},
                    require_update_seq=snap2,
                    write_timeout=2.0,
                )
            except BaseException as exc:
                err_box.append(exc)

        client._frame_lock.acquire()
        try:
            t = threading.Thread(target=_contend, daemon=True)
            t.start()
            assert entered.wait(timeout=2)
            upd2 = json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}},
            }).encode("utf-8") + b"\n"
            os.write(out_w, upd2)
            item2 = turn_q.get(timeout=2)
            assert item2[0] == "update"
        finally:
            client._frame_lock.release()
        t.join(timeout=2)
        assert len(err_box) == 1
        assert isinstance(err_box[0], acp_client.AcpUpdateSeqChangedError)
        ready, _, _ = select.select([in_r], [], [], 0.0)
        assert ready == []
        assert client.transport_retired is False
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)

    # 2) Fallback in-memory stream (no fileno): zero bytes written, transport NOT retired.
    class _MemIn:
        def __init__(self) -> None:
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _MemOut:
        def __init__(self) -> None:
            self._q: queue.Queue[bytes] = queue.Queue()

        def read(self, _n: int) -> bytes:
            return self._q.get()

        def push(self, data: bytes) -> None:
            self._q.put(data)

        def close(self) -> None:
            self._q.put(b"")

    mem_in = _MemIn()
    mem_out = _MemOut()
    mclient = AcpClient(mem_in, mem_out, version="1.2.3")
    try:
        mq: queue.Queue = queue.Queue()
        mclient.register_queue(mq)
        msnap = mclient.update_rx_seq

        def _malloc(_mid: int) -> None:
            raise AssertionError("on_allocated must not run on non-atomic fallback transport")

        with pytest.raises(RuntimeError):
            mclient.send_request(
                "session/prompt",
                {"sessionId": "s2", "prompt": [{"type": "text", "text": "z"}]},
                on_allocated=_malloc,
                require_update_seq=msnap,
                write_timeout=2.0,
            )
        with pytest.raises(RuntimeError):
            mclient._write_message(
                {"jsonrpc": "2.0", "id": 999, "method": "session/prompt", "params": {}},
                require_update_seq=msnap,
                write_timeout=2.0,
            )
        assert mem_in.writes == []
        assert mclient.transport_retired is False
    finally:
        mclient.close()


def test_normal_request_and_update_shape_remain_compatible(pair) -> None:
    peer, client = pair
    q: queue.Queue = queue.Queue()
    client.register_queue(q)
    peer.send({"jsonrpc": "2.0", "method": "session/update", "params": {"text": "ok"}})
    ev = q.get(timeout=2)
    assert ev == ("update", {"text": "ok"})

    def _reply() -> None:
        raw = peer.queue.get(timeout=2)
        assert raw is not None
        msg = json.loads(raw)
        peer.send({"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}})

    threading.Thread(target=_reply, daemon=True).start()
    assert client.request("ping", {}, timeout=2) == {"ok": True}


def test_r5_b2_real_pipe_single_and_multi_frame_read_to_write_handoff() -> None:
    import os
    import select

    def _pipe_pair():
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        in_s = os.fdopen(in_w, "wb", buffering=0)
        out_s = os.fdopen(out_r, "rb", buffering=0)
        c = AcpClient(in_s, out_s, version="1.2.3")
        return in_r, out_w, c

    # 1) Single-frame read gap (P1a): complete unsafe update already returned by os.read,
    #    paused immediately before _consume runs. Writer with require_update_seq=0 must
    #    NOT write a single byte of session/prompt to the pipe.
    in_r, out_w, client = _pipe_pair()
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        consume_entered = threading.Event()
        release_consume = threading.Event()
        orig_consume = client._consume

        def _paused_consume(buf: bytearray, *args, **kwargs) -> None:
            if b"accept-edits" in buf and not consume_entered.is_set():
                consume_entered.set()
                release_consume.wait(timeout=3.0)
            return orig_consume(buf, *args, **kwargs)

        client._consume = _paused_consume  # type: ignore[method-assign]
        frame = (
            json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}},
            })
            + "\n"
        ).encode("utf-8")
        os.write(out_w, frame)
        assert consume_entered.wait(timeout=3.0)

        writer_err: list[BaseException] = []
        writer_ok: list[int] = []
        try:
            writer_ok.append(
                client.send_request(
                    "session/prompt",
                    {"sessionId": "s-p1a", "prompt": [{"type": "text", "text": "x"}]},
                    require_update_seq=0,
                    write_timeout=1.0,
                )
            )
        except BaseException as exc:
            writer_err.append(exc)
        finally:
            release_consume.set()

        ready, _, _ = select.select([in_r], [], [], 0.0)
        assert ready == [], "prompt bytes leaked to pipe after os.read returned unsafe update"
        assert writer_ok == []
        assert len(writer_err) == 1
        assert isinstance(writer_err[0], acp_client.AcpUpdateSeqChangedError)
        assert tq.get(timeout=2.0)[0] == "update"
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)

    # 2) Multi-frame chunk (P1b): [usage_update, current_mode_update("accept-edits")] in ONE
    #    os.read chunk. Writer must NOT slip between frame 0 and frame 1.
    in_r, out_w, client = _pipe_pair()
    try:
        tq2: queue.Queue = queue.Queue()
        client.register_queue(tq2)
        chunk = (
            json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "usage_update", "used": 1, "size": 100}},
            })
            + "\n"
            + json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "current_mode_update", "currentModeId": "accept-edits"}},
            })
            + "\n"
        ).encode("utf-8")
        hit_first = threading.Event()
        release_first = threading.Event()
        orig_on_msg = client._on_message

        def _pause_between(msg: dict, *args, **kwargs) -> None:
            orig_on_msg(msg, *args, **kwargs)
            if (
                msg.get("params", {}).get("update", {}).get("sessionUpdate") == "usage_update"
                and not hit_first.is_set()
            ):
                hit_first.set()
                release_first.wait(timeout=3.0)

        client._on_message = _pause_between  # type: ignore[method-assign]
        os.write(out_w, chunk)
        assert hit_first.wait(timeout=3.0)
        writer_ok2: list[int] = []
        writer_err2: list[BaseException] = []
        try:
            writer_ok2.append(
                client.send_request(
                    "session/prompt",
                    {"sessionId": "s-p1b", "prompt": [{"type": "text", "text": "x"}]},
                    require_update_seq=client.update_rx_seq,
                    write_timeout=1.0,
                )
            )
        except BaseException as exc:
            writer_err2.append(exc)
        finally:
            release_first.set()

        ready, _, _ = select.select([in_r], [], [], 0.0)
        assert ready == [], "prompt bytes leaked between frames of a single os.read chunk"
        assert writer_ok2 == []
        assert len(writer_err2) == 1
        assert isinstance(writer_err2[0], acp_client.AcpUpdateSeqChangedError)
        got = [tq2.get(timeout=2.0), tq2.get(timeout=2.0)]
        assert [g[0] for g in got] == ["update", "update"]
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


def test_r5_b2_incomplete_frame_does_not_block_and_n6_rejects_combo() -> None:
    import os
    import select

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_s = os.fdopen(in_w, "wb", buffering=0)
    out_s = os.fdopen(out_r, "rb", buffering=0)
    client = AcpClient(in_s, out_s, version="1.2.3")
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        # Incomplete frame (no newline) must NOT hold up the sender.
        os.write(out_w, b'{"jsonrpc":"2.0","method":"session/update"')
        msg_id = client.send_request(
            "session/prompt",
            {"sessionId": "s-partial", "prompt": [{"type": "text", "text": "ok"}]},
            require_update_seq=0,
            write_timeout=1.0,
        )
        assert msg_id >= 1
        ready, _, _ = select.select([in_r], [], [], 1.0)
        assert ready != []

        # N6: combining pre_write_event with require_update_seq raises ValueError.
        with pytest.raises(ValueError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-n6", "prompt": [{"type": "text", "text": "bad"}]},
                pre_write_event=("pre",),
                require_update_seq=0,
            )
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


def test_r5_n3_fallback_stream_reports_no_atomic_handoff() -> None:
    class _MemIn:
        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _MemOut:
        def __init__(self) -> None:
            self._q: queue.Queue[bytes] = queue.Queue()

        def read(self, _n: int) -> bytes:
            return self._q.get()

        def close(self) -> None:
            self._q.put(b"")

    client = AcpClient(_MemIn(), _MemOut(), version="1.2.3")
    try:
        assert client.has_atomic_rx_write_handoff is False
    finally:
        client.close()


def test_r5_n5_consume_wakes_deferred_waiters_on_batch_exception(pair) -> None:
    _peer, client = pair
    waiter: queue.Queue = queue.Queue(maxsize=1)
    with client._lock:
        client._pending[99] = waiter
        client._methods[99] = "ping"
    # Second frame triggers an error inside _on_message via monkeypatch.
    orig_on_msg = client._on_message
    calls = {"n": 0}

    def _boom(msg: dict, *args, **kwargs) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return orig_on_msg(msg, *args, **kwargs)

    client._on_message = _boom  # type: ignore[method-assign]
    raw = (
        json.dumps({"jsonrpc": "2.0", "id": 99, "result": {"ok": True}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"text": "x"}})
        + "\n"
    ).encode("utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        client._consume(bytearray(raw))
    item = waiter.get(timeout=1.0)
    assert item[0] == "done" and item[1] == {"ok": True}


def test_r5_b2_wait_for_rx_idle_no_deadlock_with_permission_and_eof() -> None:
    import os

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_s = os.fdopen(in_w, "wb", buffering=0)
    out_s = os.fdopen(out_r, "rb", buffering=0)
    client = AcpClient(in_s, out_s, version="1.2.3")
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        consume_entered = threading.Event()
        release_consume = threading.Event()
        orig_consume = client._consume

        def _paused(buf: bytearray, *args, **kwargs) -> None:
            if b"usage_update" in buf and not consume_entered.is_set():
                consume_entered.set()
                release_consume.wait(timeout=3.0)
            return orig_consume(buf, *args, **kwargs)

        client._consume = _paused  # type: ignore[method-assign]
        frame = (
            json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"update": {"sessionUpdate": "usage_update", "used": 2, "size": 100}},
            })
            + "\n"
        ).encode("utf-8")
        os.write(out_w, frame)
        assert consume_entered.wait(timeout=3.0)

        # Writer waiting for rx idle holds NO write locks, so permission reply succeeds immediately.
        wait_done = threading.Event()
        wait_result: list[bool] = []

        def _waiter() -> None:
            wait_result.append(client.wait_for_rx_idle(deadline=time.monotonic() + 3.0))
            wait_done.set()

        wt = threading.Thread(target=_waiter, daemon=True)
        wt.start()
        assert client.send_permission_result(
            77,
            {"outcome": {"outcome": "cancelled"}},
            write_timeout=1.0,
        ) is True
        release_consume.set()
        assert wait_done.wait(timeout=2.0)
        assert wait_result == [True]
        assert tq.get(timeout=2.0)[0] == "update"
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


def _r6_pipe_client(max_frame_bytes: int = acp_client.MAX_FRAME_BYTES):
    import os

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_s = os.fdopen(in_w, "wb", buffering=0)
    out_s = os.fdopen(out_r, "rb", buffering=0)
    client = AcpClient(in_s, out_s, version="1.2.3", max_frame_bytes=max_frame_bytes)
    assert client.has_atomic_rx_write_handoff is True
    assert getattr(client._on_message, "__func__", None) is acp_client._ORIG_ON_MESSAGE
    assert getattr(client._read_chunk, "__func__", None) is acp_client._ORIG_READ_CHUNK
    return in_r, out_w, client


def _r6_accept_edits_frame() -> bytes:
    return (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "current_mode_update",
                        "currentModeId": "accept-edits",
                    }
                },
            },
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _r6_usage_frame(used: int) -> bytes:
    return (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {"sessionUpdate": "usage_update", "used": used, "size": 1000}
                },
            },
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _r6_read_all_available(fd: int) -> bytes:
    import os
    import select

    chunks: list[bytes] = []
    while True:
        ready, _, _ = select.select([fd], [], [], 0.0)
        if not ready:
            break
        try:
            data = os.read(fd, 65536)
        except OSError:
            break
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


def _r6_race_until_finish(
    client: AcpClient,
    in_r: int,
    trigger,
    *,
    session_id: str,
    require_seq: int = 0,
    pause_consume_on: bytes | None = None,
) -> tuple[bytes, bytes, list[int], list[BaseException]]:
    """Gate ``_finish`` before its body and race a guarded send through shutdown."""
    finish_entered = threading.Event()
    release_finish = threading.Event()
    orig_finish = client._finish
    pause_consume = threading.Event()
    release_consume = threading.Event()
    orig_consume = client._consume

    def _paused_finish(exc: BaseException) -> None:
        finish_entered.set()
        assert release_finish.wait(timeout=3.0), "timed out waiting to release _finish gate"
        return orig_finish(exc)

    def _paused_consume(buf: bytearray, *args, **kwargs) -> None:
        if pause_consume_on is not None and pause_consume_on in buf and not pause_consume.is_set():
            pause_consume.set()
            assert release_consume.wait(timeout=3.0), "timed out waiting to release _consume gate"
        return orig_consume(buf, *args, **kwargs)

    client._finish = _paused_finish  # type: ignore[method-assign]
    if pause_consume_on is not None:
        client._consume = _paused_consume  # type: ignore[method-assign]

    w_ok: list[int] = []
    w_err: list[BaseException] = []
    attempt_done = threading.Event()

    def _try_write() -> None:
        try:
            for _ in range(2):
                try:
                    w_ok.append(
                        client.send_request(
                            "session/prompt",
                            {"sessionId": session_id, "prompt": [{"type": "text", "text": "race"}]},
                            require_update_seq=require_seq,
                            write_timeout=1.0,
                        )
                    )
                    return
                except acp_client.AcpUpdateSeqChangedError:
                    release_consume.set()
                    client.wait_for_rx_idle(deadline=time.monotonic() + 2.0)
                except BaseException as exc:
                    w_err.append(exc)
                    return
        finally:
            attempt_done.set()

    try:
        trigger()
        if pause_consume_on is not None:
            assert pause_consume.wait(timeout=2.0)
        else:
            assert finish_entered.wait(timeout=2.0)
        wt = threading.Thread(target=_try_write, daemon=True)
        wt.start()
        if pause_consume_on is not None:
            assert finish_entered.wait(timeout=2.0) or attempt_done.is_set()
        # Event-driven wait: observe completion of the guarded write attempt (leak or
        # refusal) strictly while _finish is still held before its body (no sleep/window).
        assert attempt_done.wait(timeout=3.0)
        leaked_before_finish = _r6_read_all_available(in_r)
        release_finish.set()
        wt.join(timeout=3.0)
        assert not wt.is_alive()
        leaked_after_finish = _r6_read_all_available(in_r)
        return leaked_before_finish, leaked_after_finish, w_ok, w_err
    finally:
        release_consume.set()
        release_finish.set()


def test_r6_e2a_terminal_chunk_with_newline_and_unsafe_update_leaks_zero_bytes(
    monkeypatch,
) -> None:
    import os

    # max_frame_bytes=200 => read_size=201.
    # Write 1: 200 non-newline bytes (valid incomplete fragment; must NOT block writer).
    # Write 2: b"X\n" + complete accept-edits update (146 bytes <= 201 in one os.read).
    in_r, out_w, client = _r6_pipe_client(max_frame_bytes=200)
    real_read = os.read
    reads: list[tuple[int, int]] = []
    first_read_done = threading.Event()
    second_read_done = threading.Event()

    def _spy_read(fd: int, n: int) -> bytes:
        data = real_read(fd, n)
        if fd == client._stdout.fileno():
            reads.append((n, len(data)))
            if len(reads) == 1:
                first_read_done.set()
            elif len(reads) == 2:
                second_read_done.set()
        return data

    monkeypatch.setattr(acp_client.os, "read", _spy_read)
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        os.write(out_w, b"A" * 200)
        assert first_read_done.wait(timeout=2.0)
        assert reads == [(201, 200)]

        unsafe = _r6_accept_edits_frame()
        payload2 = b"X\n" + unsafe
        assert len(payload2) <= 201

        def _trigger() -> None:
            os.write(out_w, payload2)
            assert second_read_done.wait(timeout=2.0)

        leaked_before, leaked_after, w_ok, w_err = _r6_race_until_finish(
            client, in_r, _trigger, session_id="s-e2a", pause_consume_on=b"accept-edits"
        )
        assert leaked_before == b"", f"leaked before _finish: {leaked_before!r}"
        assert leaked_after == b""
        assert w_ok == []
        assert len(w_err) == 1 and isinstance(w_err[0], EOFError)
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


@pytest.mark.parametrize("case", ["single", "cumulative"])
def test_r6_e2b_and_cumulative_overflow_without_newline_terminate_atomically(
    monkeypatch, case: str
) -> None:
    import os

    real_read = os.read
    in_r, out_w, client = _r6_pipe_client(max_frame_bytes=200)
    reads: list[tuple[int, int]] = []
    first_seen = threading.Event()
    second_seen = threading.Event()

    def _spy_read(fd: int, n: int) -> bytes:
        data = real_read(fd, n)
        if fd == client._stdout.fileno() and data:
            reads.append((n, len(data)))
            if len(reads) == 1:
                first_seen.set()
            elif len(reads) == 2:
                second_seen.set()
        return data

    monkeypatch.setattr(acp_client.os, "read", _spy_read)
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        if case == "single":
            def _trigger_single() -> None:
                os.write(out_w, b"Z" * 240)
                assert first_seen.wait(timeout=2.0)

            leaked_before, leaked_after, w_ok, w_err = _r6_race_until_finish(
                client, in_r, _trigger_single, session_id="s-e2b"
            )
            assert reads[0] == (201, 201)
            assert leaked_before == b"", f"E2B leaked before _finish: {leaked_before!r}"
            assert leaked_after == b""
            assert w_ok == []
            assert len(w_err) == 1 and isinstance(w_err[0], EOFError)
        else:
            os.write(out_w, b"Q" * 150)
            assert first_seen.wait(timeout=2.0)
            assert reads == [(201, 150)]
            # Positive fragment control: 150 non-newline bytes stays writable.
            msg_id = client.send_request(
                "session/prompt",
                {"sessionId": "s-cum-ok", "prompt": [{"type": "text", "text": "ok"}]},
                require_update_seq=0,
                write_timeout=1.0,
            )
            assert msg_id >= 1
            assert b"s-cum-ok" in _r6_read_all_available(in_r)

            def _trigger_cum() -> None:
                os.write(out_w, b"R" * 51)
                assert second_seen.wait(timeout=2.0)

            leaked_before, leaked_after, w_ok, w_err = _r6_race_until_finish(
                client, in_r, _trigger_cum, session_id="s-cum-bad"
            )
            assert reads == [(201, 150), (201, 51)]
            assert leaked_before == b"", f"cumulative E2B leaked before _finish: {leaked_before!r}"
            assert leaked_after == b""
            assert w_ok == []
            assert len(w_err) == 1 and isinstance(w_err[0], EOFError)
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


@pytest.mark.parametrize("case", ["eof", "oserror"])
def test_r6_concurrent_clean_eof_and_read_oserror_refuse_through_shutdown(
    monkeypatch, case: str
) -> None:
    import errno
    import os

    in_r, out_w, client = _r6_pipe_client()
    out_closed = False
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        if case == "eof":
            def _eof() -> None:
                nonlocal out_closed
                os.close(out_w)
                out_closed = True

            leaked_before, leaked_after, w_ok, w_err = _r6_race_until_finish(
                client, in_r, _eof, session_id="s-eof"
            )
            assert leaked_before == b"", f"clean EOF leaked before _finish: {leaked_before!r}"
        else:
            real_read = os.read
            read_failed = threading.Event()

            def _failing_read(fd: int, n: int) -> bytes:
                if fd == client._stdout.fileno() and not read_failed.is_set():
                    read_failed.set()
                    raise OSError(errno.EIO, "simulated stdout read failure")
                return real_read(fd, n)

            monkeypatch.setattr(acp_client.os, "read", _failing_read)

            def _trigger_err() -> None:
                os.write(out_w, b"x")
                assert read_failed.wait(timeout=2.0)

            leaked_before, leaked_after, w_ok, w_err = _r6_race_until_finish(
                client, in_r, _trigger_err, session_id="s-eio"
            )
            assert leaked_before == b"", f"read OSError leaked before _finish: {leaked_before!r}"
        assert leaked_after == b""
        assert w_ok == []
        assert len(w_err) == 1 and isinstance(w_err[0], EOFError)
    finally:
        client.close()
        if not out_closed:
            os.close(out_w)
        os.close(in_r)


def test_r6_direct_buffered_consume_batch2_overflow_preserves_popped_waiter() -> None:
    import os

    # Direct buffered _consume test (explicitly labeled per §6 #3): batch 1 commits 64 frames
    # including a waiter response; trailing non-newline fragment exceeds limit (>200).
    in_r, out_w, client = _r6_pipe_client(max_frame_bytes=200)
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        popped_waiter: queue.Queue = queue.Queue(maxsize=1)
        unpopped_waiter: queue.Queue = queue.Queue(maxsize=1)
        with client._lock:
            client._pending[10] = popped_waiter
            client._methods[10] = "ping"
            client._pending[20] = unpopped_waiter
            client._methods[20] = "later"
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 10, "result": {"ok": 10}}, separators=(",", ":")).encode() + b"\n"
        ]
        for i in range(63):
            lines.append(_r6_usage_frame(i))
        lines.append(b"O" * 205)  # Trailing non-newline overflow (>200) after 64-frame batch 1
        buf = bytearray(b"".join(lines))
        with pytest.raises(EOFError):
            client._consume(buf)
        # Committed waiter got its done result; client is already terminating; zero prompt bytes.
        done = popped_waiter.get(timeout=1.0)
        assert done[0] == "done" and done[1] == {"ok": 10}
        with pytest.raises(EOFError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-b2-ovf", "prompt": [{"type": "text", "text": "no"}]},
                require_update_seq=client.update_rx_seq,
                write_timeout=1.0,
            )
        assert _r6_read_all_available(in_r) == b""
        # Triggering _finish wakes remaining unpopped waiter with eof exactly once.
        client._finish(EOFError("overflow"))
        eof_item = unpopped_waiter.get(timeout=1.0)
        assert eof_item[0] == "eof"
        assert unpopped_waiter.empty()
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


def test_r6_fast_path_2f_65f_unsafe_70_benign_and_mid_batch_contention(
    monkeypatch,
) -> None:
    import os

    # 1) Multi-frame contention BEFORE batch 2 on real fast path (_ORIG_ON_MESSAGE and
    #    _ORIG_READ_CHUNK untouched). The pause happens in json.loads while decoding the
    #    65th frame — OUTSIDE client._lock — so client.update_rx_seq reads 64 cleanly
    #    without contention/timeout, proving the guard rejects on _RX_PROCESSING (not stale seq).
    in_r, out_w, client = _r6_pipe_client()
    batch2_entered = threading.Event()
    release_batch2 = threading.Event()
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        batch_sizes: list[int] = []
        orig_commit = client._commit_batch_locked
        real_loads = json.loads
        gate_errors: list[BaseException] = []

        def _spy_commit(batch: list[dict], **kwargs) -> None:
            batch_sizes.append(len(batch))
            return orig_commit(batch, **kwargs)

        def _gated_loads(s, *args, **kwargs):
            obj = real_loads(s, *args, **kwargs)
            if (
                threading.current_thread() is client._reader
                and isinstance(obj, dict)
                and obj.get("params", {}).get("update", {}).get("currentModeId") == "accept-edits"
                and not batch2_entered.is_set()
            ):
                batch2_entered.set()
                if not release_batch2.wait(timeout=3.0):
                    gate_errors.append(AssertionError("batch2 gate timed out"))
            return obj

        client._commit_batch_locked = _spy_commit  # type: ignore[method-assign]
        monkeypatch.setattr(acp_client.json, "loads", _gated_loads)
        frames65 = [_r6_usage_frame(i) for i in range(64)] + [_r6_accept_edits_frame()]
        assert len(b"".join(frames65)) <= 65536
        os.write(out_w, b"".join(frames65))
        assert batch2_entered.wait(timeout=2.0), "reader did not pause decoding 65th frame"
        fresh_seq = client.update_rx_seq
        assert fresh_seq == 64
        with pytest.raises(acp_client.AcpUpdateSeqChangedError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-65-fresh", "prompt": [{"type": "text", "text": "no"}]},
                require_update_seq=fresh_seq,
                write_timeout=1.0,
            )
        assert client.update_rx_seq == 64
        assert _r6_read_all_available(in_r) == b""
        assert not release_batch2.is_set()
        release_batch2.set()
        for _ in range(65):
            assert tq.get(timeout=2.0)[0] == "update"
        assert client.update_rx_seq == 65
        assert batch_sizes == [64, 1]
        assert gate_errors == []
    finally:
        release_batch2.set()
        client.close()
        os.close(out_w)
        os.close(in_r)

    # 2) 2-frame [usage, accept-edits] chunk on unpatched fast path.
    in_r2, out_w2, client2 = _r6_pipe_client()
    try:
        tq2: queue.Queue = queue.Queue()
        client2.register_queue(tq2)
        os.write(out_w2, _r6_usage_frame(1) + _r6_accept_edits_frame())
        ev1 = tq2.get(timeout=2.0)
        ev2 = tq2.get(timeout=2.0)
        assert ev1[0] == "update" and ev2[0] == "update"
        assert ev2[1].get("update", {}).get("currentModeId") == "accept-edits"
        with pytest.raises(acp_client.AcpUpdateSeqChangedError):
            client2.send_request(
                "session/prompt",
                {"sessionId": "s-2", "prompt": [{"type": "text", "text": "no"}]},
                require_update_seq=0,
                write_timeout=1.0,
            )
        assert _r6_read_all_available(in_r2) == b""
    finally:
        client2.close()
        os.close(out_w2)
        os.close(in_r2)

    # 3) 70 benign frames allow exactly 1 prompt.
    in_r, out_w, client = _r6_pipe_client()
    try:
        tq: queue.Queue = queue.Queue()
        client.register_queue(tq)
        os.write(out_w, b"".join(_r6_usage_frame(i) for i in range(70)))
        for _ in range(70):
            assert tq.get(timeout=2.0)[0] == "update"
        seq = client.update_rx_seq
        assert seq == 70
        msg_id = client.send_request(
            "session/prompt",
            {"sessionId": "s-70", "prompt": [{"type": "text", "text": "ok"}]},
            require_update_seq=seq,
            write_timeout=1.0,
        )
        assert msg_id >= 1
        wire = _r6_read_all_available(in_r)
        assert wire.count(b'"method":"session/prompt"') == 1
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)

    # 4) Dispatch wrapper refuses to strip require_update_seq from incompatible callable.
    in_r, out_w, client = _r6_pipe_client()
    try:
        def _incompatible(message: dict) -> bool:
            raise AssertionError("incompatible _write_message must never be called")

        client._write_message = _incompatible  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            client.send_request(
                "session/prompt",
                {"sessionId": "s-strip", "prompt": [{"type": "text", "text": "no"}]},
                require_update_seq=0,
            )
        assert _r6_read_all_available(in_r) == b""
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)

    # 5) Re-entrant and concurrent close() never deadlock or raise EBADF.
    in_r, out_w, client = _r6_pipe_client()
    try:
        closed_ok = threading.Event()

        def _reentrant(_kind: str, _payload: dict) -> None:
            client.close()
            closed_ok.set()

        client.set_idle_handler(_reentrant)
        os.write(out_w, _r6_usage_frame(1))
        assert closed_ok.wait(timeout=2.0)
        threads = [threading.Thread(target=client.close) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)
            assert not t.is_alive()
    finally:
        client.close()
        os.close(out_w)
        os.close(in_r)


@pytest.mark.parametrize("fail_at", ["responder_start", "reader_start", "thread_ctor"])
def test_r7_init_cleanup_on_thread_constructor_and_start_failures(
    monkeypatch, fail_at: str
) -> None:
    import os

    def _open_fds() -> set[int]:
        return {int(name) for name in os.listdir("/proc/self/fd") if name.isdigit()}

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_s = os.fdopen(in_w, "wb", buffering=0)
    out_s = os.fdopen(out_r, "rb", buffering=0)
    real_thread = threading.Thread
    orig_start = real_thread.start
    fds_before = _open_fds()
    threads_before = {t.ident for t in threading.enumerate()}
    created: list[threading.Thread] = []

    class _FailThread(real_thread):
        def __init__(self, *args, **kwargs) -> None:
            if fail_at == "thread_ctor" and kwargs.get("name") == "agy-acp-reply":
                raise RuntimeError("boom_thread_ctor")
            super().__init__(*args, **kwargs)
            created.append(self)

        def start(self) -> None:
            if fail_at == "responder_start" and self.name == "agy-acp-reply":
                raise RuntimeError("boom_reply_start")
            if fail_at == "reader_start" and self.name == "agy-acp-read":
                raise RuntimeError("boom_read_start")
            return orig_start(self)

    monkeypatch.setattr(acp_client.threading, "Thread", _FailThread)
    try:
        expected = {
            "responder_start": "boom_reply_start",
            "reader_start": "boom_read_start",
            "thread_ctor": "boom_thread_ctor",
        }[fail_at]
        with pytest.raises(RuntimeError, match=expected):
            AcpClient(in_s, out_s, version="1.2.3")
        # Caller retains ownership of passed streams (still open).
        assert not in_s.closed and not out_s.closed
        # Owned wake descriptors closed; no background thread survives construction failure.
        fds_after = _open_fds()
        assert fds_after - fds_before == set(), f"leaked fds: {sorted(fds_after - fds_before)}"
        surviving = [
            t.name for t in threading.enumerate()
            if t.ident not in threads_before and t.name in {"agy-acp-read", "agy-acp-reply"}
        ]
        assert surviving == [], f"surviving threads: {surviving}"
    finally:
        in_s.close()
        out_s.close()
        os.close(out_w)
        os.close(in_r)
