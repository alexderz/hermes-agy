"""Offline NDJSON ACP client tests. No ``agy`` process is spawned."""

from __future__ import annotations

import ast
import json
import queue
import threading
import time
from pathlib import Path

import pytest

from acp_client import AcpClient, AcpRpcError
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
