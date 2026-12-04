"""NDJSON JSON-RPC client for one ``agy acp`` stdio process.

The stdout reader only decodes and enqueues. Permission approval happens on
another thread, so a slow decision never stalls the byte stream.

One lock commits permission claims and the stdin-open flag. The winning
claim is recorded before the lock is released, and the JSON line is written
under a separate write lock. That keeps ``fail_unclaimed`` and permission
workers from interleaving a second result, without holding the claim lock
across a pipe write the reader might need to drain.
"""

from __future__ import annotations

import json
import os
import queue
import select
import threading
from typing import Any, Iterator

__all__ = ["AcpClient", "AcpRpcError", "MAX_FRAME_BYTES"]

MAX_FRAME_BYTES = 16 * 1024 * 1024
_FORBIDDEN_METHODS = frozenset({"newSession", "session/create", "session/steer"})
_JSON_SEPARATORS = (",", ":")


class AcpRpcError(Exception):
    """A JSON-RPC error object returned for a request this client sent."""

    def __init__(self, method: str, code: object, message: str, data: object = None) -> None:
        self.method = method
        self.code = code
        self.rpc_message = message
        self.data = data
        super().__init__(f"{method} failed ({code}): {message}")


class AcpClient:
    """Speak ACP over an already-open stdio pair. This type does not spawn."""

    def __init__(
        self,
        stdin: Any,
        stdout: Any,
        *,
        version: str = "0.1.0",
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        if (
            isinstance(max_frame_bytes, bool)
            or not isinstance(max_frame_bytes, int)
            or max_frame_bytes < 1
        ):
            raise ValueError("max_frame_bytes must be a positive integer")
        self._stdin = stdin
        self._stdout = stdout
        self.version = version
        self._max_frame_bytes = max_frame_bytes
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._claimed_permission_ids: set[Any] = set()
        self._owners: dict[Any, int] = {}
        self._responded: set[Any] = set()
        self._tracked: list[Any] = []
        self._tracked_set: set[Any] = set()
        self._permission_params: dict[Any, dict] = {}
        self._stdin_open = True
        self._stdin_closed = False
        self._stdin_fd = self._init_selectable_stdin(stdin)
        self._next_id = 1
        self._pending: dict[Any, queue.Queue] = {}
        self._turn_ids: set[Any] = set()
        self._methods: dict[Any, str] = {}
        self._turn_queue: queue.Queue | None = None
        self._server_q: queue.Queue = queue.Queue()
        self._terminating = False
        self._eof_published = False
        self._finished = False
        self._terminal_exc: BaseException | None = None
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_w, False)
        self._write_wake_r, self._write_wake_w = os.pipe()
        os.set_blocking(self._write_wake_w, False)
        self._reader = threading.Thread(target=self._read_loop, name="agy-acp-read", daemon=True)
        self._reader.start()

    @staticmethod
    def _init_selectable_stdin(stdin: Any) -> int:
        fileno = getattr(stdin, "fileno", None)
        if fileno is None:
            return -1
        try:
            fd = fileno()
            if isinstance(fd, int) and fd >= 0:
                os.set_blocking(fd, False)
                return fd
        except (OSError, ValueError, AttributeError):
            pass
        return -1

    def initialize_params(self) -> dict[str, Any]:
        """``initialize`` params. ``protocolVersion`` is the integer 1."""
        return {
            "protocolVersion": 1,
            "clientCapabilities": {},
            "clientInfo": {"name": "hermes-agy", "version": self.version},
        }

    def register_queue(self, turn_queue: queue.Queue | None) -> None:
        """Register the per-turn queue the reader fills. ``None`` detaches it."""
        with self._lock:
            self._turn_queue = turn_queue
            terminal_exc = (
                self._terminal_exc
                if (turn_queue is not None and self._eof_published)
                else None
            )
        if terminal_exc is not None and turn_queue is not None:
            turn_queue.put(("eof", terminal_exc))

    def request(self, method: str, params: dict | None, timeout: float) -> dict:
        """Send one request and return its ``result``.

        Server notifications and permission requests that arrive while this
        waits are queued and do not delay the reader.
        """
        self._reject_forbidden(method)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        waiter: queue.Queue = queue.Queue(maxsize=1)
        with self._lock:
            if self._terminating:
                raise self._terminal_exc or EOFError("agy stdout closed")
            if not self._stdin_open:
                raise ConnectionError("stdin is closed")
            msg_id = self._next_id
            self._next_id += 1
            self._pending[msg_id] = waiter
            self._methods[msg_id] = method
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}
        if not self._write_message(message):
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
                terminal_exc = self._terminal_exc if self._terminating else None
            if terminal_exc is not None:
                raise terminal_exc
            raise ConnectionError("failed to write request")
        try:
            kind, body = waiter.get(timeout=timeout)
        except queue.Empty:
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
            raise TimeoutError(method) from None
        if kind == "error":
            raise body
        if kind == "eof":
            raise body
        return body

    def send_request(self, method: str, params: dict | None) -> Any:
        """Send a request whose response is delivered on the registered queue.

        The queue event is ``("done", result)``, ``("error", exc)``, or
        ``("eof", exc)``. This does not block for the response.
        """
        self._reject_forbidden(method)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        with self._lock:
            if self._terminating:
                raise self._terminal_exc or EOFError("agy stdout closed")
            if not self._stdin_open:
                raise ConnectionError("stdin is closed")
            msg_id = self._next_id
            self._next_id += 1
            self._turn_ids.add(msg_id)
            self._methods[msg_id] = method
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}
        if not self._write_message(message):
            with self._lock:
                self._turn_ids.discard(msg_id)
                self._methods.pop(msg_id, None)
                terminal_exc = self._terminal_exc if self._terminating else None
            if terminal_exc is not None:
                raise terminal_exc
            raise ConnectionError("failed to write request")
        return msg_id

    def notify(self, method: str, params: dict | None) -> None:
        """Send a JSON-RPC notification. Notifications have no id."""
        self._reject_forbidden(method)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if not self._write_message(message):
            raise ConnectionError("failed to write notification")

    def iter_server_requests(self) -> Iterator[dict]:
        """Yield each server request. The reader does not wait for a reply."""
        while True:
            item = self._server_q.get()
            if item is None:
                return
            yield item

    def close_stdin(self) -> None:
        """Mark stdin closed and close the write side. Further claims fail."""
        with self._lock:
            self._stdin_open = False
        self._signal_writer()
        self._close_stdin_synced()

    def _close_stdin_synced(self) -> None:
        with self._write_lock:
            with self._lock:
                if self._stdin_closed:
                    return
                self._stdin_closed = True
                self._stdin_fd = -1
                stdin = self._stdin
            try:
                if stdin is not None:
                    stdin.close()
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        """Close stdin and unblock the reader. Idempotent."""
        self.close_stdin()
        self._signal_reader()
        if self._reader.is_alive() and threading.current_thread() is not self._reader:
            self._reader.join(timeout=2)
        self._close_stream(self._stdout)
        self._stdout = None
        self._close_fd(self._wake_r)
        self._close_fd(self._wake_w)
        self._wake_r = -1
        self._wake_w = -1
        with self._lock:
            wr, ww = self._write_wake_r, self._write_wake_w
            self._write_wake_r = -1
            self._write_wake_w = -1
        self._close_fd(wr)
        self._close_fd(ww)

    def _signal_writer(self) -> None:
        with self._lock:
            fd = self._write_wake_w
        if fd < 0:
            return
        try:
            os.write(fd, b"\x00")
        except OSError:
            pass

    def _signal_reader(self) -> None:
        # Closing the stdout read end does not wake a thread blocked in os.read.
        # A byte on the wake pipe lets select return so close() can join.
        fd = self._wake_w
        if fd < 0:
            return
        try:
            os.write(fd, b"\x00")
        except OSError:
            pass

    def _close_fd(self, fd: int) -> None:
        if fd < 0:
            return
        try:
            os.close(fd)
        except OSError:
            pass

    def _close_stream(self, stream: Any) -> None:
        try:
            if stream is not None:
                stream.close()
        except (OSError, ValueError):
            pass

    def claim_permission(self, req_id: Any) -> bool:
        """Return True at most once, and only while stdin is open and active.

        Only the caller that receives True may write the permission result.
        """
        with self._lock:
            if self._terminating or not self._stdin_open or req_id in self._claimed_permission_ids:
                return False
            self._claimed_permission_ids.add(req_id)
            self._owners[req_id] = threading.get_ident()
            return True

    def send_permission_result(self, req_id: Any, result: dict) -> bool:
        """Write one JSON-RPC result for ``req_id``.

        Succeeds for the thread that won ``claim_permission``, or claims and
        writes atomically when nobody has claimed yet. A losing caller and a
        second call both return False and do not touch stdin.
        """
        with self._lock:
            if req_id in self._responded or self._terminating or not self._stdin_open:
                return False
            owner = self._owners.get(req_id)
            me = threading.get_ident()
            if owner is None:
                if req_id in self._claimed_permission_ids:
                    return False
                self._claimed_permission_ids.add(req_id)
                self._owners[req_id] = me
            elif owner != me:
                return False
            self._responded.add(req_id)
            message = {"jsonrpc": "2.0", "id": req_id, "result": result}
        return self._write_message(message)

    def fail_unclaimed(self, outcome: str) -> None:
        """Claim every tracked unanswered permission id and write one result each.

        ``outcome`` is ``cancelled`` or ``reject_once``. Ids already claimed by
        a worker are left for that worker. After stdin is closed the ids are
        still marked claimed and nothing is written.
        """
        if outcome not in {"cancelled", "reject_once"}:
            raise ValueError("outcome must be 'cancelled' or 'reject_once'")
        messages: list[dict] = []
        with self._lock:
            for req_id in self._tracked:
                if req_id in self._claimed_permission_ids:
                    continue
                self._claimed_permission_ids.add(req_id)
                self._responded.add(req_id)
                if self._stdin_open and not self._terminating:
                    messages.append({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": self._failure_result(req_id, outcome),
                    })
        for message in messages:
            self._write_message(message)

    def _failure_result(self, req_id: Any, outcome: str) -> dict:
        if outcome == "cancelled":
            return {"outcome": {"outcome": "cancelled"}}
        params = self._permission_params.get(req_id) or {}
        options = params.get("options") if isinstance(params, dict) else None
        if isinstance(options, list):
            for option in options:
                if not isinstance(option, dict):
                    continue
                kind = option.get("kind")
                option_id = option.get("optionId", option.get("id"))
                if kind == "reject_once" or option_id in {"deny", "reject_once"}:
                    if option_id is None:
                        option_id = "deny"
                    return {"outcome": {"outcome": "selected", "optionId": option_id}}
        return {"outcome": {"outcome": "cancelled"}}

    def _reject_forbidden(self, method: str) -> None:
        if method in _FORBIDDEN_METHODS:
            raise ValueError(f"method is not sent by hermes-agy: {method}")

    def _write_message(self, message: dict) -> bool:
        # NDJSON only: one JSON object and a newline. No Content-Length framing.
        line = json.dumps(message, separators=_JSON_SEPARATORS) + "\n"
        data = line.encode("utf-8")
        with self._frame_lock:
            with self._lock:
                if self._terminating or not self._stdin_open or self._stdin_closed:
                    return False
                stdin_fd = self._stdin_fd
            if stdin_fd >= 0:
                return self._write_selectable(data)
            return self._write_stream(data, line)

    def _write_selectable(self, data: bytes) -> bool:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            with self._lock:
                if self._terminating or not self._stdin_open or self._stdin_closed:
                    return False
                wake_r = self._write_wake_r
                stdin_fd = self._stdin_fd
            if stdin_fd < 0 or wake_r < 0:
                return False
            try:
                ready_r, ready_w, _ = select.select([wake_r], [stdin_fd], [])
            except (OSError, ValueError):
                return False
            if wake_r in ready_r:
                return False
            if stdin_fd not in ready_w:
                continue
            with self._write_lock:
                with self._lock:
                    if self._terminating or not self._stdin_open or self._stdin_closed:
                        return False
                    fd = self._stdin_fd
                if fd < 0:
                    return False
                try:
                    written = os.write(fd, view[offset:])
                except BlockingIOError:
                    continue
                except (OSError, ValueError, BrokenPipeError):
                    return False
            if written <= 0:
                return False
            offset += written
        return True

    def _write_stream(self, data: bytes, line: str) -> bool:
        """Fallback writer strictly for non-OS/in-memory streams without ``fileno()``.

        All real OS pipes have a valid file descriptor and use the non-blocking
        selectable path ``_write_selectable()`` instead.
        """
        with self._write_lock:
            with self._lock:
                if self._terminating or not self._stdin_open or self._stdin_closed:
                    return False
                stdin = self._stdin
            try:
                try:
                    stdin.write(data)
                except TypeError:
                    stdin.write(line)
                flush = getattr(stdin, "flush", None)
                if flush is not None:
                    flush()
                return True
            except (OSError, ValueError, BrokenPipeError):
                return False

    def _emit(self, event: tuple) -> None:
        with self._lock:
            turn_queue = self._turn_queue
        if turn_queue is not None:
            turn_queue.put(event)

    def _track(self, req_id: Any, params: dict) -> None:
        with self._lock:
            if req_id not in self._tracked_set:
                self._tracked.append(req_id)
                self._tracked_set.add(req_id)
            self._permission_params[req_id] = params

    def _read_loop(self) -> None:
        buf = bytearray()
        try:
            while True:
                chunk = self._read_chunk()
                if not chunk:
                    self._finish(EOFError("agy stdout closed"))
                    return
                buf.extend(chunk)
                self._consume(buf)
        except Exception as exc:
            buf.clear()
            self._finish(exc if isinstance(exc, EOFError) else EOFError("agy stdout closed"))

    def _read_chunk(self) -> bytes:
        read_size = min(65536, self._max_frame_bytes + 1)
        stdout = self._stdout
        fileno = getattr(stdout, "fileno", None)
        if fileno is not None:
            try:
                stdout_fd = fileno()
            except (OSError, ValueError, AttributeError):
                stdout_fd = -1
            if stdout_fd >= 0:
                return self._read_selectable(stdout_fd, read_size)
        read = getattr(stdout, "read", None)
        if read is None:
            return b""
        chunk = read(read_size)
        if isinstance(chunk, str):
            return chunk.encode("utf-8")
        return chunk or b""

    def _read_selectable(self, stdout_fd: int, read_size: int) -> bytes:
        wake_r = self._wake_r
        while True:
            watch = [stdout_fd] if wake_r < 0 else [stdout_fd, wake_r]
            try:
                ready, _, _ = select.select(watch, [], [])
            except (OSError, ValueError):
                return b""
            if stdout_fd in ready:
                try:
                    return os.read(stdout_fd, read_size)
                except (OSError, ValueError):
                    return b""
            if wake_r >= 0 and wake_r in ready:
                return b""

    def _consume(self, buf: bytearray) -> None:
        limit = self._max_frame_bytes
        while True:
            nl = buf.find(b"\n")
            if nl == -1:
                if len(buf) > limit:
                    buf.clear()
                    raise EOFError(f"ACP frame exceeded maximum size ({limit} bytes)")
                return
            if nl > limit:
                buf.clear()
                raise EOFError(f"ACP frame exceeded maximum size ({limit} bytes)")
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            stripped = line.strip()
            if not stripped:
                continue
            try:
                message = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(message, dict):
                self._on_message(message)

    def _on_message(self, message: dict) -> None:
        msg_id = message.get("id")
        has_id = "id" in message and msg_id is not None
        if has_id and ("result" in message or "error" in message):
            self._on_response(message)
            return
        if message.get("method") and has_id:
            self._on_server_request(message)
            return
        if message.get("method"):
            params = message.get("params")
            self._emit(("update", params if isinstance(params, dict) else {}))

    def _on_server_request(self, message: dict) -> None:
        req_id = message.get("id")
        try:
            hash(req_id)
        except TypeError:
            return
        params = message.get("params")
        if not isinstance(params, dict):
            params = {}
        self._track(req_id, params)
        self._server_q.put(message)
        if message.get("method") == "session/request_permission":
            self._emit(("permission", req_id, params))

    def _on_response(self, message: dict) -> None:
        msg_id = message.get("id")
        with self._lock:
            waiter = self._pending.pop(msg_id, None)
            is_turn = msg_id in self._turn_ids
            if is_turn:
                self._turn_ids.discard(msg_id)
            method = self._methods.pop(msg_id, "")
        error = message.get("error")
        if error is not None:
            if not isinstance(error, dict):
                error = {"code": None, "message": str(error)}
            event: tuple = (
                "error",
                AcpRpcError(
                    method,
                    error.get("code"),
                    str(error.get("message") or ""),
                    error.get("data"),
                ),
            )
        else:
            event = ("done", message.get("result"))
        if waiter is not None:
            waiter.put(event)
        elif is_turn:
            self._emit(event)

    def _finish(self, exc: BaseException) -> None:
        eof = exc if isinstance(exc, BaseException) else EOFError("agy stdout closed")
        with self._lock:
            if self._terminating:
                return
            self._terminating = True
            self._terminal_exc = eof
            self._stdin_open = False
            waiters = list(self._pending.values())
            self._pending.clear()
            self._turn_ids.clear()
            self._methods.clear()
        self._signal_writer()
        self._close_stdin_synced()
        with self._lock:
            self._eof_published = True
            self._finished = True
            turn_queue = self._turn_queue
        for waiter in waiters:
            waiter.put(("eof", eof))
        if turn_queue is not None:
            turn_queue.put(("eof", eof))
        self._server_q.put(None)
