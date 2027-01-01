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

import inspect
import io
import json
import logging
import os
import queue
import select
import threading
import time
from typing import Any, Callable, Iterable, Iterator

__all__ = [
    "AcpClient",
    "AcpRpcError",
    "AcpUpdateSeqChangedError",
    "AcpWriteUncertainError",
    "MAX_FRAME_BYTES",
]

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 16 * 1024 * 1024
_FORBIDDEN_METHODS = frozenset({"newSession", "session/create", "session/steer"})
_JSON_SEPARATORS = (",", ":")
_DEFAULT_PERMISSION_WRITE_TIMEOUT = 5.0
_LOCK_POLL_SLICE = 0.05
_READER_REPLY_QUEUE_MAX = 32
_READER_REPLY_JOIN_TIMEOUT = 2.0
_CONSUME_BATCH_MAX = 64
_RX_IDLE = 0
_RX_PROCESSING = 1
_RX_TERMINATING = 2


def _acquire_lock_bounded(
    lock: threading.Lock,
    *,
    deadline: float | None,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Acquire ``lock`` respecting an absolute ``deadline`` and ``cancel_event``.

    Returns ``True`` only when ``lock`` is held and cancellation had not already
    fired; returns ``False`` with ``lock`` unheld if cancelled or timed out.
    """
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return False
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            wait = min(remaining, _LOCK_POLL_SLICE) if cancel_event is not None else remaining
            if lock.acquire(timeout=wait):
                if cancel_event is not None and cancel_event.is_set():
                    lock.release()
                    return False
                return True
        elif cancel_event is not None:
            if lock.acquire(timeout=_LOCK_POLL_SLICE):
                if cancel_event.is_set():
                    lock.release()
                    return False
                return True
        else:
            lock.acquire()
            return True


class AcpRpcError(Exception):
    """A JSON-RPC error object returned for a request this client sent."""

    def __init__(self, method: str, code: object, message: str, data: object = None) -> None:
        self.method = method
        self.code = code
        self.rpc_message = message
        self.data = data
        super().__init__(f"{method} failed ({code}): {message}")


class AcpWriteUncertainError(ConnectionError):
    """Transport write failed after bytes may already have reached ``agy``."""


class AcpUpdateSeqChangedError(Exception):
    """A newer ``session/update`` arrived before the first byte was written."""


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
        self._fallback_abandoned = False
        self._fallback_cond = threading.Condition(self._lock)
        self._stdin_fd = self._init_selectable_stdin(stdin)
        self._stdout_fd = self._init_selectable_stdout(stdout)
        self._stdout_selectable = self._stdout_fd >= 0
        self._next_id = 1
        self._rx_seq = 0
        self._update_rx_seq = 0
        self._rx_state = _RX_IDLE
        self._rx_cond = threading.Condition(self._lock)
        self._pending: dict[Any, queue.Queue] = {}
        self._finish_waiters: list[queue.Queue] = []
        self._turn_ids: set[Any] = set()
        self._methods: dict[Any, str] = {}
        self._turn_queue: queue.Queue | None = None
        self._turn_cancel_event: threading.Event | None = None
        self._idle_handler: Any = None
        self._server_q: queue.Queue = queue.Queue()
        self._reply_q: queue.Queue = queue.Queue(maxsize=_READER_REPLY_QUEUE_MAX)
        self._responder_stop = threading.Event()
        self._terminating = False
        self._eof_published = False
        self._finished = False
        self._terminal_exc: BaseException | None = None
        self._wake_r, self._wake_w = os.pipe()
        try:
            os.set_blocking(self._wake_w, False)
            self._write_wake_r, self._write_wake_w = os.pipe()
            try:
                os.set_blocking(self._write_wake_r, False)
                os.set_blocking(self._write_wake_w, False)
            except Exception:
                self._close_fd(self._write_wake_r)
                self._close_fd(self._write_wake_w)
                self._write_wake_r = -1
                self._write_wake_w = -1
                raise
        except Exception:
            self._close_fd(self._wake_r)
            self._close_fd(self._wake_w)
            self._wake_r = -1
            self._wake_w = -1
            raise
        responder_started = False
        try:
            self._reader = threading.Thread(
                target=self._read_loop, name="agy-acp-read", daemon=True
            )
            self._responder = threading.Thread(
                target=self._reply_loop, name="agy-acp-reply", daemon=True
            )
            self._responder.start()
            responder_started = True
            self._reader.start()
        except BaseException:
            if responder_started:
                try:
                    self._shutdown_reply_worker()
                except Exception:
                    logger.debug("shutdown reply worker after init failure failed", exc_info=True)
            with self._lock:
                rr, rw = self._wake_r, self._wake_w
                self._wake_r = -1
                self._wake_w = -1
                wr, ww = self._write_wake_r, self._write_wake_w
                self._write_wake_r = -1
                self._write_wake_w = -1
            self._close_fd(rr)
            self._close_fd(rw)
            self._close_fd(wr)
            self._close_fd(ww)
            raise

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

    @staticmethod
    def _init_selectable_stdout(stdout: Any) -> int:
        fileno = getattr(stdout, "fileno", None)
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

    def _atomic_handoff_locked(self) -> bool:
        return self._stdin_fd >= 0 and self._stdout_selectable

    @property
    def has_atomic_rx_write_handoff(self) -> bool:
        """True when both stdin and stdout are non-blocking selectable OS pipes."""
        with self._lock:
            return self._atomic_handoff_locked()

    def wait_for_rx_idle(
        self,
        *,
        cancel_event: threading.Event | None = None,
        deadline: float | None = None,
    ) -> bool:
        """Wait without holding write locks until ``_RX_PROCESSING`` finishes or terminates."""
        with self._lock:
            while self._rx_state == _RX_PROCESSING and not self._terminating:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    wait = min(remaining, _LOCK_POLL_SLICE) if cancel_event is not None else remaining
                elif cancel_event is not None:
                    wait = _LOCK_POLL_SLICE
                else:
                    wait = None
                self._rx_cond.wait(timeout=wait)
            return True

    @property
    def transport_retired(self) -> bool:
        """True once a fallback stream write was abandoned or uncertain and stdin retired."""
        with self._lock:
            return self._fallback_abandoned

    @property
    def update_rx_seq(self) -> int:
        """Monotonic wire sequence of the most recently decoded ``session/update``."""
        with self._lock:
            return self._update_rx_seq

    def initialize_params(self) -> dict[str, Any]:
        """``initialize`` params. ``protocolVersion`` is the integer 1."""
        return {
            "protocolVersion": 1,
            "clientCapabilities": {},
            "clientInfo": {"name": "hermes-agy", "version": self.version},
        }

    def register_queue(self, turn_queue: queue.Queue | None) -> queue.Queue | None:
        """Swap the per-turn queue. Returns the previous queue after the swap.

        Selection and ``put_nowait`` share this lock with the swap.
        ``queue.Queue.put_nowait`` does not block, so a reader cannot enqueue
        into the returned queue after this method returns. Callers drain that
        queue for items that were already committed before the swap.
        """
        with self._lock:
            previous = self._turn_queue
            self._turn_queue = turn_queue
            terminal_exc = (
                self._terminal_exc
                if (turn_queue is not None and self._eof_published)
                else None
            )
            if terminal_exc is not None and turn_queue is not None:
                turn_queue.put_nowait(("eof", terminal_exc))
        return previous

    def set_turn_cancel_event(self, event: threading.Event | None) -> None:
        """Attach or clear the active turn's cancellation event for bounded writes."""
        with self._lock:
            self._turn_cancel_event = event

    def set_idle_handler(self, handler: Any) -> None:
        """Install the callback used when no turn queue is registered.

        ``handler(kind, payload)`` sees idle ``session/update`` notifications
        and idle ``session/request_permission`` requests. It must not block.
        A handler with ``buffer_update`` has that append run under ``_lock``
        so ``register_queue`` cannot return while the update is still
        unbuffered; ``drain`` then runs after the lock is released. A handler
        with ``on_permission(req_id, params)`` cancels that request itself.
        """
        with self._lock:
            self._idle_handler = handler if callable(handler) else None

    def _snapshot_delivery(self) -> tuple[queue.Queue | None, Any]:
        """Read the current destinations. Do not enqueue from this snapshot."""
        with self._lock:
            return self._turn_queue, self._idle_handler

    def _enqueue_or_idle(
        self,
        kind: str,
        payload: dict,
        *,
        event: tuple | None = None,
        idle: bool = True,
    ) -> None:
        """Commit a turn-queue item under ``_lock``, or capture the idle handler.

        ``put_nowait`` on an unbounded queue does not block, so holding
        ``_lock`` across it is atomic with ``register_queue``. After that
        method returns a queue, no reader can still enqueue into it. An idle
        handler with ``buffer_update`` appends under this same lock, so a
        later drain cannot miss an update that already selected the idle
        path. Applying the update stays outside the lock.
        """
        item = event if event is not None else (kind, payload)
        handler = None
        buffered = False
        rx_seq: int | None = None
        with self._lock:
            if kind == "update":
                self._rx_seq += 1
                rx_seq = self._rx_seq
                self._update_rx_seq = rx_seq
            turn_queue = self._turn_queue
            if turn_queue is not None:
                turn_queue.put_nowait(item)
                return
            handler = self._idle_handler if idle else None
            if kind == "update" and callable(handler):
                accept_seq = getattr(handler, "buffer_update_seq", None)
                raw_buf = getattr(handler, "buffer_update", None)
                if callable(accept_seq) and (
                    not callable(raw_buf)
                    or "buffer_update" not in getattr(handler, "__dict__", {})
                ):
                    try:
                        accept_seq(payload, rx_seq)
                    except Exception:
                        logger.debug("idle buffer failed", exc_info=True)
                        return
                    buffered = True
                elif callable(raw_buf):
                    try:
                        raw_buf(payload)
                    except Exception:
                        logger.debug("idle buffer failed", exc_info=True)
                        return
                    buffered = True
        if not callable(handler):
            return
        try:
            if buffered:
                drain = getattr(handler, "drain", None)
                if callable(drain):
                    drain()
                return
            handler(kind, payload)
        except Exception:
            logger.debug("idle handler failed", exc_info=True)

    def _deliver_captured(
        self,
        kind: str,
        payload: dict,
        turn_queue: queue.Queue | None,
        handler: Any,
        *,
        event: tuple | None = None,
    ) -> None:
        """Deliver by re-selecting under ``_lock``. Captured queues are not used.

        A queue captured before the lock is released can be swapped out before
        ``put``. Enqueue goes through ``_enqueue_or_idle`` so the item cannot
        land on a queue ``register_queue`` has already returned.
        """
        del turn_queue, handler
        self._enqueue_or_idle(kind, payload, event=event)

    def _enqueue_reader_reply(self, job: tuple) -> None:
        """Queue a bounded outbound reply. Never blocks the reader thread."""
        try:
            self._reply_q.put_nowait(job)
        except queue.Full:
            logger.debug("bounded reader reply queue is full; dropping server reply")

    def _reject_unsupported_server_request(self, req_id: Any, method: Any) -> None:
        """Enqueue a JSON-RPC ``-32601`` reply. The reader must not write it."""
        label = method if isinstance(method, str) else ""
        self._enqueue_reader_reply(("reject", req_id, label))

    def _write_unsupported_rejection(self, req_id: Any, method: Any) -> None:
        """Write ``-32601`` from the reply worker, never from ``_read_loop``."""
        label = method if isinstance(method, str) else ""
        if len(label) > 80:
            label = label[:80]
        message = {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"Method not supported by client: {label}",
            },
        }
        try:
            self._dispatch_write_message(message, write_timeout=1.0)
        except Exception:
            logger.debug("unsupported server request was not rejected", exc_info=True)

    def _reply_loop(self) -> None:
        """Write replies queued by the reader. This thread is not the read loop."""
        while True:
            if self._responder_stop.is_set() and self._reply_q.empty():
                return
            try:
                job = self._reply_q.get(timeout=0.1)
            except queue.Empty:
                if self._responder_stop.is_set():
                    return
                continue
            if job is None:
                return
            try:
                self._run_reader_reply(job)
            except Exception:
                logger.debug("reader reply was not written", exc_info=True)

    def _run_reader_reply(self, job: tuple) -> None:
        kind = job[0] if job else ""
        if kind == "reject":
            req_id = job[1] if len(job) > 1 else None
            method = job[2] if len(job) > 2 else ""
            self._write_unsupported_rejection(req_id, method)
            return
        if kind == "cancel_permission":
            req_id = job[1] if len(job) > 1 else None
            try:
                self.send_permission_result(
                    req_id,
                    {"outcome": {"outcome": "cancelled"}},
                    write_timeout=1.0,
                )
            except Exception:
                logger.debug("idle permission was not cancelled", exc_info=True)

    def _shutdown_reply_worker(self) -> None:
        """Stop the reply worker without waiting forever on a wedged pipe."""
        self._responder_stop.set()
        try:
            self._reply_q.put_nowait(None)
        except queue.Full:
            try:
                self._reply_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._reply_q.put_nowait(None)
            except queue.Full:
                pass
        worker = getattr(self, "_responder", None)
        if (
            worker is not None
            and worker.is_alive()
            and threading.current_thread() is not worker
        ):
            worker.join(timeout=_READER_REPLY_JOIN_TIMEOUT)

    def _current_turn_cancel_event(self) -> threading.Event | None:
        with self._lock:
            return self._turn_cancel_event

    def request(self, method: str, params: dict | None, timeout: float) -> dict:
        """Send one request and return its ``result``.

        Server notifications and permission requests that arrive while this
        waits are queued and do not delay the reader.
        """
        result, _seq = self.request_with_seq(method, params, timeout)
        return result

    def request_with_seq(
        self,
        method: str,
        params: dict | None,
        timeout: float,
    ) -> tuple[dict, int]:
        """Send one request and return ``(result, rx_seq)`` in wire arrival order."""
        self._reject_forbidden(method)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        waiter: queue.Queue = queue.Queue(maxsize=1)
        with self._lock:
            if self._terminating:
                raise self._terminal_exc or EOFError("agy stdout closed")
            if self._fallback_abandoned or not self._stdin_open:
                raise ConnectionError("stdin is closed")
            msg_id = self._next_id
            self._next_id += 1
            self._pending[msg_id] = waiter
            self._methods[msg_id] = method
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}
        write_timeout = max(float(timeout), 0.0)
        try:
            written = self._dispatch_write_message(message, write_timeout=write_timeout)
        except AcpWriteUncertainError:
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
            raise
        except BaseException:
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
            raise
        if not written:
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
                terminal_exc = self._terminal_exc if self._terminating else None
            if terminal_exc is not None:
                raise terminal_exc
            raise ConnectionError("failed to write request")
        try:
            item = waiter.get(timeout=timeout)
        except queue.Empty:
            with self._lock:
                self._pending.pop(msg_id, None)
                self._methods.pop(msg_id, None)
            raise TimeoutError(method) from None
        kind = item[0]
        body = item[1]
        seq = item[2] if len(item) > 2 else 0
        if kind == "error":
            raise body
        if kind == "eof":
            raise body
        return body, seq

    def send_request(
        self,
        method: str,
        params: dict | None,
        *,
        pre_write_event: tuple | None = None,
        on_allocated: Callable[[Any], None] | None = None,
        cancel_event: threading.Event | None = None,
        write_timeout: float | None = None,
        deadline: float | None = None,
        require_update_seq: int | None = None,
    ) -> Any:
        """Send a request whose response is delivered on the registered queue.

        The queue event is ``("done", result, msg_id)``, ``("error", exc, msg_id)``,
        or ``("eof", exc)``. ``on_allocated(msg_id)`` (when supplied) runs outside
        ``_lock`` strictly before ``pre_write_event`` and before any bytes hit
        stdin; if it raises, ``msg_id`` is cleaned up and nothing is written.
        When ``pre_write_event`` is given and a turn queue is registered,
        ``(*pre_write_event, msg_id)`` is enqueued strictly after
        ``on_allocated`` and strictly before any bytes are written to stdin.
        This does not block for the response.
        """
        self._reject_forbidden(method)
        if pre_write_event is not None and require_update_seq is not None:
            raise ValueError("pre_write_event cannot be combined with require_update_seq")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        with self._lock:
            if self._terminating:
                raise self._terminal_exc or EOFError("agy stdout closed")
            if self._fallback_abandoned or not self._stdin_open:
                raise ConnectionError("stdin is closed")
            if require_update_seq is not None:
                if isinstance(require_update_seq, bool) or not isinstance(require_update_seq, int):
                    raise TypeError("require_update_seq must be an int")
                if not self._atomic_handoff_locked():
                    raise RuntimeError(
                        "require_update_seq requires selectable non-blocking stdio pipes"
                    )
            msg_id = self._next_id
            self._next_id += 1
            self._turn_ids.add(msg_id)
            self._methods[msg_id] = method
        if on_allocated is not None:
            try:
                on_allocated(msg_id)
            except BaseException:
                with self._lock:
                    self._turn_ids.discard(msg_id)
                    self._methods.pop(msg_id, None)
                raise
        if pre_write_event is not None:
            with self._lock:
                turn_queue = self._turn_queue
                if turn_queue is not None:
                    turn_queue.put_nowait((*pre_write_event, msg_id))
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}
        try:
            written = self._dispatch_write_message(
                message,
                cancel_event=cancel_event,
                write_timeout=write_timeout,
                deadline=deadline,
                require_update_seq=require_update_seq,
            )
        except AcpWriteUncertainError:
            with self._lock:
                self._turn_ids.discard(msg_id)
                self._methods.pop(msg_id, None)
            raise
        except BaseException:
            with self._lock:
                self._turn_ids.discard(msg_id)
                self._methods.pop(msg_id, None)
            raise
        if not written:
            with self._lock:
                self._turn_ids.discard(msg_id)
                self._methods.pop(msg_id, None)
                terminal_exc = self._terminal_exc if self._terminating else None
            if terminal_exc is not None:
                raise terminal_exc
            raise ConnectionError("failed to write request")
        return msg_id

    def discard_turn_ids(self, ids: Iterable[Any]) -> None:
        """Drop turn-scoped request ids so late responses cannot leak into later turns."""
        snapshot = list(ids)
        if not snapshot:
            return
        with self._lock:
            for msg_id in snapshot:
                if msg_id is None:
                    continue
                self._turn_ids.discard(msg_id)
                if msg_id not in self._pending:
                    self._methods.pop(msg_id, None)

    def notify(
        self,
        method: str,
        params: dict | None,
        *,
        write_timeout: float | None = None,
        deadline: float | None = None,
    ) -> None:
        """Send a JSON-RPC notification. Notifications have no id."""
        self._reject_forbidden(method)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError("params must be a dict")
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if not self._dispatch_write_message(
            message, write_timeout=write_timeout, deadline=deadline
        ):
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
        with self._lock:
            if self._stdin_closed:
                return
            if self._fallback_abandoned:
                self._stdin_closed = True
                self._stdin_fd = -1
                return
        with self._write_lock:
            with self._lock:
                if self._stdin_closed:
                    return
                self._stdin_closed = True
                self._stdin_fd = -1
                if self._fallback_abandoned:
                    return
                stdin = self._stdin
            try:
                close = getattr(stdin, "close", None)
                if callable(close):
                    close()
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        """Close stdin and unblock the reader. Idempotent."""
        self.close_stdin()
        self._signal_reader()
        if self._reader.is_alive() and threading.current_thread() is not self._reader:
            self._reader.join(timeout=2)
        self._shutdown_reply_worker()
        with self._lock:
            stdout = self._stdout
            self._stdout = None
            self._stdout_fd = -1
            self._stdout_selectable = False
            rr, rw = self._wake_r, self._wake_w
            self._wake_r = -1
            self._wake_w = -1
            wr, ww = self._write_wake_r, self._write_wake_w
            self._write_wake_r = -1
            self._write_wake_w = -1
        self._close_stream(stdout)
        self._close_fd(rr)
        self._close_fd(rw)
        self._close_fd(wr)
        self._close_fd(ww)

    def wake_writer(self) -> None:
        """Wake any thread currently blocked waiting for stdin writability."""
        self._signal_writer()

    def _signal_writer(self) -> None:
        with self._lock:
            fd = self._write_wake_w
            self._fallback_cond.notify_all()
            self._rx_cond.notify_all()
        if fd < 0:
            return
        try:
            os.write(fd, b"\x00")
        except OSError:
            pass

    def _retire_fallback_transport(self) -> None:
        with self._lock:
            self._fallback_abandoned = True
            self._stdin_open = False
        self._signal_writer()

    def _signal_reader(self) -> None:
        # Closing the stdout read end does not wake a thread blocked in os.read.
        # A byte on the wake pipe lets select return so close() can join.
        with self._lock:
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
            if (
                self._terminating
                or self._fallback_abandoned
                or not self._stdin_open
                or req_id in self._claimed_permission_ids
            ):
                return False
            self._claimed_permission_ids.add(req_id)
            self._owners[req_id] = threading.get_ident()
            return True

    def send_permission_result(
        self,
        req_id: Any,
        result: dict,
        *,
        write_timeout: float | None = _DEFAULT_PERMISSION_WRITE_TIMEOUT,
        cancel_event: threading.Event | None = None,
        deadline: float | None = None,
    ) -> bool:
        """Write one JSON-RPC result for ``req_id``.

        Succeeds for the thread that won ``claim_permission``, or claims and
        writes atomically when nobody has claimed yet. A losing caller and a
        second call both return False and do not touch stdin. Writes are bounded
        by ``write_timeout`` / ``deadline`` and honour ``cancel_event`` (or the
        active turn's cancel event) so a wedged pipe never holds ``_frame_lock``
        indefinitely.
        """
        with self._lock:
            if (
                req_id in self._responded
                or self._terminating
                or self._fallback_abandoned
                or not self._stdin_open
            ):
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
            effective_cancel = (
                cancel_event if cancel_event is not None else self._turn_cancel_event
            )
            message = {"jsonrpc": "2.0", "id": req_id, "result": result}
        try:
            return self._dispatch_write_message(
                message,
                cancel_event=effective_cancel,
                write_timeout=write_timeout,
                deadline=deadline,
            )
        except AcpWriteUncertainError:
            return False

    def fail_unclaimed(
        self,
        outcome: str,
        *,
        write_timeout: float | None = None,
        deadline: float | None = None,
    ) -> None:
        """Claim every tracked unanswered permission id and write one result each.

        ``outcome`` is ``cancelled`` or ``reject_once``. Ids already claimed by
        a worker are left for that worker. After stdin is closed the ids are
        still marked claimed and nothing is written.
        """
        if outcome not in {"cancelled", "reject_once"}:
            raise ValueError("outcome must be 'cancelled' or 'reject_once'")
        if deadline is not None:
            effective_deadline: float | None = float(deadline)
        elif write_timeout is not None:
            effective_deadline = time.monotonic() + max(float(write_timeout), 0.0)
        else:
            effective_deadline = None
        messages: list[dict] = []
        with self._lock:
            for req_id in self._tracked:
                if req_id in self._claimed_permission_ids:
                    continue
                self._claimed_permission_ids.add(req_id)
                self._responded.add(req_id)
                if self._stdin_open and not self._terminating and not self._fallback_abandoned:
                    messages.append({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": self._failure_result(req_id, outcome),
                    })
        for message in messages:
            if effective_deadline is not None and time.monotonic() >= effective_deadline:
                break
            try:
                self._dispatch_write_message(message, deadline=effective_deadline)
            except AcpWriteUncertainError:
                pass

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

    def _dispatch_write_message(
        self,
        message: dict,
        *,
        cancel_event: threading.Event | None = None,
        write_timeout: float | None = None,
        deadline: float | None = None,
        require_update_seq: int | None = None,
    ) -> bool:
        writer = self._write_message
        if getattr(writer, "__func__", None) is _ORIG_WRITE_MESSAGE:
            return writer(
                message,
                cancel_event=cancel_event,
                write_timeout=write_timeout,
                deadline=deadline,
                require_update_seq=require_update_seq,
            )
        kwargs: dict[str, Any] = {}
        if (
            cancel_event is not None
            or write_timeout is not None
            or deadline is not None
            or require_update_seq is not None
        ):
            try:
                params = inspect.signature(writer).parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                params = {}
                has_var_kw = False
            if cancel_event is not None and ("cancel_event" in params or has_var_kw):
                kwargs["cancel_event"] = cancel_event
            if deadline is not None and ("deadline" in params or has_var_kw):
                kwargs["deadline"] = deadline
            if require_update_seq is not None:
                if "require_update_seq" not in params and not has_var_kw:
                    raise RuntimeError("write handler does not support require_update_seq")
                kwargs["require_update_seq"] = require_update_seq
            if write_timeout is not None and ("write_timeout" in params or has_var_kw):
                kwargs["write_timeout"] = write_timeout
            elif (
                deadline is not None
                and "deadline" not in params
                and ("write_timeout" in params or has_var_kw)
            ):
                kwargs["write_timeout"] = max(0.0, deadline - time.monotonic())
        return writer(message, **kwargs)

    def _write_message(
        self,
        message: dict,
        *,
        cancel_event: threading.Event | None = None,
        write_timeout: float | None = None,
        deadline: float | None = None,
        require_update_seq: int | None = None,
    ) -> bool:
        # NDJSON only: one JSON object and a newline. No Content-Length framing.
        line = json.dumps(message, separators=_JSON_SEPARATORS) + "\n"
        data = line.encode("utf-8")
        if deadline is not None:
            effective_deadline: float | None = float(deadline)
        elif write_timeout is not None:
            effective_deadline = time.monotonic() + max(float(write_timeout), 0.0)
        else:
            effective_deadline = None
        with self._lock:
            if self._fallback_abandoned:
                return False
        if not _acquire_lock_bounded(
            self._frame_lock,
            deadline=effective_deadline,
            cancel_event=cancel_event,
        ):
            return False
        try:
            if cancel_event is not None and cancel_event.is_set():
                return False
            if effective_deadline is not None and time.monotonic() >= effective_deadline:
                return False
            with self._lock:
                if (
                    self._terminating
                    or self._fallback_abandoned
                    or not self._stdin_open
                    or self._stdin_closed
                ):
                    return False
                if require_update_seq is not None and not self._atomic_handoff_locked():
                    raise RuntimeError(
                        "require_update_seq requires selectable non-blocking stdio pipes"
                    )
                stdin_fd = self._stdin_fd
            if stdin_fd >= 0:
                return self._write_selectable(
                    data,
                    cancel_event=cancel_event,
                    deadline=effective_deadline,
                    require_update_seq=require_update_seq,
                )
            return self._write_stream(
                data,
                line,
                cancel_event=cancel_event,
                deadline=effective_deadline,
                require_update_seq=require_update_seq,
            )
        finally:
            self._frame_lock.release()

    def _write_selectable(
        self,
        data: bytes,
        *,
        cancel_event: threading.Event | None = None,
        write_timeout: float | None = None,
        deadline: float | None = None,
        require_update_seq: int | None = None,
    ) -> bool:
        view = memoryview(data)
        offset = 0
        if deadline is not None:
            effective_deadline: float | None = float(deadline)
        elif write_timeout is not None:
            effective_deadline = time.monotonic() + max(float(write_timeout), 0.0)
        else:
            effective_deadline = None

        def _fail(cause: BaseException | None = None) -> bool:
            if offset > 0:
                err = AcpWriteUncertainError("partial write to agy stdin; delivery uncertain")
                if cause is not None:
                    raise err from cause
                raise err
            return False

        while offset < len(view):
            if cancel_event is not None and cancel_event.is_set():
                return _fail()
            if effective_deadline is not None and time.monotonic() >= effective_deadline:
                return _fail()
            with self._lock:
                if self._terminating or not self._stdin_open or self._stdin_closed:
                    return _fail()
                wake_r = self._write_wake_r
                stdin_fd = self._stdin_fd
            if stdin_fd < 0 or wake_r < 0:
                return _fail()
            sel_timeout: float | None = None
            if effective_deadline is not None:
                remaining = effective_deadline - time.monotonic()
                if remaining <= 0:
                    return _fail()
                sel_timeout = remaining
            if cancel_event is not None:
                sel_timeout = (
                    _LOCK_POLL_SLICE
                    if sel_timeout is None
                    else min(sel_timeout, _LOCK_POLL_SLICE)
                )
            try:
                if sel_timeout is None:
                    ready_r, ready_w, _ = select.select([wake_r], [stdin_fd], [])
                else:
                    ready_r, ready_w, _ = select.select([wake_r], [stdin_fd], [], sel_timeout)
            except (OSError, ValueError) as exc:
                return _fail(exc)
            if wake_r in ready_r:
                try:
                    while os.read(wake_r, 64):
                        pass
                except (BlockingIOError, OSError):
                    pass
                if cancel_event is not None and cancel_event.is_set():
                    return _fail()
                if effective_deadline is not None and time.monotonic() >= effective_deadline:
                    return _fail()
                with self._lock:
                    if self._terminating or not self._stdin_open or self._stdin_closed:
                        return _fail()
                if stdin_fd not in ready_w:
                    continue
            if cancel_event is not None and cancel_event.is_set():
                return _fail()
            if effective_deadline is not None and time.monotonic() >= effective_deadline:
                return _fail()
            if stdin_fd not in ready_w:
                continue
            if not _acquire_lock_bounded(
                self._write_lock,
                deadline=effective_deadline,
                cancel_event=cancel_event,
            ):
                return _fail()
            try:
                if cancel_event is not None and cancel_event.is_set():
                    return _fail()
                if effective_deadline is not None and time.monotonic() >= effective_deadline:
                    return _fail()
                with self._lock:
                    if self._terminating or not self._stdin_open or self._stdin_closed:
                        return _fail()
                    fd = self._stdin_fd
                    if fd < 0:
                        return _fail()
                    if offset == 0 and require_update_seq is not None:
                        if not self._atomic_handoff_locked():
                            raise RuntimeError(
                                "require_update_seq requires selectable non-blocking stdio pipes"
                            )
                        if (
                            self._rx_state != _RX_IDLE
                            or self._update_rx_seq != require_update_seq
                        ):
                            raise AcpUpdateSeqChangedError()
                        try:
                            written = os.write(fd, view[offset:])
                        except BlockingIOError:
                            continue
                        except (OSError, ValueError, BrokenPipeError) as exc:
                            return _fail(exc)
                        if written <= 0:
                            return _fail()
                        offset += written
                        continue
                try:
                    written = os.write(fd, view[offset:])
                except BlockingIOError:
                    continue
                except (OSError, ValueError, BrokenPipeError) as exc:
                    return _fail(exc)
            finally:
                self._write_lock.release()
            if written <= 0:
                return _fail()
            offset += written
        return True

    def _write_stream(
        self,
        data: bytes,
        line: str,
        *,
        cancel_event: threading.Event | None = None,
        deadline: float | None = None,
        require_update_seq: int | None = None,
    ) -> bool:
        """Fallback writer strictly for non-OS/in-memory streams without ``fileno()``.

        All real OS pipes have a valid file descriptor and use the non-blocking
        selectable path ``_write_selectable()`` instead. When ``deadline`` or
        ``cancel_event`` is supplied, the stream write+flush runs on a dedicated
        daemon worker thread so even a single blocking ``write()`` or ``flush()``
        cannot stall the caller past its budget; on abandonment, the transport is
        permanently retired before releasing locks.
        """
        if require_update_seq is not None:
            raise RuntimeError(
                "require_update_seq requires selectable non-blocking stdio pipes"
            )
        with self._lock:
            if (
                self._terminating
                or self._fallback_abandoned
                or not self._stdin_open
                or self._stdin_closed
            ):
                return False
        if not _acquire_lock_bounded(
            self._write_lock,
            deadline=deadline,
            cancel_event=cancel_event,
        ):
            return False
        try:
            if cancel_event is not None and cancel_event.is_set():
                return False
            if deadline is not None and time.monotonic() >= deadline:
                return False
            with self._lock:
                if (
                    self._terminating
                    or self._fallback_abandoned
                    or not self._stdin_open
                    or self._stdin_closed
                ):
                    return False
                stdin = self._stdin
            if stdin is None:
                return False
            use_text = (
                isinstance(stdin, io.TextIOBase)
                or getattr(stdin, "encoding", None) is not None
            )
            payload: bytes | str = line if use_text else data

            def _do_write(
                abandoned_event: threading.Event | None = None,
                state_box: dict[str, Any] | None = None,
            ) -> bool:
                remaining: bytes | str = payload
                wrote_any = False
                try:
                    while remaining:
                        if abandoned_event is not None and abandoned_event.is_set():
                            return False
                        if cancel_event is not None and cancel_event.is_set():
                            if wrote_any:
                                self._retire_fallback_transport()
                                raise AcpWriteUncertainError(
                                    "fallback stream write cancelled mid-frame; transport retired"
                                )
                            return False
                        if deadline is not None and time.monotonic() >= deadline:
                            if wrote_any:
                                self._retire_fallback_transport()
                                raise AcpWriteUncertainError(
                                    "fallback stream write exceeded deadline mid-frame; transport retired"
                                )
                            return False
                        with self._lock:
                            if abandoned_event is not None and abandoned_event.is_set():
                                return False
                            closed_state = (
                                self._terminating
                                or self._fallback_abandoned
                                or not self._stdin_open
                                or self._stdin_closed
                            )
                            if not closed_state and state_box is not None:
                                state_box["invoked"] = True
                        if closed_state:
                            if wrote_any:
                                self._retire_fallback_transport()
                                raise AcpWriteUncertainError(
                                    "fallback stream closed mid-frame; transport retired"
                                )
                            return False
                        written = stdin.write(remaining)
                        if (
                            isinstance(written, bool)
                            or not isinstance(written, int)
                            or written <= 0
                            or written > len(remaining)
                        ):
                            self._retire_fallback_transport()
                            raise AcpWriteUncertainError(
                                f"fallback stream write returned invalid count {written!r}; delivery uncertain"
                            )
                        wrote_any = True
                        remaining = remaining[written:]
                    if abandoned_event is not None and abandoned_event.is_set():
                        return False
                    if cancel_event is not None and cancel_event.is_set():
                        self._retire_fallback_transport()
                        raise AcpWriteUncertainError(
                            "fallback stream write cancelled before flush; transport retired"
                        )
                    if deadline is not None and time.monotonic() >= deadline:
                        self._retire_fallback_transport()
                        raise AcpWriteUncertainError(
                            "fallback stream write exceeded deadline before flush; transport retired"
                        )
                    with self._lock:
                        if abandoned_event is not None and abandoned_event.is_set():
                            return False
                        closed_state = (
                            self._terminating
                            or self._fallback_abandoned
                            or not self._stdin_open
                            or self._stdin_closed
                        )
                    if closed_state:
                        self._retire_fallback_transport()
                        raise AcpWriteUncertainError(
                            "fallback stream closed before flush; transport retired"
                        )
                    flush = getattr(stdin, "flush", None)
                    if callable(flush):
                        flush()
                except AcpWriteUncertainError:
                    raise
                except AcpUpdateSeqChangedError:
                    raise
                except Exception as exc:
                    self._retire_fallback_transport()
                    raise AcpWriteUncertainError(
                        f"fallback stream write failed; delivery uncertain: {exc}"
                    ) from exc
                return True

            if deadline is None and cancel_event is None:
                return _do_write()

            abandoned_event = threading.Event()
            worker_state: dict[str, Any] = {
                "done": False,
                "invoked": False,
                "result": False,
                "exc": None,
            }

            def _worker() -> None:
                res = False
                exc: BaseException | None = None
                try:
                    res = _do_write(abandoned_event, worker_state)
                except BaseException as err:
                    exc = err
                finally:
                    with self._lock:
                        worker_state["result"] = res
                        worker_state["exc"] = exc
                        worker_state["done"] = True
                        self._fallback_cond.notify_all()

            threading.Thread(
                target=_worker,
                name="agy-acp-fallback-write",
                daemon=True,
            ).start()

            abandon_triggered = False
            abandon_invoked = False
            with self._lock:
                while not worker_state["done"]:
                    closed_or_terminating = (
                        self._terminating
                        or self._fallback_abandoned
                        or not self._stdin_open
                        or self._stdin_closed
                    )
                    cancelled = cancel_event is not None and cancel_event.is_set()
                    expired = deadline is not None and time.monotonic() >= deadline
                    if closed_or_terminating or cancelled or expired:
                        abandoned_event.set()
                        abandon_triggered = True
                        abandon_invoked = bool(worker_state["invoked"])
                        if abandon_invoked:
                            self._fallback_abandoned = True
                            self._stdin_open = False
                            self._fallback_cond.notify_all()
                        break
                    if deadline is not None:
                        remaining_wait = deadline - time.monotonic()
                        if remaining_wait <= 0:
                            abandoned_event.set()
                            abandon_triggered = True
                            abandon_invoked = bool(worker_state["invoked"])
                            if abandon_invoked:
                                self._fallback_abandoned = True
                                self._stdin_open = False
                                self._fallback_cond.notify_all()
                            break
                        wait = (
                            min(remaining_wait, _LOCK_POLL_SLICE)
                            if cancel_event is not None
                            else remaining_wait
                        )
                    else:
                        wait = _LOCK_POLL_SLICE
                    self._fallback_cond.wait(timeout=wait)
                done = bool(worker_state["done"])
                worker_result = bool(worker_state["result"])
                worker_exc = worker_state["exc"]

            if abandon_triggered and not done:
                if abandon_invoked:
                    self._signal_writer()
                    raise AcpWriteUncertainError(
                        "fallback stream write exceeded deadline or was cancelled; transport retired"
                    )
                return False
            if worker_exc is not None:
                raise worker_exc
            return worker_result
        finally:
            self._write_lock.release()

    def _emit(self, event: tuple) -> None:
        with self._lock:
            turn_queue = self._turn_queue
            if turn_queue is not None:
                turn_queue.put_nowait(event)

    def _track(self, req_id: Any, params: dict) -> None:
        with self._lock:
            if req_id not in self._tracked_set:
                self._tracked.append(req_id)
                self._tracked_set.add(req_id)
            self._permission_params[req_id] = params

    def _enter_terminating_locked(self, exc: BaseException) -> BaseException:
        """Irreversibly enter ``_RX_TERMINATING``; caller must hold ``_lock``."""
        eof = exc if isinstance(exc, BaseException) else EOFError("agy stdout closed")
        if self._rx_state == _RX_TERMINATING or self._terminating:
            return self._terminal_exc or eof
        self._rx_state = _RX_TERMINATING
        self._terminating = True
        self._terminal_exc = eof
        self._stdin_open = False
        self._finish_waiters.extend(self._pending.values())
        self._pending.clear()
        self._turn_ids.clear()
        self._methods.clear()
        self._rx_cond.notify_all()
        self._fallback_cond.notify_all()
        return eof

    def _read_loop(self) -> None:
        buf = bytearray()
        try:
            while True:
                if getattr(self._read_chunk, "__func__", None) is _ORIG_READ_CHUNK:
                    chunk, entered = self._read_chunk_flagged(buffered_len=len(buf))
                else:
                    chunk = self._read_chunk()
                    entered = False
                    if not chunk:
                        with self._lock:
                            self._enter_terminating_locked(EOFError("agy stdout closed"))
                    elif b"\n" in chunk:
                        with self._lock:
                            if self._rx_state != _RX_TERMINATING:
                                self._rx_state = _RX_PROCESSING
                                entered = True
                    elif len(buf) + len(chunk) > self._max_frame_bytes:
                        with self._lock:
                            self._enter_terminating_locked(
                                EOFError(
                                    f"ACP frame exceeded maximum size ({self._max_frame_bytes} bytes)"
                                )
                            )
                        buf.clear()
                        self._finish(
                            EOFError(
                                f"ACP frame exceeded maximum size ({self._max_frame_bytes} bytes)"
                            )
                        )
                        return
                if not chunk:
                    buf.clear()
                    with self._lock:
                        eof = self._enter_terminating_locked(EOFError("agy stdout closed"))
                    self._finish(eof)
                    return
                buf.extend(chunk)
                if entered or b"\n" in buf or len(buf) > self._max_frame_bytes:
                    self._consume(buf)
        except Exception as exc:
            buf.clear()
            err = exc if isinstance(exc, EOFError) else EOFError("agy stdout closed")
            with self._lock:
                eof = self._enter_terminating_locked(err)
            self._finish(eof)

    def _read_chunk(self) -> bytes:
        chunk, _entered = self._read_chunk_flagged(buffered_len=0)
        return chunk

    def _read_chunk_flagged(self, *, buffered_len: int = 0) -> tuple[bytes, bool]:
        read_size = min(65536, self._max_frame_bytes + 1)
        stdout = self._stdout
        with self._lock:
            stdout_fd = self._stdout_fd
            selectable = self._stdout_selectable
        if stdout_fd >= 0:
            return self._read_selectable(
                stdout_fd,
                read_size,
                nonblocking=selectable,
                buffered_len=buffered_len,
            )
        fileno = getattr(stdout, "fileno", None)
        if fileno is not None:
            try:
                stdout_fd = fileno()
            except (OSError, ValueError, AttributeError):
                stdout_fd = -1
            if stdout_fd >= 0:
                return self._read_selectable(
                    stdout_fd,
                    read_size,
                    nonblocking=False,
                    buffered_len=buffered_len,
                )
        read = getattr(stdout, "read", None)
        if read is None:
            with self._lock:
                self._enter_terminating_locked(EOFError("agy stdout closed"))
            return b"", False
        chunk = read(read_size)
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        data = chunk or b""
        if not data:
            with self._lock:
                self._enter_terminating_locked(EOFError("agy stdout closed"))
        return data, False

    def _read_selectable(
        self,
        stdout_fd: int,
        read_size: int,
        *,
        nonblocking: bool = False,
        buffered_len: int = 0,
    ) -> tuple[bytes, bool]:
        with self._lock:
            wake_r = self._wake_r
        while True:
            watch = [stdout_fd] if wake_r < 0 else [stdout_fd, wake_r]
            try:
                ready, _, _ = select.select(watch, [], [])
            except (OSError, ValueError):
                with self._lock:
                    self._enter_terminating_locked(EOFError("agy stdout closed"))
                return b"", False
            if stdout_fd in ready:
                if nonblocking:
                    with self._lock:
                        try:
                            chunk = os.read(stdout_fd, read_size)
                        except BlockingIOError:
                            continue
                        except (OSError, ValueError):
                            self._enter_terminating_locked(EOFError("agy stdout closed"))
                            return b"", False
                        if not chunk:
                            self._enter_terminating_locked(EOFError("agy stdout closed"))
                            return b"", False
                        if b"\n" in chunk:
                            if self._rx_state != _RX_TERMINATING:
                                self._rx_state = _RX_PROCESSING
                            return chunk, True
                        if buffered_len + len(chunk) > self._max_frame_bytes:
                            self._enter_terminating_locked(
                                EOFError(
                                    f"ACP frame exceeded maximum size ({self._max_frame_bytes} bytes)"
                                )
                            )
                            return b"", False
                        return chunk, False
                try:
                    chunk = os.read(stdout_fd, read_size)
                except (OSError, ValueError):
                    with self._lock:
                        self._enter_terminating_locked(EOFError("agy stdout closed"))
                    return b"", False
                if not chunk:
                    with self._lock:
                        self._enter_terminating_locked(EOFError("agy stdout closed"))
                    return b"", False
                if b"\n" in chunk:
                    with self._lock:
                        if self._rx_state != _RX_TERMINATING:
                            self._rx_state = _RX_PROCESSING
                    return chunk, True
                if buffered_len + len(chunk) > self._max_frame_bytes:
                    with self._lock:
                        self._enter_terminating_locked(
                            EOFError(
                                f"ACP frame exceeded maximum size ({self._max_frame_bytes} bytes)"
                            )
                        )
                    return b"", False
                return chunk, False
            if wake_r >= 0 and wake_r in ready:
                with self._lock:
                    self._enter_terminating_locked(EOFError("agy stdout closed"))
                return b"", False

    def _commit_batch_locked(
        self,
        batch: list[dict],
        *,
        deferred_waiters: list[tuple[queue.Queue, tuple]],
        deferred_drains: list[Any],
        deferred_idle_callbacks: list[tuple[Any, str, dict]],
        deferred_server_q: list[dict],
        deferred_permissions: list[tuple[Any, Any, dict]],
        deferred_rejections: list[tuple[Any, Any]],
    ) -> None:
        """Commit one bounded decoded batch atomically while caller holds ``_lock``."""
        for message in batch:
            msg_id = message.get("id")
            has_id = "id" in message and msg_id is not None
            if has_id and ("result" in message or "error" in message):
                self._rx_seq += 1
                rx_seq = self._rx_seq
                waiter = self._pending.pop(msg_id, None)
                is_turn = msg_id in self._turn_ids
                if is_turn:
                    self._turn_ids.discard(msg_id)
                method = self._methods.pop(msg_id, "")
                error = message.get("error")
                if error is not None:
                    if not isinstance(error, dict):
                        error = {"code": None, "message": str(error)}
                    exc = AcpRpcError(
                        method,
                        error.get("code"),
                        str(error.get("message") or ""),
                        error.get("data"),
                    )
                    if waiter is not None:
                        deferred_waiters.append((waiter, ("error", exc, rx_seq)))
                    elif is_turn and self._turn_queue is not None:
                        self._turn_queue.put_nowait(("error", exc, msg_id))
                else:
                    result = message.get("result")
                    if waiter is not None:
                        deferred_waiters.append((waiter, ("done", result, rx_seq)))
                    elif is_turn and self._turn_queue is not None:
                        self._turn_queue.put_nowait(("done", result, msg_id))
                continue
            if message.get("method") and has_id:
                req_id = message.get("id")
                try:
                    hash(req_id)
                except TypeError:
                    continue
                method = message.get("method")
                params = message.get("params")
                if not isinstance(params, dict):
                    params = {}
                if method != "session/request_permission":
                    deferred_rejections.append((req_id, method))
                    continue
                turn_queue = self._turn_queue
                if turn_queue is not None:
                    if req_id not in self._tracked_set:
                        self._tracked.append(req_id)
                        self._tracked_set.add(req_id)
                    self._permission_params[req_id] = params
                    turn_queue.put_nowait(("permission", req_id, params))
                    deferred_server_q.append(message)
                elif callable(self._idle_handler):
                    deferred_permissions.append((self._idle_handler, req_id, params))
                else:
                    if req_id not in self._tracked_set:
                        self._tracked.append(req_id)
                        self._tracked_set.add(req_id)
                    self._permission_params[req_id] = params
                    deferred_server_q.append(message)
                continue
            if message.get("method"):
                params = message.get("params")
                payload = params if isinstance(params, dict) else {}
                self._rx_seq += 1
                rx_seq = self._rx_seq
                self._update_rx_seq = rx_seq
                turn_queue = self._turn_queue
                if turn_queue is not None:
                    turn_queue.put_nowait(("update", payload))
                    continue
                handler = self._idle_handler
                if not callable(handler):
                    continue
                accept_seq = getattr(handler, "buffer_update_seq", None)
                raw_buf = getattr(handler, "buffer_update", None)
                if callable(accept_seq) and (
                    not callable(raw_buf)
                    or "buffer_update" not in getattr(handler, "__dict__", {})
                ):
                    try:
                        accept_seq(payload, rx_seq)
                    except Exception:
                        logger.debug("idle buffer failed", exc_info=True)
                    else:
                        if handler not in deferred_drains:
                            deferred_drains.append(handler)
                elif callable(raw_buf):
                    try:
                        raw_buf(payload)
                    except Exception:
                        logger.debug("idle buffer failed", exc_info=True)
                    else:
                        if handler not in deferred_drains:
                            deferred_drains.append(handler)
                else:
                    deferred_idle_callbacks.append((handler, "update", payload))

    def _consume(self, buf: bytearray) -> None:
        limit = self._max_frame_bytes
        deferred_waiters: list[tuple[queue.Queue, tuple]] = []
        deferred_drains: list[Any] = []
        deferred_idle_callbacks: list[tuple[Any, str, dict]] = []
        deferred_server_q: list[dict] = []
        deferred_permissions: list[tuple[Any, Any, dict]] = []
        deferred_rejections: list[tuple[Any, Any]] = []
        fast_path = getattr(self._on_message, "__func__", None) is _ORIG_ON_MESSAGE
        failed = False
        try:
            while True:
                batch: list[dict] = []
                while len(batch) < _CONSUME_BATCH_MAX:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        if len(buf) > limit:
                            buf.clear()
                            raise EOFError(f"ACP frame exceeded maximum size ({limit} bytes)")
                        break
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
                        batch.append(message)
                more_lines = b"\n" in buf
                trailing_overflow = (not more_lines) and (len(buf) > limit)
                if fast_path:
                    with self._lock:
                        if batch:
                            self._commit_batch_locked(
                                batch,
                                deferred_waiters=deferred_waiters,
                                deferred_drains=deferred_drains,
                                deferred_idle_callbacks=deferred_idle_callbacks,
                                deferred_server_q=deferred_server_q,
                                deferred_permissions=deferred_permissions,
                                deferred_rejections=deferred_rejections,
                            )
                        if (
                            not more_lines
                            and not trailing_overflow
                            and self._rx_state == _RX_PROCESSING
                        ):
                            self._rx_state = _RX_IDLE
                            self._rx_cond.notify_all()
                else:
                    for message in batch:
                        self._on_message(message, deferred_waiters=deferred_waiters)
                    if not more_lines and not trailing_overflow:
                        with self._lock:
                            if self._rx_state == _RX_PROCESSING:
                                self._rx_state = _RX_IDLE
                                self._rx_cond.notify_all()
                if trailing_overflow:
                    buf.clear()
                    raise EOFError(f"ACP frame exceeded maximum size ({limit} bytes)")
                if not more_lines:
                    break
        except BaseException as exc:
            failed = True
            with self._lock:
                self._enter_terminating_locked(
                    exc if isinstance(exc, EOFError) else EOFError("agy stdout closed")
                )
            self._signal_writer()
            raise
        finally:
            if not failed:
                for req_id, method in deferred_rejections:
                    self._reject_unsupported_server_request(req_id, method)
            for message in deferred_server_q:
                self._server_q.put(message)
            if not failed:
                for handler, req_id, params in deferred_permissions:
                    on_permission = getattr(handler, "on_permission", None)
                    if callable(on_permission):
                        try:
                            on_permission(req_id, params)
                        except Exception:
                            logger.debug("idle permission handler failed", exc_info=True)
                            self._enqueue_reader_reply(("cancel_permission", req_id))
                    else:
                        self._enqueue_reader_reply(("cancel_permission", req_id))
                        try:
                            handler("permission", params)
                        except Exception:
                            logger.debug("idle handler failed", exc_info=True)
            for handler in deferred_drains:
                drain = getattr(handler, "drain", None)
                if callable(drain):
                    try:
                        drain()
                    except Exception:
                        logger.debug("idle drain failed", exc_info=True)
            for handler, kind, payload in deferred_idle_callbacks:
                try:
                    handler(kind, payload)
                except Exception:
                    logger.debug("idle handler failed", exc_info=True)
            for waiter, item in deferred_waiters:
                waiter.put(item)

    def _on_message(
        self,
        message: dict,
        *,
        deferred_waiters: list[tuple[queue.Queue, tuple]] | None = None,
    ) -> None:
        msg_id = message.get("id")
        has_id = "id" in message and msg_id is not None
        if has_id and ("result" in message or "error" in message):
            self._on_response(message, deferred_waiters=deferred_waiters)
            return
        if message.get("method") and has_id:
            self._on_server_request(message)
            return
        if message.get("method"):
            params = message.get("params")
            payload = params if isinstance(params, dict) else {}
            self._enqueue_or_idle("update", payload)
            return

    def _on_server_request(self, message: dict) -> None:
        req_id = message.get("id")
        try:
            hash(req_id)
        except TypeError:
            return
        method = message.get("method")
        params = message.get("params")
        if not isinstance(params, dict):
            params = {}
        if method != "session/request_permission":
            self._reject_unsupported_server_request(req_id, method)
            return
        with self._lock:
            turn_queue = self._turn_queue
            handler = self._idle_handler
            if turn_queue is not None:
                if req_id not in self._tracked_set:
                    self._tracked.append(req_id)
                    self._tracked_set.add(req_id)
                self._permission_params[req_id] = params
                turn_queue.put_nowait(("permission", req_id, params))
                queued = True
            else:
                queued = False
        if queued:
            self._server_q.put(message)
            return
        if callable(handler):
            on_permission = getattr(handler, "on_permission", None)
            if callable(on_permission):
                try:
                    on_permission(req_id, params)
                except Exception:
                    logger.debug("idle permission handler failed", exc_info=True)
                    self._enqueue_reader_reply(("cancel_permission", req_id))
                return
            self._enqueue_reader_reply(("cancel_permission", req_id))
            try:
                handler("permission", params)
            except Exception:
                logger.debug("idle handler failed", exc_info=True)
            return
        self._track(req_id, params)
        self._server_q.put(message)

    def _on_response(
        self,
        message: dict,
        *,
        deferred_waiters: list[tuple[queue.Queue, tuple]] | None = None,
    ) -> None:
        msg_id = message.get("id")
        with self._lock:
            self._rx_seq += 1
            rx_seq = self._rx_seq
            waiter = self._pending.pop(msg_id, None)
            is_turn = msg_id in self._turn_ids
            if is_turn:
                self._turn_ids.discard(msg_id)
            method = self._methods.pop(msg_id, "")
        error = message.get("error")
        if error is not None:
            if not isinstance(error, dict):
                error = {"code": None, "message": str(error)}
            exc = AcpRpcError(
                method,
                error.get("code"),
                str(error.get("message") or ""),
                error.get("data"),
            )
            if waiter is not None:
                item: tuple = ("error", exc, rx_seq)
                if deferred_waiters is not None:
                    deferred_waiters.append((waiter, item))
                else:
                    waiter.put(item)
            elif is_turn:
                self._emit(("error", exc, msg_id))
            return
        result = message.get("result")
        if waiter is not None:
            item = ("done", result, rx_seq)
            if deferred_waiters is not None:
                deferred_waiters.append((waiter, item))
            else:
                waiter.put(item)
        elif is_turn:
            self._emit(("done", result, msg_id))

    def _finish(self, exc: BaseException) -> None:
        with self._lock:
            eof = self._enter_terminating_locked(exc)
            if self._finished:
                return
            self._finished = True
            waiters = self._finish_waiters
            self._finish_waiters = []
        self._signal_writer()
        self._close_stdin_synced()
        with self._lock:
            self._eof_published = True
            self._rx_cond.notify_all()
            turn_queue = self._turn_queue
            if turn_queue is not None:
                turn_queue.put_nowait(("eof", eof))
        for waiter in waiters:
            waiter.put(("eof", eof))
        self._server_q.put(None)


_ORIG_WRITE_MESSAGE = AcpClient._write_message
_ORIG_READ_CHUNK = AcpClient._read_chunk
_ORIG_ON_MESSAGE = AcpClient._on_message
