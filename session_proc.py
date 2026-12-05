"""Own one ``agy acp`` process per Hermes session and the profile binding.

Copyright (c) 2026 soyelmismo
Copyright (c) 2026 Alex Derzhi
Derived from antigravity-subscription-directsdk (MIT)

The process map is keyed by the real Hermes home plus the Hermes session id.
A blank session id uses ``ephemeral:<agent id>`` so concurrent oneshots do not
share one map entry. A blank session id or ``_persist_disabled`` skips the
``state.db`` binding. The ACP session id is a bearer handle: it is stored in
the profile binding and is not written to info logs. Process-group reaping
sends ``SIGTERM``, waits, then ``SIGKILL``.
"""

from __future__ import annotations

import atexit
import inspect
import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Sequence

from agent.runtime_cwd import resolve_agent_cwd
from agent.transports.delegated_mcp_uds import unregister_child
from hermes_constants import get_hermes_home
from tools.thread_context import propagate_context_to_thread

try:
    from .acp_client import (
        AcpClient,
        AcpRpcError,
        AcpWriteUncertainError,
        _acquire_lock_bounded,
    )
except ImportError:
    from acp_client import (
        AcpClient,
        AcpRpcError,
        AcpWriteUncertainError,
        _acquire_lock_bounded,
    )

try:
    from .approval_policy import decide, resolve_agent_approval_callback
except ImportError:
    from approval_policy import decide, resolve_agent_approval_callback

try:
    from .errors import (
        AcpRejectedError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        classify_error_text,
        is_auth_failure_text,
        is_cold_mcp_preload_warning,
    )
except ImportError:
    from errors import (
        AcpRejectedError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        classify_error_text,
        is_auth_failure_text,
        is_cold_mcp_preload_warning,
    )

try:
    from .event_projector import AcpTurnProjector
except ImportError:
    from event_projector import AcpTurnProjector

try:
    from .mcp_attach import (
        attachment,
        attachment_secrets,
        release_acquired,
        release_child_registration,
    )
except ImportError:
    from mcp_attach import (
        attachment,
        attachment_secrets,
        release_acquired,
        release_child_registration,
    )

try:
    from .model_catalog import child_env, supported_reasoning_efforts
except ImportError:
    from model_catalog import child_env, supported_reasoning_efforts

try:
    from .project_dirs import (
        additional_directories,
        attachment_cache_directories,
        dirs_fingerprint,
        is_within_root,
    )
except ImportError:
    from project_dirs import (
        additional_directories,
        attachment_cache_directories,
        dirs_fingerprint,
        is_within_root,
    )

try:
    from .session_config import (
        ACP_THOUGHT_LEVELS,
        ForwardedMcpConfig,
        compose_system_prompt,
        default_thought_level,
        load_forwarded_mcp_servers,
        prompt_fingerprint,
        resolve_acp_mode,
        resolve_prompt_max_timeout,
        resolve_prompt_timeout,
        resolve_thought_level,
        should_forward_mcp_servers,
        should_include_project_dirs,
        split_model_effort,
    )
except ImportError:
    from session_config import (
        ACP_THOUGHT_LEVELS,
        ForwardedMcpConfig,
        compose_system_prompt,
        default_thought_level,
        load_forwarded_mcp_servers,
        prompt_fingerprint,
        resolve_acp_mode,
        resolve_prompt_max_timeout,
        resolve_prompt_timeout,
        resolve_thought_level,
        should_forward_mcp_servers,
        should_include_project_dirs,
        split_model_effort,
    )

try:
    from .turn_accounting import redact_projected_messages, scrub_exact_text
except ImportError:
    from turn_accounting import redact_projected_messages, scrub_exact_text

__all__ = [
    "EnsureResult",
    "Proc",
    "TransportSignal",
    "active_turn",
    "cancel",
    "clear_binding",
    "close_all",
    "close_session",
    "compact_session",
    "ensure",
    "has_live",
    "persist_binding",
    "prompt",
    "steer",
]

logger = logging.getLogger(__name__)

_BINDING_KEY = "hermes_agy_acp"
_BINDING_IDENTITY_KEYS = ("session_id", "cwd", "dirs_fingerprint", "prompt_fingerprint", "mcp_fingerprint")
_RATE_REASONS = frozenset({"rate_limit", "billing", "upstream_rate_limit", "overloaded"})
_RPC_REJECT = frozenset({-32601, -32602})
_ADMISSION_REJECTION_CODES = frozenset({-32600, -32601, -32602})
_PREDECESSOR_SETTLE_MAX = 5.0

INITIALIZE_TIMEOUT = 45.0
SESSION_NEW_TIMEOUT = 45.0
RESUME_TIMEOUT = 40.0
LOAD_TIMEOUT = 40.0
SET_MODEL_TIMEOUT = 30.0
PROMPT_TIMEOUT = 300.0
PROMPT_MAX_TIMEOUT = 1800.0
_DEFAULT_PROMPT_TIMEOUT = PROMPT_TIMEOUT
_DEFAULT_PROMPT_MAX_TIMEOUT = PROMPT_MAX_TIMEOUT
_MAX_QUEUE_WAIT = 60.0
_STEER_POLL_WAIT = 0.25
_STEER_WRITE_TIMEOUT = 10.0
_INITIAL_PROMPT_WRITE_TIMEOUT = 30.0
_CANCEL_WRITE_TIMEOUT = 0.25
REAP_WAIT_SECONDS = 3.0
SESSION_CLOSE_TIMEOUT = 3.0
_CLIENT_VERSION = "0.2.8"
_USAGE_COUNTER_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("inputTokens", ("inputTokens", "input_tokens")),
    ("outputTokens", ("outputTokens", "output_tokens")),
    ("cachedReadTokens", ("cachedReadTokens", "cached_read_tokens", "cache_read_tokens")),
    ("cachedWriteTokens", ("cachedWriteTokens", "cached_write_tokens", "cache_write_tokens")),
    ("thoughtTokens", ("thoughtTokens", "thought_tokens", "reasoning_tokens")),
    ("totalTokens", ("totalTokens", "total_tokens")),
)
_RESUME_FALLBACK_NOTICE = "Antigravity session could not be resumed; starting a new one."

_GUARD = threading.Lock()
_PROCS: dict[tuple[str, str], "Proc"] = {}
_DETACHED_PROCS: set["Proc"] = set()
_DETACHED_BY_KEY: dict[tuple[str, str], set["Proc"]] = {}
_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_LOCK_REFS: dict[tuple[str, str], int] = {}
_ACTIVE_KEYS: dict[tuple[str, str], int] = {}
_UNLOAD_EPOCH: int = 0
_TURN_LOCAL = threading.local()


class TransportSignal(Exception):
    """A classified transport or account reason the runtime maps onto ``error``."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class _StartupCancelled(Exception):
    """``cancel`` won during initialize, resume, load, new, or set_model."""


class _EarlyCancelled(Exception):
    """``cancel`` won before the initial ``session/prompt`` bytes were written."""


class _SteerRefusedBeforeWrite(Exception):
    """Turn closed, cancelled, or became uncertain before steer bytes were written."""


@dataclass
class _ActivePromptState:
    """Thread-safe state for one in-flight ``session/prompt`` turn that can be steered.

    Lock hierarchy (strictly acyclic):
    - ``_GUARD`` is a leaf lock (never acquires ``state.lock`` or ``AcpClient`` locks).
    - ``state.lock`` is a leaf lock (never acquires ``_GUARD``, ``write_serialize_lock``,
      or any ``AcpClient`` lock, and never performs I/O). ``writers_done`` shares
      ``state.lock``.
    - ``write_serialize_lock`` serializes the initial prompt write and concurrent
      steer submissions without ever blocking ``cancel()``, ``_drain_turn()``
      timeouts, or ``AcpClient._read_loop``.
    - ``cancel_event`` may be set under ``_GUARD`` without acquiring ``lock``.
    """

    turn_queue: queue.Queue
    client: Any
    acp_session_id: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    write_serialize_lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    entry_cancel_epoch: int = 0
    active_prompt_id: Any = None
    initial_prompt_id: Any = None
    initial_written: bool = False
    active_writers: int = 0
    writers_done: threading.Condition = field(init=False, repr=False)
    in_flight_ids: set[Any] = field(default_factory=set)
    prompt_order: list[Any] = field(default_factory=list)
    prompt_submit_index: dict[Any, int] = field(default_factory=dict)
    next_prompt_index: int = 0
    next_steer_seq: int = 0
    activity_epoch: int = 0
    steer_records: dict[Any, tuple[int, str, int]] = field(default_factory=dict)
    pending_steer_projections: list[tuple[Any, str]] = field(default_factory=list)
    completed_results: list[tuple[int, Any, dict[str, Any]]] = field(default_factory=list)
    uncertain_error: BaseException | None = None
    closing: bool = False
    cancelled: bool = False

    def __post_init__(self) -> None:
        self.writers_done = threading.Condition(self.lock)
        if self.prompt_order and not self.prompt_submit_index:
            for idx, pid in enumerate(self.prompt_order):
                self.prompt_submit_index[pid] = idx
            if self.next_prompt_index < len(self.prompt_order):
                self.next_prompt_index = len(self.prompt_order)
        if self.steer_records:
            max_seq = max(rec[0] for rec in self.steer_records.values())
            if self.next_steer_seq <= max_seq:
                self.next_steer_seq = max_seq + 1

    def notify_writers_done(self) -> None:
        """Notify ``writers_done`` waiters; caller normally holds ``self.lock``."""
        try:
            self.writers_done.notify_all()
        except RuntimeError:
            with self.writers_done:
                self.writers_done.notify_all()


@dataclass
class _ErrorDisposition:
    """Result of classifying one turn-queue ``("error", exc, msg_id)`` event."""

    stale: bool = False
    definitive_steer_rejection: bool = False
    superseded: bool = False
    keep_draining: bool = False
    resumed_id: Any = None
    terminal_result: dict[str, Any] | None = None
    needs_settle: bool = False
    submit_idx: int | None = None


@dataclass(eq=False)
class Proc:
    """One live ``agy acp`` child and the MCP attach that belongs to it."""

    popen: Any
    client: AcpClient | None
    cwd: str
    dirs_fingerprint: str
    acp_session_id: str = ""
    agy_version: str = ""
    attachment: dict | None = None
    child_registered: bool = False
    listener_acquired: bool = False
    stderr_parts: list[str] = field(default_factory=list)
    cold_warned: bool = False
    warn_queue: queue.Queue | None = None
    hermes_session_id: str = ""
    warn_lock: threading.Lock = field(default_factory=threading.Lock)
    stderr_done: threading.Event = field(default_factory=threading.Event)
    agent_ref: Any = None
    stale: bool = False
    starting: bool = False
    startup_cancelled: bool = False
    prompt_fingerprint: str = ""
    mcp_fingerprint: str = ""
    applied_thought_level: str | None = None
    # ``None`` until this live child has been told a mode: after session/new,
    # session/resume, or session/load the resolved mode (even ``default``) is
    # sent once, then repeated only when it changes.
    applied_mode: str | None = None
    # Off unless initialize reports it explicitly: forwarding a prompt to an
    # ``agy`` that ignores the field would silently drop the system prompt.
    supports_system_prompt_append: bool = False
    # Live model catalog advertised by this child's session/new, session/resume,
    # or session/load response; keys are casefolded family/model ids so lookups
    # stay case-insensitive while wire calls preserve exact advertised ids.
    available_model_ids: dict[str, str] = field(default_factory=dict)
    family_efforts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    current_family: str = ""
    active_turns: int = 0
    retire_on_idle: bool = False
    reaped: bool = False
    reap_done: threading.Event = field(default_factory=threading.Event)
    active_prompt: _ActivePromptState | None = None
    cancel_epoch: int = 0


@dataclass
class _TurnFrame:
    """One thread-local ``active_turn`` activation and the exact procs it pinned."""

    key: tuple[str, str]
    enter_epoch: int
    pinned_procs: list[Proc] = field(default_factory=list)
    close_on_exit: bool = False


@dataclass
class EnsureResult:
    """The process ``ensure`` kept and whether this turn must seed history."""

    proc: Proc
    is_new_session: bool


def _realpath(path: str) -> str:
    try:
        return os.path.realpath(path)
    except OSError:
        return ""


def _merged_extra_dirs(cwd: str) -> list[str]:
    """Inbound cache dirs plus opt-in project siblings, without cwd or its ancestors."""
    cwd_forms: list[str] = []
    if isinstance(cwd, str) and cwd:
        cwd_forms.append(os.path.normpath(cwd))
        resolved_cwd = _realpath(cwd)
        if resolved_cwd and resolved_cwd not in cwd_forms:
            cwd_forms.append(resolved_cwd)
    merged: list[str] = []
    seen: set[str] = set()
    buckets: list[list[str]] = []
    include_projects = False
    try:
        include_projects = should_include_project_dirs()
    except (Exception, SystemExit):
        logger.debug("project dirs flag was not readable", exc_info=True)
    if include_projects:
        buckets.append(additional_directories(cwd))
    buckets.append(attachment_cache_directories())
    for bucket in buckets:
        for item in bucket:
            if not isinstance(item, str) or not item:
                continue
            resolved = _realpath(item)
            if not resolved or resolved in seen:
                continue
            if any(resolved == form or is_within_root(form, resolved) for form in cwd_forms):
                continue
            seen.add(resolved)
            merged.append(item)
    return merged


def _turn_frames() -> list[_TurnFrame]:
    frames = getattr(_TURN_LOCAL, "frames", None)
    if frames is None:
        frames = []
        _TURN_LOCAL.frames = frames
    return frames


def _enclosing_frame(key: tuple[str, str]) -> _TurnFrame | None:
    frames = getattr(_TURN_LOCAL, "frames", None)
    if not frames:
        return None
    for frame in reversed(frames):
        if frame.key == key:
            return frame
    return None


def _pin_proc_to_active_turn_locked(key: tuple[str, str], proc: Proc) -> bool:
    """Pin ``proc`` onto the current thread's innermost turn frame for ``key``.

    Must be called with ``_GUARD`` held. Returns ``True`` when a new pin was
    recorded.
    """
    frame = _enclosing_frame(key)
    if frame is None:
        return False
    if any(existing is proc for existing in frame.pinned_procs):
        return False
    frame.pinned_procs.append(proc)
    proc.active_turns += 1
    return True


def _unpin_proc_from_frame_locked(frame: _TurnFrame, proc: Proc) -> None:
    """Undo a pin added to ``frame`` when ``ensure()`` rejects reuse.

    Must be called with ``_GUARD`` held.
    """
    for idx in range(len(frame.pinned_procs) - 1, -1, -1):
        if frame.pinned_procs[idx] is proc:
            frame.pinned_procs.pop(idx)
            proc.active_turns = max(proc.active_turns - 1, 0)
            return


def _discard_detached_by_key_locked(key: tuple[str, str], proc: Proc) -> None:
    bucket = _DETACHED_BY_KEY.get(key)
    if bucket is None:
        return
    bucket.discard(proc)
    if not bucket:
        _DETACHED_BY_KEY.pop(key, None)


def _discard_proc_from_all_detached_keys_locked(proc: Proc) -> None:
    empty_keys: list[tuple[str, str]] = []
    for key, bucket in _DETACHED_BY_KEY.items():
        bucket.discard(proc)
        if not bucket:
            empty_keys.append(key)
    for key in empty_keys:
        _DETACHED_BY_KEY.pop(key, None)


def _exit_turn_frame(agent: Any, frames: list[_TurnFrame], frame: _TurnFrame) -> None:
    if frames and frames[-1] is frame:
        frames.pop()
    else:
        for idx in range(len(frames) - 1, -1, -1):
            if frames[idx] is frame:
                frames.pop(idx)
                break
    key = frame.key
    procs_to_reap: list[Proc] = []
    with _GUARD:
        remaining = _ACTIVE_KEYS.get(key, 0) - 1
        if remaining > 0:
            _ACTIVE_KEYS[key] = remaining
        else:
            _ACTIVE_KEYS.pop(key, None)
        for p in frame.pinned_procs:
            p.active_turns = max(p.active_turns - 1, 0)
            if frame.close_on_exit or frame.enter_epoch != _UNLOAD_EPOCH:
                p.retire_on_idle = True
            if (
                p.retire_on_idle
                and p.active_turns == 0
                and not p.starting
                and not p.reaped
            ):
                if _PROCS.get(key) is p:
                    _PROCS.pop(key, None)
                _discard_detached_by_key_locked(key, p)
                _DETACHED_PROCS.add(p)
                p.reaped = True
                procs_to_reap.append(p)
        if _ACTIVE_KEYS.get(key, 0) == 0:
            cur = _PROCS.get(key)
            if (
                cur is not None
                and cur.retire_on_idle
                and cur.active_turns == 0
                and not cur.starting
                and not cur.reaped
            ):
                _PROCS.pop(key, None)
                _discard_detached_by_key_locked(key, cur)
                _DETACHED_PROCS.add(cur)
                cur.reaped = True
                procs_to_reap.append(cur)
        if _is_ephemeral_key(key) and key not in _PROCS and _LOCK_REFS.get(key, 0) == 0:
            _LOCKS.pop(key, None)
    for p in procs_to_reap:
        try:
            _reap_proc(agent, p, claimed=True)
        except Exception:
            logger.debug("reaping retired session on turn exit failed", exc_info=True)


@contextmanager
def active_turn(agent: Any, proc: Proc | None = None, *, close_on_exit: bool = False):
    """Pin ``agent`` (and optionally ``proc``) against deferred plugin unload.

    While at least one ``active_turn`` context is open for ``agent``'s key,
    ``close_all(defer_active=True)`` marks the child to retire on idle rather
    than killing it mid-turn. Any ``Proc`` returned by ``ensure()``, pinned
    during ``ensure()`` reuse, or passed explicitly is pinned by identity onto
    the thread's active turn frame; exiting the frame reaps pinned retiring
    children (and all pinned children when ``close_on_exit`` is true) once
    their active pin count reaches zero.
    """
    key = _map_key(agent)
    pinned: list[Proc] = []
    with _GUARD:
        _ACTIVE_KEYS[key] = _ACTIVE_KEYS.get(key, 0) + 1
        enter_epoch = _UNLOAD_EPOCH
        if proc is not None:
            proc.active_turns += 1
            pinned.append(proc)
    frame = _TurnFrame(
        key=key,
        enter_epoch=enter_epoch,
        pinned_procs=pinned,
        close_on_exit=bool(close_on_exit),
    )
    frames = _turn_frames()
    frames.append(frame)
    try:
        yield
    finally:
        _exit_turn_frame(agent, frames, frame)


@contextmanager
def _compact_turn(agent: Any):
    """Atomically validate and pin a live child for ``/compact``, or yield ``None``."""
    key = _map_key(agent)
    frame: _TurnFrame | None = None
    proc: Proc | None = None
    with _GUARD:
        cand = _PROCS.get(key)
        if (
            cand is not None
            and not cand.stale
            and not cand.retire_on_idle
            and not cand.reaped
            and not cand.starting
            and bool(cand.acp_session_id)
        ):
            _ACTIVE_KEYS[key] = _ACTIVE_KEYS.get(key, 0) + 1
            cand.active_turns += 1
            frame = _TurnFrame(key=key, enter_epoch=_UNLOAD_EPOCH, pinned_procs=[cand])
            proc = cand
    if proc is None or frame is None:
        yield None
        return
    frames = _turn_frames()
    frames.append(frame)
    try:
        if not _alive(proc):
            yield None
        else:
            yield proc
    finally:
        _exit_turn_frame(agent, frames, frame)


def ensure(agent: Any, *, agy_bin: str | None = None, model: str | None = None) -> EnsureResult:
    """Reuse a matching live child or start one, then open the ACP session.

    The identity of a child is ``(cwd, dirs_fingerprint, prompt_fingerprint,
    mcp_fingerprint)``. Any difference retires it and clears the stored binding,
    because a binding that no longer matches this turn would resume a session
    whose prompt or tool inventory is wrong. The binding is written only after
    the turn is committed, by ``persist_binding``.

    Callers that want reload-safe ownership across ``ensure`` and ``prompt``
    should wrap the turn in ``active_turn(agent)`` (as ``runtime.run_turn``
    does). Standalone ``ensure()`` returns the child unpinned so a subsequent
    ``prompt()`` or explicit close owns its teardown.
    """
    cwd = _session_cwd(agent)
    extra_dirs = _merged_extra_dirs(cwd)
    dirs_fp = dirs_fingerprint(extra_dirs)
    forwarded = _forwarded_mcp()
    mcp_fp = forwarded.fingerprint
    if model is None:
        model = getattr(agent, "model", None)
    model_id = model.strip() if isinstance(model, str) and model.strip() else None
    key = _map_key(agent)
    with _hold_key(key):
        current: Proc | None = None
        pinned_for_reuse = False
        pinned_frame: _TurnFrame | None = None
        with _GUARD:
            cand = _PROCS.get(key)
            if (
                cand is not None
                and not cand.stale
                and not cand.retire_on_idle
                and not cand.reaped
                and not cand.starting
                and cand.cwd == cwd
                and cand.dirs_fingerprint == dirs_fp
                and cand.mcp_fingerprint == mcp_fp
            ):
                current = cand
                frame = _enclosing_frame(key)
                if frame is not None:
                    if _pin_proc_to_active_turn_locked(key, current):
                        pinned_frame = frame
                else:
                    cand.active_turns += 1
                    pinned_for_reuse = True
        reuse_rejected = False
        if current is not None:
            try:
                reuse_prompt_fp = _reuse_prompt_fingerprint(agent, current, forwarded)
                if _alive(current) and current.prompt_fingerprint == reuse_prompt_fp:
                    _select_model(agent, current, model_id)
                    _apply_session_mode(agent, current)
                    if pinned_for_reuse:
                        with _GUARD:
                            current.active_turns = max(current.active_turns - 1, 0)
                            pinned_for_reuse = False
                    return EnsureResult(current, False)
                reuse_rejected = True
            except Exception:
                if pinned_for_reuse:
                    reap_on_error: Proc | None = None
                    with _GUARD:
                        current.active_turns = max(current.active_turns - 1, 0)
                        pinned_for_reuse = False
                        if (
                            current.retire_on_idle
                            and current.active_turns == 0
                            and not current.starting
                            and not current.reaped
                        ):
                            if _PROCS.get(key) is current:
                                _PROCS.pop(key, None)
                            _discard_detached_by_key_locked(key, current)
                            _DETACHED_PROCS.add(current)
                            current.reaped = True
                            reap_on_error = current
                    if reap_on_error is not None:
                        try:
                            _reap_proc(agent, reap_on_error, claimed=True)
                        except Exception:
                            logger.debug(
                                "reaping retiring child after reuse error failed",
                                exc_info=True,
                            )
                raise

        popped: Proc | None = None
        reap_popped = False
        with _GUARD:
            if current is not None:
                if pinned_for_reuse:
                    current.active_turns = max(current.active_turns - 1, 0)
                    pinned_for_reuse = False
                elif pinned_frame is not None:
                    _unpin_proc_from_frame_locked(pinned_frame, current)
                    pinned_frame = None
            existing = _PROCS.get(key)
            if existing is not None:
                _PROCS.pop(key, None)
                popped = existing
                if popped.active_turns > 0 or popped.starting:
                    popped.retire_on_idle = True
                    _DETACHED_PROCS.add(popped)
                    _DETACHED_BY_KEY.setdefault(key, set()).add(popped)
                elif not popped.reaped:
                    popped.reaped = True
                    _DETACHED_PROCS.add(popped)
                    reap_popped = True
        should_clear_binding = reuse_rejected
        if popped is not None and not should_clear_binding:
            only_retiring = (
                popped.retire_on_idle
                and not popped.stale
                and _alive(popped)
                and popped.cwd == cwd
                and popped.dirs_fingerprint == dirs_fp
                and popped.mcp_fingerprint == mcp_fp
                and popped.prompt_fingerprint == _reuse_prompt_fingerprint(agent, popped, forwarded)
            )
            should_clear_binding = not only_retiring
        if reap_popped and popped is not None:
            _reap_proc(agent, popped, claimed=True)
        if should_clear_binding:
            clear_binding(agent)
        return _start(agent, key, cwd, extra_dirs, dirs_fp, forwarded, agy_bin, model_id)


def _forwarded_mcp() -> ForwardedMcpConfig:
    """Forwarded user MCP servers when explicitly opted in, else none."""
    try:
        if not should_forward_mcp_servers():
            return ForwardedMcpConfig(entries=(), fingerprint="", secrets=())
        return load_forwarded_mcp_servers()
    except (Exception, SystemExit):
        logger.debug("forwarded MCP servers were not readable", exc_info=True)
        return ForwardedMcpConfig(entries=(), fingerprint="", secrets=())


def _should_include_tool_guidance(att: Any) -> bool:
    """True when the non-degraded ``hermes-tools`` UDS session bridge is attached."""
    return isinstance(att, dict) and not bool(att.get("degraded"))


def _reuse_prompt_fingerprint(
    agent: Any, current: Proc, forwarded: ForwardedMcpConfig
) -> str:
    """Fingerprint of the prompt this live child would use if reused.

    The live child's own secrets and tool-guidance attachment state are reused
    so the digest is computed the same way it was when the child opened; a
    first-turn child has no attachment yet.
    """
    att = getattr(current, "attachment", None)
    secrets = attachment_secrets(att) if isinstance(att, dict) else forwarded.secrets
    return prompt_fingerprint(
        compose_system_prompt(
            agent,
            extra_secrets=secrets,
            include_tool_guidance=_should_include_tool_guidance(att),
        )
    )


def resolve_configured_max_timeout() -> float:
    """Resolve the prompt hard ceiling, honoring monkeypatches on ``PROMPT_MAX_TIMEOUT``."""
    if PROMPT_MAX_TIMEOUT != _DEFAULT_PROMPT_MAX_TIMEOUT:
        return float(PROMPT_MAX_TIMEOUT)
    return resolve_prompt_max_timeout(default=PROMPT_MAX_TIMEOUT)


def prompt(
    agent: Any,
    proc: Proc,
    prompt_text: str | list,
    *,
    timeout: float | None = None,
    max_timeout: float | None = None,
) -> dict:
    """Send ``session/prompt`` and drain events without holding the session lock.

    Permission workers are started on this thread, each wrapped by a fresh
    ``propagate_context_to_thread`` call so concurrent decisions do not share
    one ``contextvars`` snapshot.
    """
    allow_short_shortcut = True
    if timeout is None:
        if PROMPT_TIMEOUT != _DEFAULT_PROMPT_TIMEOUT:
            timeout = PROMPT_TIMEOUT
        else:
            timeout = resolve_prompt_timeout(default=PROMPT_TIMEOUT)
            allow_short_shortcut = False
    with active_turn(agent, proc=proc):
        client = proc.client
        acp_session_id = proc.acp_session_id
        if client is None or not acp_session_id:
            raise AgyExitedError(_exit_code(proc))
        turn_queue: queue.Queue = queue.Queue()
        state = _ActivePromptState(
            turn_queue=turn_queue,
            client=client,
            acp_session_id=acp_session_id,
        )
        with _GUARD:
            state.entry_cancel_epoch = proc.cancel_epoch
            if proc.startup_cancelled:
                state.cancel_event.set()
                state.cancelled = True
            proc.active_prompt = state
        try:
            if proc.warn_queue is not None:
                _pull_warnings(proc, proc.warn_queue)
            set_cancel = getattr(client, "set_turn_cancel_event", None)
            if callable(set_cancel):
                set_cancel(state.cancel_event)
            client.register_queue(turn_queue)
            cancelled_early = False
            with state.lock:
                if state.cancelled or state.closing or state.cancel_event.is_set():
                    state.closing = True
                    cancelled_early = True
            if not cancelled_early:
                initial_params = {
                    "sessionId": acp_session_id,
                    "prompt": _prompt_blocks(prompt_text),
                }
                initial_write_timeout = min(float(timeout), _INITIAL_PROMPT_WRITE_TIMEOUT)
                initial_deadline = time.monotonic() + max(initial_write_timeout, 0.0)
                if not _acquire_lock_bounded(
                    state.write_serialize_lock,
                    deadline=initial_deadline,
                    cancel_event=state.cancel_event,
                ):
                    with state.lock:
                        if state.cancelled or state.closing or state.cancel_event.is_set():
                            state.closing = True
                            cancelled_early = True
                    if not cancelled_early:
                        raise ConnectionError("failed to write request")
                else:
                    try:
                        with state.lock:
                            if state.cancelled or state.closing or state.cancel_event.is_set():
                                state.closing = True
                                cancelled_early = True
                        if not cancelled_early and _client_supports_on_allocated(client):
                            allocated_initial: list[Any] = []

                            def _register_initial(initial_id: Any) -> None:
                                with state.lock:
                                    if (
                                        state.cancelled
                                        or state.closing
                                        or state.cancel_event.is_set()
                                    ):
                                        state.closing = True
                                        raise _EarlyCancelled()
                                    state.initial_prompt_id = initial_id
                                    state.active_prompt_id = initial_id
                                    if initial_id is not None:
                                        state.in_flight_ids.add(initial_id)
                                        state.prompt_order = [initial_id]
                                        state.prompt_submit_index[initial_id] = (
                                            state.next_prompt_index
                                        )
                                        state.next_prompt_index += 1
                                allocated_initial.append(initial_id)

                            try:
                                _send_prompt_request(
                                    client,
                                    initial_params,
                                    on_allocated=_register_initial,
                                    cancel_event=state.cancel_event,
                                    write_timeout=max(0.0, initial_deadline - time.monotonic()),
                                    deadline=initial_deadline,
                                )
                            except _EarlyCancelled:
                                cancelled_early = True
                            except AcpWriteUncertainError as exc:
                                with state.lock:
                                    if state.uncertain_error is None:
                                        state.uncertain_error = exc
                                    state.closing = True
                                proc.stale = True
                                raise
                            except (ConnectionError, EOFError):
                                with state.lock:
                                    if allocated_initial:
                                        failed_init = allocated_initial[0]
                                        state.in_flight_ids.discard(failed_init)
                                        if failed_init in state.prompt_order:
                                            state.prompt_order.remove(failed_init)
                                        state.prompt_submit_index.pop(failed_init, None)
                                        if state.initial_prompt_id == failed_init:
                                            state.initial_prompt_id = None
                                        if state.active_prompt_id == failed_init:
                                            state.active_prompt_id = None
                                    if state.cancelled or state.cancel_event.is_set():
                                        state.closing = True
                                        cancelled_early = True
                                if not cancelled_early:
                                    raise
                            else:
                                with state.lock:
                                    state.initial_written = True
                        elif not cancelled_early:
                            try:
                                initial_id, _boundary = _send_prompt_request(
                                    client,
                                    initial_params,
                                    cancel_event=state.cancel_event,
                                    write_timeout=max(0.0, initial_deadline - time.monotonic()),
                                    deadline=initial_deadline,
                                )
                            except AcpWriteUncertainError as exc:
                                with state.lock:
                                    if state.uncertain_error is None:
                                        state.uncertain_error = exc
                                    state.closing = True
                                proc.stale = True
                                raise
                            except (ConnectionError, EOFError):
                                with state.lock:
                                    if state.cancelled or state.cancel_event.is_set():
                                        state.closing = True
                                        cancelled_early = True
                                if not cancelled_early:
                                    raise
                            else:
                                with state.lock:
                                    state.initial_prompt_id = initial_id
                                    state.active_prompt_id = initial_id
                                    if initial_id is not None:
                                        state.in_flight_ids.add(initial_id)
                                        state.prompt_order = [initial_id]
                                        state.prompt_submit_index[initial_id] = (
                                            state.next_prompt_index
                                        )
                                        state.next_prompt_index += 1
                                    state.initial_written = True
                    finally:
                        state.write_serialize_lock.release()
            if cancelled_early:
                outcome: dict[str, Any] = {
                    "final_response": "",
                    "projected_messages": [],
                    "tool_iterations": 0,
                    "stop_reason": "cancelled",
                    "usage": None,
                    "context_used": None,
                    "context_window": None,
                    "session_title": None,
                    "available_commands": [],
                    "leading_steers": (),
                    "interrupted": True,
                }
                leftover = _drain_leftover_steer_text(agent)
                if leftover:
                    outcome["pending_steer"] = leftover
                return outcome
            return _drain_turn(
                agent,
                proc,
                client,
                turn_queue,
                float(timeout),
                max_timeout=max_timeout,
                allow_short_shortcut=allow_short_shortcut,
            )
        except Exception:
            if not _alive(proc):
                try:
                    client.fail_unclaimed("cancelled")
                except Exception:
                    logger.debug("fail_unclaimed after prompt exit failed", exc_info=True)
                try:
                    _reap_if_same(agent, proc)
                except Exception:
                    logger.debug("reap after prompt exit failed", exc_info=True)
            raise
        finally:
            with state.lock:
                state.closing = True
                stale_ids = tuple(state.in_flight_ids)
                state.in_flight_ids.clear()
                state.prompt_order.clear()
                state.prompt_submit_index.clear()
                state.steer_records.clear()
                state.pending_steer_projections.clear()
                state.completed_results.clear()
                state.notify_writers_done()
            with _GUARD:
                if proc.active_prompt is state:
                    proc.active_prompt = None
            set_cancel = getattr(client, "set_turn_cancel_event", None)
            if callable(set_cancel):
                try:
                    set_cancel(None)
                except Exception:
                    logger.debug("clearing turn cancel event failed", exc_info=True)
            discard = getattr(client, "discard_turn_ids", None)
            if stale_ids and callable(discard):
                try:
                    discard(stale_ids)
                except Exception:
                    logger.debug("discarding stale turn ids failed", exc_info=True)
            try:
                client.register_queue(proc.warn_queue)
            except Exception:
                logger.debug("restoring the warning queue failed", exc_info=True)


_ORIG_ACP_SEND_REQUEST = AcpClient.send_request
_ORIG_ACP_NOTIFY = AcpClient.notify
_ORIG_ACP_FAIL_UNCLAIMED = AcpClient.fail_unclaimed
_ORIG_ACP_SEND_PERMISSION_RESULT = AcpClient.send_permission_result


def _client_supports_on_allocated(client: Any) -> bool:
    send = getattr(client, "send_request", None)
    if not callable(send):
        return False
    if isinstance(client, AcpClient) and getattr(send, "__func__", None) is _ORIG_ACP_SEND_REQUEST:
        return True
    try:
        return "on_allocated" in inspect.signature(send).parameters
    except (TypeError, ValueError):
        return False


def _send_prompt_request(
    client: Any,
    params: dict[str, Any],
    *,
    pre_write_event: tuple[Any, ...] | None = None,
    on_allocated: Any = None,
    cancel_event: threading.Event | None = None,
    write_timeout: float | None = None,
    deadline: float | None = None,
) -> tuple[Any, bool]:
    """Send ``session/prompt`` passing only kwargs supported by ``client.send_request``."""
    send = client.send_request
    if isinstance(client, AcpClient) and getattr(send, "__func__", None) is _ORIG_ACP_SEND_REQUEST:
        msg_id = send(
            "session/prompt",
            params,
            pre_write_event=pre_write_event,
            on_allocated=on_allocated,
            cancel_event=cancel_event,
            write_timeout=write_timeout,
            deadline=deadline,
        )
        return msg_id, pre_write_event is not None
    try:
        sig_params = inspect.signature(send).parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig_params.values()
        )
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = False
    kwargs: dict[str, Any] = {}
    boundary_enqueued = False
    if pre_write_event is not None and ("pre_write_event" in sig_params or has_var_kw):
        kwargs["pre_write_event"] = pre_write_event
        boundary_enqueued = True
    if on_allocated is not None and "on_allocated" in sig_params:
        kwargs["on_allocated"] = on_allocated
    if cancel_event is not None and ("cancel_event" in sig_params or has_var_kw):
        kwargs["cancel_event"] = cancel_event
    if deadline is not None and ("deadline" in sig_params or has_var_kw):
        kwargs["deadline"] = deadline
    if write_timeout is not None and ("write_timeout" in sig_params or has_var_kw):
        kwargs["write_timeout"] = write_timeout
    elif (
        deadline is not None
        and "deadline" not in sig_params
        and ("write_timeout" in sig_params or has_var_kw)
    ):
        kwargs["write_timeout"] = max(0.0, deadline - time.monotonic())
    return send("session/prompt", params, **kwargs), boundary_enqueued


def _send_permission_result_bounded(
    client: Any,
    req_id: Any,
    result: dict[str, Any],
    *,
    write_timeout: float | None = None,
    cancel_event: threading.Event | None = None,
    deadline: float | None = None,
) -> bool:
    send = client.send_permission_result
    if (
        isinstance(client, AcpClient)
        and getattr(send, "__func__", None) is _ORIG_ACP_SEND_PERMISSION_RESULT
    ):
        return send(
            req_id,
            result,
            write_timeout=write_timeout,
            cancel_event=cancel_event,
            deadline=deadline,
        )
    try:
        sig_params = inspect.signature(send).parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig_params.values()
        )
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = False
    kwargs: dict[str, Any] = {}
    if cancel_event is not None and ("cancel_event" in sig_params or has_var_kw):
        kwargs["cancel_event"] = cancel_event
    if deadline is not None and ("deadline" in sig_params or has_var_kw):
        kwargs["deadline"] = deadline
    if write_timeout is not None and ("write_timeout" in sig_params or has_var_kw):
        kwargs["write_timeout"] = write_timeout
    elif (
        deadline is not None
        and "deadline" not in sig_params
        and ("write_timeout" in sig_params or has_var_kw)
    ):
        kwargs["write_timeout"] = max(0.0, deadline - time.monotonic())
    return bool(send(req_id, result, **kwargs))


def _notify_with_timeout(
    client: Any,
    method: str,
    params: dict[str, Any],
    *,
    write_timeout: float,
) -> None:
    notify = client.notify
    if isinstance(client, AcpClient) and getattr(notify, "__func__", None) is _ORIG_ACP_NOTIFY:
        notify(method, params, write_timeout=write_timeout)
        return
    try:
        sig_params = inspect.signature(notify).parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig_params.values()
        )
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = False
    if "write_timeout" in sig_params or has_var_kw:
        notify(method, params, write_timeout=write_timeout)
    else:
        notify(method, params)


def _fail_unclaimed_with_timeout(
    client: Any,
    outcome: str,
    *,
    write_timeout: float,
) -> None:
    fail_fn = client.fail_unclaimed
    if isinstance(client, AcpClient) and getattr(fail_fn, "__func__", None) is _ORIG_ACP_FAIL_UNCLAIMED:
        fail_fn(outcome, write_timeout=write_timeout)
        return
    try:
        sig_params = inspect.signature(fail_fn).parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig_params.values()
        )
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = False
    if "write_timeout" in sig_params or has_var_kw:
        fail_fn(outcome, write_timeout=write_timeout)
    else:
        fail_fn(outcome)


def _submit_steer(
    agent: Any,
    text: str,
    *,
    write_timeout: float = _STEER_WRITE_TIMEOUT,
) -> str:
    """Attempt one mid-turn steer and classify outcome as ``sent``, ``not_attempted``, or ``uncertain``.

    - ``"sent"``: concurrent ``session/prompt`` was written and turn ownership moved.
    - ``"not_attempted"``: refused before any bytes were written (no active prompt,
      closing/cancelled, blank text, or pre-write ``ConnectionError``/``EOFError``).
    - ``"uncertain"``: transport write failed after bytes may already have reached
      ``agy`` (``AcpWriteUncertainError``); child is marked stale, turn is closed
      with ``uncertain_error`` retained and an ``("eof", exc)`` event, and callers
      must NOT auto-replay the steer.
    """
    if not isinstance(text, str):
        return "not_attempted"
    cleaned = text.strip()
    if not cleaned:
        return "not_attempted"
    key = _map_key(agent)
    target_proc: Proc | None = None
    target: _ActivePromptState | None = None
    with _GUARD:
        candidates: list[Proc] = []
        mapped = _PROCS.get(key)
        if mapped is not None:
            candidates.append(mapped)
        for detached in _DETACHED_BY_KEY.get(key, ()):
            if all(existing is not detached for existing in candidates):
                candidates.append(detached)
        for proc in candidates:
            active = proc.active_prompt
            if active is not None and _alive(proc):
                target_proc = proc
                target = active
                break
    if target is None or target_proc is None:
        return "not_attempted"
    deadline = time.monotonic() + max(float(write_timeout), 0.0)
    with target.lock:
        if (
            target.closing
            or target.cancelled
            or target.cancel_event.is_set()
            or target.uncertain_error is not None
            or not target.initial_written
            or target.active_prompt_id is None
            or target.client is None
            or not target.acp_session_id
        ):
            return "not_attempted"
        client = target.client
        acp_session_id = target.acp_session_id
    params = {
        "sessionId": acp_session_id,
        "prompt": _prompt_blocks(cleaned),
    }
    if not _acquire_lock_bounded(
        target.write_serialize_lock,
        deadline=deadline,
        cancel_event=target.cancel_event,
    ):
        return "not_attempted"
    writer_active = False
    try:
        def _mark_uncertain(exc: BaseException) -> None:
            logger.warning(
                "mid-turn steer write failed after partial or uncertain output; delivery is uncertain"
            )
            with target.lock:
                if target.uncertain_error is None:
                    target.uncertain_error = exc
                target.closing = True
                target_proc.stale = True
                target.turn_queue.put(("eof", exc))

        if _client_supports_on_allocated(client):
            allocated_id: list[Any] = []

            def _register_steer(new_id: Any) -> None:
                nonlocal writer_active
                with target.lock:
                    if (
                        target.closing
                        or target.cancelled
                        or target.cancel_event.is_set()
                        or target.uncertain_error is not None
                        or not target.initial_written
                        or target.active_prompt_id is None
                        or new_id is None
                    ):
                        raise _SteerRefusedBeforeWrite()
                    seq = target.next_steer_seq
                    target.next_steer_seq += 1
                    submit_idx = target.next_prompt_index
                    target.next_prompt_index += 1
                    target.in_flight_ids.add(new_id)
                    target.prompt_order.append(new_id)
                    target.prompt_submit_index[new_id] = submit_idx
                    target.active_prompt_id = new_id
                    target.steer_records[new_id] = (seq, cleaned, target.activity_epoch)
                    target.pending_steer_projections.append((new_id, cleaned))
                    target.active_writers += 1
                    writer_active = True
                allocated_id.append(new_id)

            try:
                new_id, boundary_enqueued = _send_prompt_request(
                    client,
                    params,
                    pre_write_event=("steer_boundary",),
                    on_allocated=_register_steer,
                    cancel_event=target.cancel_event,
                    write_timeout=max(0.0, deadline - time.monotonic()),
                    deadline=deadline,
                )
            except _SteerRefusedBeforeWrite:
                return "not_attempted"
            except AcpWriteUncertainError as exc:
                _mark_uncertain(exc)
                return "uncertain"
            except (ConnectionError, EOFError):
                logger.debug("mid-turn steer session/prompt failed before write", exc_info=True)
                if allocated_id:
                    failed_id = allocated_id[0]
                    with target.lock:
                        target.in_flight_ids.discard(failed_id)
                        if failed_id in target.prompt_order:
                            target.prompt_order.remove(failed_id)
                        target.prompt_submit_index.pop(failed_id, None)
                        target.steer_records.pop(failed_id, None)
                        if target.pending_steer_projections:
                            target.pending_steer_projections = [
                                item
                                for item in target.pending_steer_projections
                                if item[0] != failed_id
                            ]
                        if target.active_prompt_id == failed_id:
                            target.active_prompt_id = (
                                target.prompt_order[-1] if target.prompt_order else None
                            )
                        target.turn_queue.put(("steer_aborted", failed_id))
                    discard = getattr(client, "discard_turn_ids", None)
                    if callable(discard):
                        try:
                            discard((failed_id,))
                        except Exception:
                            logger.debug("discarding rolled-back steer id failed", exc_info=True)
                return "not_attempted"
            except Exception as exc:
                if not allocated_id:
                    logger.debug(
                        "mid-turn steer session/prompt failed before allocation", exc_info=True
                    )
                    return "not_attempted"
                uncertain_exc = AcpWriteUncertainError(
                    f"mid-turn steer write failed unexpectedly; delivery uncertain: {exc}"
                )
                uncertain_exc.__cause__ = exc
                _mark_uncertain(uncertain_exc)
                return "uncertain"
            if new_id is None:
                return "not_attempted"
            if not boundary_enqueued:
                target.turn_queue.put(("steer_boundary", new_id))
            return "sent"

        # Compatibility fallback for in-memory fake clients without on_allocated.
        with target.lock:
            if (
                target.closing
                or target.cancelled
                or target.cancel_event.is_set()
                or target.uncertain_error is not None
                or not target.initial_written
                or target.active_prompt_id is None
                or target.client is None
                or not target.acp_session_id
            ):
                return "not_attempted"
            try:
                new_id, boundary_enqueued = _send_prompt_request(
                    client,
                    params,
                    pre_write_event=("steer_boundary",),
                    cancel_event=target.cancel_event,
                    write_timeout=max(0.0, deadline - time.monotonic()),
                    deadline=deadline,
                )
            except AcpWriteUncertainError as exc:
                logger.warning(
                    "mid-turn steer write failed after partial output; delivery is uncertain"
                )
                if target.uncertain_error is None:
                    target.uncertain_error = exc
                target.closing = True
                target_proc.stale = True
                target.turn_queue.put(("eof", exc))
                return "uncertain"
            except (ConnectionError, EOFError):
                logger.debug("mid-turn steer session/prompt failed before write", exc_info=True)
                return "not_attempted"
            except Exception as exc:
                logger.warning(
                    "mid-turn steer session/prompt failed unexpectedly; delivery is uncertain"
                )
                uncertain_exc = AcpWriteUncertainError(
                    f"mid-turn steer write failed unexpectedly; delivery uncertain: {exc}"
                )
                uncertain_exc.__cause__ = exc
                if target.uncertain_error is None:
                    target.uncertain_error = uncertain_exc
                target.closing = True
                target_proc.stale = True
                target.turn_queue.put(("eof", uncertain_exc))
                return "uncertain"
            if new_id is None:
                return "not_attempted"
            seq = target.next_steer_seq
            target.next_steer_seq += 1
            submit_idx = target.next_prompt_index
            target.next_prompt_index += 1
            target.in_flight_ids.add(new_id)
            target.prompt_order.append(new_id)
            target.prompt_submit_index[new_id] = submit_idx
            target.active_prompt_id = new_id
            target.steer_records[new_id] = (seq, cleaned, target.activity_epoch)
            target.pending_steer_projections.append((new_id, cleaned))
            if not boundary_enqueued:
                target.turn_queue.put(("steer_boundary", new_id))
            return "sent"
    finally:
        if writer_active:
            with target.lock:
                target.active_writers = max(0, target.active_writers - 1)
                target.notify_writers_done()
        target.write_serialize_lock.release()


def steer(agent: Any, text: str) -> bool:
    """Steer an active ``session/prompt`` turn via a concurrent ``session/prompt`` request.

    Returns ``True`` when the concurrent request was sent (or when transport
    write failed mid-frame with uncertain delivery, so callers do not
    automatically requeue a potentially-executed steer), or ``False`` when no
    steerable prompt is in flight or the send failed definitively before any
    bytes were written.
    """
    return _submit_steer(agent, text) in {"sent", "uncertain"}


def cancel(agent: Any) -> None:
    """Notify ``session/cancel`` and fail every permission this client still owns.

    A child published for startup is marked cancelled so the in-flight
    initialize, resume, load, new, or set_model call does not continue into
    ``session/prompt``. ``session/cancel`` is sent only once an ACP session id
    exists. Detached draining children for the same session key are also
    cancelled so overlapping replacement cannot hide an in-flight turn from
    interrupts.
    """
    key = _map_key(agent)
    targets: list[tuple[Proc, _ActivePromptState | None]] = []
    seen: set[int] = set()
    with _GUARD:
        mapped = _PROCS.get(key)
        if mapped is not None:
            seen.add(id(mapped))
            targets.append((mapped, mapped.active_prompt))
        for detached in _DETACHED_BY_KEY.get(key, ()):
            if id(detached) not in seen:
                seen.add(id(detached))
                targets.append((detached, detached.active_prompt))
        for proc, active in targets:
            proc.cancel_epoch += 1
            if proc.starting:
                proc.startup_cancelled = True
            if active is not None:
                active.cancel_event.set()
    for proc, active in targets:
        client = proc.client
        if client is not None:
            wake = getattr(client, "wake_writer", None)
            if callable(wake):
                try:
                    wake()
                except Exception:
                    logger.debug("wake_writer during cancel failed", exc_info=True)
        if active is not None:
            with active.lock:
                active.cancelled = True
        if client is None:
            continue
        acp_session_id = proc.acp_session_id
        cancel_write_failed = False
        if acp_session_id:
            try:
                _notify_with_timeout(
                    client,
                    "session/cancel",
                    {"sessionId": acp_session_id},
                    write_timeout=_CANCEL_WRITE_TIMEOUT,
                )
            except Exception:
                cancel_write_failed = True
                logger.debug("session cancel notification failed", exc_info=True)
        try:
            _fail_unclaimed_with_timeout(
                client, "cancelled", write_timeout=_CANCEL_WRITE_TIMEOUT
            )
        except Exception:
            logger.debug("fail_unclaimed during cancel failed", exc_info=True)
        if cancel_write_failed and active is not None and _alive(proc):
            proc.stale = True
            active.turn_queue.put(("cancel_undelivered",))


def close_session(agent: Any, *, proc: Proc | None = None) -> None:
    """Reap this session's child once. The persisted binding stays.

    When ``proc`` is provided, only that exact ``Proc`` identity is reaped so
    an ephemeral turn's finalizer never kills a replacement published under the
    same session key. When ``proc`` is ``None``, the currently mapped child for
    ``agent``'s key is force-reaped as before.

    An ephemeral key is dropped from ``_LOCKS`` when this closer is the last
    holder and the process map no longer has that key.
    """
    if proc is not None:
        _reap_if_same(agent, proc)
        return
    key = _map_key(agent)
    with _hold_key(key):
        mapped = _pop_for_reap(key)
        if mapped is None:
            return
        _reap_proc(agent, mapped, claimed=True)


def compact_session(agent: Any, *, timeout: float | None = None) -> dict[str, Any]:
    """Run ``/compact`` on the live ACP session and fold the meter forward.

    ``agy`` owns compaction, so this is a prompt, not a Hermes-side rewrite of
    the transcript. A session with no live child reports ``no_live_session``
    rather than spawning one just to compact.
    """
    with _compact_turn(agent) as proc:
        if proc is None:
            return {"compacted": False, "error": "no_live_session"}
        outcome = prompt(agent, proc, "/compact", timeout=timeout)
        _note_compaction(agent, outcome)
        return {
            "compacted": True,
            "stop_reason": outcome.get("stop_reason", ""),
            "usage": outcome.get("usage"),
            "context_used": outcome.get("context_used"),
            "context_window": outcome.get("context_window"),
        }


def _note_compaction(agent: Any, outcome: dict) -> None:
    """Advance the compression count and context meter after a ``/compact``."""
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None:
        return
    try:
        count = getattr(compressor, "compression_count", 0)
        base = count if isinstance(count, int) and not isinstance(count, bool) else 0
        setattr(compressor, "compression_count", base + 1)
    except Exception:
        logger.debug("compression count update failed", exc_info=True)
    context_used = _positive_int(outcome.get("context_used"))
    payload_prompt = context_used or _compact_prompt_tokens(outcome.get("usage"))
    try:
        update = getattr(compressor, "update_from_response", None)
        if callable(update) and payload_prompt is not None:
            update(
                {
                    "prompt_tokens": payload_prompt,
                    "completion_tokens": 0,
                    "total_tokens": payload_prompt,
                }
            )
        context_window = _positive_int(outcome.get("context_window"))
        if context_window is not None:
            setattr(compressor, "context_length", context_window)
    except Exception:
        logger.debug("context meter update after compact failed", exc_info=True)


def _compact_prompt_tokens(usage: Any) -> int | None:
    """Prompt size from a compact turn's usage; ACP ``inputTokens`` is uncached."""
    if not isinstance(usage, dict):
        return None
    total = _positive_int(usage.get("totalTokens", usage.get("total_tokens")))
    if total is not None:
        return total
    parts = (
        _positive_int(usage.get("inputTokens", usage.get("input_tokens"))),
        _positive_int(usage.get("cachedReadTokens", usage.get("cached_read_tokens"))),
        _positive_int(usage.get("cachedWriteTokens", usage.get("cached_write_tokens"))),
    )
    known = [part for part in parts if part is not None]
    return sum(known) if known else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def close_all(*, defer_active: bool = False) -> None:
    """Reap mapped children. Safe to call more than once, including at exit.

    When ``defer_active`` is true (plugin unload during hot-reload), idle
    children are popped from the registry immediately and handed to a single
    background daemon reaper so the caller never blocks on session locks, ACP
    close RPCs, or process waits; children with an active turn or startup in
    progress are marked to retire on idle and stay reachable for cancellation.
    When false (default, used at process exit), every mapped and detached child
    is force-reaped synchronously and any already-running reaps are awaited.
    """
    global _UNLOAD_EPOCH
    if defer_active:
        idle_to_reap: list[tuple[tuple[str, str], Proc]] = []
        with _GUARD:
            _UNLOAD_EPOCH += 1
            for key, proc in list(_PROCS.items()):
                if _ACTIVE_KEYS.get(key, 0) > 0 or proc.active_turns > 0 or proc.starting:
                    proc.retire_on_idle = True
                else:
                    _PROCS.pop(key, None)
                    _discard_detached_by_key_locked(key, proc)
                    proc.retire_on_idle = True
                    if not proc.reaped:
                        _DETACHED_PROCS.add(proc)
                        idle_to_reap.append((key, proc))
                    if _is_ephemeral_key(key) and _LOCK_REFS.get(key, 0) == 0:
                        _LOCKS.pop(key, None)
            for detached in _DETACHED_PROCS:
                detached.retire_on_idle = True
        if idle_to_reap:
            threading.Thread(
                target=_reap_idle_batch,
                args=(idle_to_reap,),
                name="hermes-agy-unload-reap",
                daemon=True,
            ).start()
        return

    to_reap: list[tuple[tuple[str, str] | None, Proc]] = []
    in_progress: list[Proc] = []
    seen_reap: set[int] = set()
    with _GUARD:
        for key, proc in list(_PROCS.items()):
            _PROCS.pop(key, None)
            _discard_detached_by_key_locked(key, proc)
            if proc.reaped:
                if not proc.reap_done.is_set() and all(
                    existing is not proc for existing in in_progress
                ):
                    in_progress.append(proc)
            else:
                proc.reaped = True
                _DETACHED_PROCS.add(proc)
                to_reap.append((key, proc))
                seen_reap.add(id(proc))
            if _is_ephemeral_key(key) and _LOCK_REFS.get(key, 0) == 0:
                _LOCKS.pop(key, None)
        for proc in list(_DETACHED_PROCS):
            if id(proc) in seen_reap:
                continue
            if proc.reaped:
                if not proc.reap_done.is_set() and all(
                    existing is not proc for existing in in_progress
                ):
                    in_progress.append(proc)
            else:
                proc.reaped = True
                to_reap.append((None, proc))
                seen_reap.add(id(proc))
        _DETACHED_BY_KEY.clear()

    for key, proc in to_reap:
        session_id = key[1] if key is not None else proc.hermes_session_id
        try:
            _reap_proc(_AgentKey(session_id), proc, claimed=True)
        except Exception:
            logger.debug("reaping child during close_all failed", exc_info=True)
        if key is not None:
            _release_idle_ephemeral_lock(key)

    wait_timeout = SESSION_CLOSE_TIMEOUT + REAP_WAIT_SECONDS + 4.0
    for proc in in_progress:
        finished = proc.reap_done.wait(timeout=wait_timeout)
        if not finished and _alive(proc):
            try:
                _terminate_group(proc.popen)
            except Exception:
                logger.debug("fallback process-group termination failed", exc_info=True)


def _reap_idle_batch(items: list[tuple[tuple[str, str], Proc]]) -> None:
    for key, proc in items:
        with _GUARD:
            if proc.reaped:
                continue
            proc.reaped = True
        try:
            _reap_proc(_AgentKey(key[1]), proc, claimed=True)
        except Exception:
            logger.debug("background reap of idle child failed", exc_info=True)
        finally:
            _release_idle_ephemeral_lock(key)


def _release_idle_ephemeral_lock(key: tuple[str, str]) -> None:
    if not _is_ephemeral_key(key):
        return
    with _GUARD:
        if key not in _PROCS and _LOCK_REFS.get(key, 0) == 0:
            _LOCKS.pop(key, None)


def has_live(agent: Any) -> bool:
    """True when this profile still has a running child for the agent."""
    proc = _lookup(agent)
    return proc is not None and _alive(proc)


def _start(
    agent: Any,
    key: tuple[str, str],
    cwd: str,
    extra_dirs: list[str],
    dirs_fp: str,
    forwarded: ForwardedMcpConfig,
    agy_bin: str | None,
    model_id: str | None,
) -> EnsureResult:
    att: Any = None
    proc: Proc | None = None
    published = False
    try:
        with _GUARD:
            start_epoch = _UNLOAD_EPOCH
        att = attachment(agent, add_dirs=extra_dirs, forwarded_mcp=forwarded)
        system_prompt = compose_system_prompt(
            agent,
            extra_secrets=attachment_secrets(att),
            include_tool_guidance=_should_include_tool_guidance(att),
        )
        prompt_fp = prompt_fingerprint(system_prompt)
        mcp_fp = str(att.get("mcp_fingerprint") or "")
        popen = _spawn(agy_bin, att.get("add_dirs_argv") or [])
        client = AcpClient(popen.stdin, popen.stdout, version=_CLIENT_VERSION)
        warn_queue: queue.Queue = queue.Queue()
        client.register_queue(warn_queue)
        proc = Proc(
            popen=popen,
            client=client,
            cwd=cwd,
            dirs_fingerprint=dirs_fp,
            attachment=att,
            child_registered=bool(att.get("listener_acquired")),
            listener_acquired=bool(att.get("listener_acquired")),
            warn_queue=warn_queue,
            hermes_session_id=key[1],
            agent_ref=agent,
            starting=True,
            prompt_fingerprint=prompt_fp,
            mcp_fingerprint=mcp_fp,
        )
        # Visible to cancel() before initialize/resume/load/new/set_model block.
        _procs_put(key, proc, start_epoch=start_epoch)
        published = True
        _start_stderr(proc)
        _initialize(proc)
        is_new = _open_acp_session(
            agent,
            proc,
            cwd,
            extra_dirs,
            dirs_fp,
            prompt_fp,
            mcp_fp,
            system_prompt,
            att,
        )
        _select_model(agent, proc, model_id)
        _apply_session_mode(agent, proc)
        _raise_if_startup_cancelled(proc)
        was_reaped = False
        with _GUARD:
            if proc.reaped:
                was_reaped = True
            else:
                proc.starting = False
                _pin_proc_to_active_turn_locked(key, proc)
        if was_reaped:
            raise AgyExitedError(_exit_code(proc))
        return EnsureResult(proc, is_new)
    except Exception:
        should_reap = False
        if proc is not None:
            with _GUARD:
                if published and _PROCS.get(key) is proc:
                    _PROCS.pop(key, None)
                _discard_detached_by_key_locked(key, proc)
                if not proc.reaped:
                    proc.reaped = True
                    _DETACHED_PROCS.add(proc)
                    should_reap = True
        if should_reap and proc is not None:
            _reap_proc(agent, proc, claimed=True)
        elif proc is None and att is not None:
            _release_attach(agent, att)
        raise


def _initialize(proc: Proc) -> None:
    result = _request(proc, "initialize", proc.client.initialize_params(), INITIALIZE_TIMEOUT)
    _pull_warnings(proc, proc.warn_queue)
    info = result.get("agentInfo") if isinstance(result, dict) else None
    version = ""
    if isinstance(info, dict) and info.get("version") not in (None, ""):
        version = str(info.get("version"))
    proc.agy_version = version
    capabilities = result.get("agentCapabilities") if isinstance(result, dict) else None
    proc.supports_system_prompt_append = _system_prompt_append_supported(capabilities)


def _system_prompt_append_supported(capabilities: Any) -> bool:
    """True only when ``agentCapabilities._meta.antigravity.systemPrompt.append`` is True.

    Anything less explicit stays off: an ``agy`` that does not advertise the
    field would accept ``_meta`` and quietly ignore the prompt.
    """
    meta = capabilities.get("_meta") if isinstance(capabilities, dict) else None
    antigravity = meta.get("antigravity") if isinstance(meta, dict) else None
    prompt = antigravity.get("systemPrompt") if isinstance(antigravity, dict) else None
    flag = prompt.get("append") if isinstance(prompt, dict) else None
    return flag is True


def _open_acp_session(
    agent: Any,
    proc: Proc,
    cwd: str,
    extra_dirs: list[str],
    dirs_fp: str,
    prompt_fp: str,
    mcp_fp: str,
    system_prompt: str,
    att: dict,
) -> bool:
    mcp_servers = _mcp_servers(att)
    binding = _read_binding(agent)
    resume_id = _matching_session_id(binding, cwd, dirs_fp, prompt_fp, mcp_fp)
    if resume_id:
        resumed = _try_existing(
            proc, "session/resume", resume_id, cwd, mcp_servers, RESUME_TIMEOUT, system_prompt
        )
        if resumed is None:
            resumed = _try_existing(
                proc, "session/load", resume_id, cwd, mcp_servers, LOAD_TIMEOUT, system_prompt
            )
        if resumed is not None:
            proc.acp_session_id = _session_id_of(resumed, resume_id)
            _record_session_models(proc, resumed)
            return False
        clear_binding(agent)
        _emit_resume_fallback(agent)
    elif isinstance(binding, dict) and str(binding.get("session_id") or ""):
        # A stored id that no longer matches this turn's identity must not be
        # resumed, and must not be left behind for the next turn either.
        clear_binding(agent)
    params: dict[str, Any] = {"cwd": cwd, "mcpServers": mcp_servers}
    if extra_dirs:
        params["additionalDirectories"] = list(extra_dirs)
    meta = _system_prompt_meta(proc, system_prompt)
    if meta is not None:
        params["_meta"] = meta
    created = _request(proc, "session/new", params, SESSION_NEW_TIMEOUT)
    _pull_warnings(proc, proc.warn_queue)
    session_id = created.get("sessionId") if isinstance(created, dict) else None
    if not isinstance(session_id, str) or not session_id:
        raise AcpRejectedError("session/new")
    proc.acp_session_id = session_id
    _record_session_models(proc, created)
    return True


def _mcp_servers(att: dict) -> list:
    entries = att.get("entries")
    if isinstance(entries, list) and entries:
        return [dict(item) for item in entries if isinstance(item, dict)]
    entry = att.get("entry")
    return [entry] if isinstance(entry, dict) else []


def _system_prompt_meta(proc: Proc, system_prompt: str) -> dict | None:
    """``_meta`` carrying the system prompt, or ``None`` when it cannot be sent."""
    if not system_prompt or proc.supports_system_prompt_append is not True:
        return None
    return {"antigravity": {"systemPrompt": {"append": system_prompt}}}


def _emit_resume_fallback(agent: Any) -> None:
    """Tell the operator once that the stored session could not be resumed."""
    emit = getattr(agent, "_emit_diagnostic_status", None)
    if not callable(emit):
        return
    try:
        emit(_RESUME_FALLBACK_NOTICE)
    except Exception:
        logger.debug("resume fallback notice was not delivered", exc_info=True)


def _try_existing(
    proc: Proc,
    method: str,
    session_id: str,
    cwd: str,
    mcp_servers: list,
    timeout: float,
    system_prompt: str = "",
) -> dict | None:
    params: dict[str, Any] = {"sessionId": session_id, "cwd": cwd, "mcpServers": mcp_servers}
    meta = _system_prompt_meta(proc, system_prompt)
    if meta is not None:
        params["_meta"] = meta
    try:
        result = _request(proc, method, params, timeout, terminal=False)
    except AcpRpcError:
        if not _alive(proc):
            _raise_dead(proc)
        return None
    except TimeoutError:
        if not _alive(proc):
            _raise_dead(proc)
        return None
    _pull_warnings(proc, proc.warn_queue)
    return result if isinstance(result, dict) else {}


def _record_session_models(proc: Proc, payload: Any) -> None:
    """Capture available model ids and per-family thought levels from ACP session state."""
    if not isinstance(payload, dict):
        return
    models = payload.get("models")
    available = models.get("availableModels") if isinstance(models, dict) else None
    if not isinstance(available, list):
        return
    ids: dict[str, str] = {}
    efforts_by_family: dict[str, set[str]] = {}
    for entry in available:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("modelId")
        if not isinstance(raw_id, str) or not raw_id.strip():
            continue
        mid = raw_id.strip()
        ids[mid.casefold()] = mid
        family_key, effort = split_model_effort(mid.casefold())
        if not family_key:
            continue
        efforts_by_family.setdefault(family_key, set())
        if effort in ACP_THOUGHT_LEVELS:
            efforts_by_family[family_key].add(effort)
    if not ids:
        return
    proc.available_model_ids = ids
    proc.family_efforts = {
        family_key: tuple(level for level in ACP_THOUGHT_LEVELS if level in levels)
        for family_key, levels in efforts_by_family.items()
    }


def _supported_efforts_for(proc: Proc, family: str) -> tuple[str, ...] | None:
    """Best-known offered thought levels for *family*: live session first, then cache."""
    if not family:
        return None
    family_key = family.casefold()
    if family_key in proc.family_efforts:
        return proc.family_efforts[family_key]
    return supported_reasoning_efforts(family)


def _select_model(agent: Any, proc: Proc, model_id: str | None) -> None:
    """Select the model and apply Hermes's reasoning effort (defaulting bare models to high)."""
    if proc.client is None or not proc.acp_session_id:
        return
    family, model_effort = split_model_effort(model_id)
    effective_family = family or proc.current_family
    supported = _supported_efforts_for(proc, effective_family)
    override = resolve_thought_level(agent, model_id, supported_levels=supported)
    if model_id:
        previous_family = proc.current_family
        if family:
            if previous_family and family.casefold() != previous_family.casefold():
                proc.applied_thought_level = None
            proc.current_family = family
        if supported == ():
            target_effort: str | None = None
        elif override is not None:
            target_effort = override
        elif model_effort is not None:
            target_effort = model_effort
        else:
            target_effort = default_thought_level(supported)

        if supported == ():
            wire_model_id = proc.available_model_ids.get(model_id.casefold(), model_id)
        else:
            wire_model_id = model_id
            if family and target_effort:
                candidate_key = f"{family}-{target_effort}".casefold()
                advertised = proc.available_model_ids.get(candidate_key)
                if advertised is not None:
                    wire_model_id = advertised

        params = {"sessionId": proc.acp_session_id, "modelId": wire_model_id}
        try:
            _request(proc, "session/set_model", params, SET_MODEL_TIMEOUT, terminal=False)
            _, wire_effort = split_model_effort(wire_model_id.casefold())
            if supported == ():
                proc.applied_thought_level = None
            elif wire_effort is not None:
                if override is not None and override != wire_effort:
                    if _set_config_option(proc, "thought_level", override):
                        proc.applied_thought_level = override
                    else:
                        proc.applied_thought_level = wire_effort
                elif wire_model_id != model_id:
                    proc.applied_thought_level = wire_effort
                else:
                    proc.applied_thought_level = None
            elif (
                target_effort is not None
                and target_effort != proc.applied_thought_level
                and _set_config_option(proc, "thought_level", target_effort)
            ):
                proc.applied_thought_level = target_effort
            return
        except AcpRpcError as exc:
            if not _alive(proc):
                _raise_dead(proc)
            message = exc.rpc_message or str(exc)
            if is_auth_failure_text(message) or is_auth_failure_text(_stderr_text(proc)):
                raise AuthRequiredError() from exc
        except TimeoutError:
            if not _alive(proc):
                _raise_dead(proc)
            raise
        _request(
            proc,
            "session/set_config_option",
            {"sessionId": proc.acp_session_id, "configId": "model", "value": family or model_id},
            SET_MODEL_TIMEOUT,
        )
        if target_effort:
            _request(
                proc,
                "session/set_config_option",
                {
                    "sessionId": proc.acp_session_id,
                    "configId": "thought_level",
                    "value": target_effort,
                },
                SET_MODEL_TIMEOUT,
            )
            proc.applied_thought_level = target_effort
        else:
            proc.applied_thought_level = None
        return
    if (
        override is not None
        and override != proc.applied_thought_level
        and _set_config_option(proc, "thought_level", override)
    ):
        proc.applied_thought_level = override


def _apply_session_mode(agent: Any, proc: Proc) -> None:
    """Send the ACP mode when it changed; a fresh child has applied nothing yet."""
    if proc.client is None or not proc.acp_session_id:
        return
    mode = resolve_acp_mode(agent)
    if mode == proc.applied_mode:
        return
    if _set_config_option(proc, "mode", mode):
        proc.applied_mode = mode


def _set_config_option(proc: Proc, config_id: str, value: str) -> bool:
    """Best-effort ``session/set_config_option``: death and auth still raise.

    Returns ``True`` only when the RPC succeeded, so callers record an applied
    value only when ``agy`` accepted it and retry a refused one next turn.
    """
    params = {"sessionId": proc.acp_session_id, "configId": config_id, "value": value}
    try:
        _request(proc, "session/set_config_option", params, SET_MODEL_TIMEOUT, terminal=False)
        return True
    except AcpRpcError as exc:
        if not _alive(proc):
            _raise_dead(proc)
        message = exc.rpc_message or str(exc)
        if is_auth_failure_text(message) or is_auth_failure_text(_stderr_text(proc)):
            raise AuthRequiredError() from exc
        logger.debug("set_config_option %s was refused", config_id, exc_info=True)
        return False
    except TimeoutError:
        if not _alive(proc):
            _raise_dead(proc)
        raise


def _request(
    proc: Proc,
    method: str,
    params: dict,
    timeout: float,
    *,
    terminal: bool = True,
) -> dict:
    _raise_if_startup_cancelled(proc)
    client = proc.client
    if client is None:
        _raise_dead(proc)
    try:
        result = client.request(method, params, timeout)
    except AcpRpcError as exc:
        _raise_if_startup_cancelled(proc)
        if not _alive(proc):
            _raise_dead(proc)
        if terminal:
            _raise_rpc(proc, method, exc)
        raise
    except (EOFError, ConnectionError, BrokenPipeError):
        _raise_dead(proc)
    except TimeoutError:
        _raise_if_startup_cancelled(proc)
        if not _alive(proc):
            _raise_dead(proc)
        raise
    _raise_if_startup_cancelled(proc)
    if not isinstance(result, dict):
        return {}
    return result


def _raise_if_startup_cancelled(proc: Proc) -> None:
    if proc.startup_cancelled:
        raise _StartupCancelled()


def _raise_rpc(proc: Proc, method: str, exc: AcpRpcError) -> None:
    message = exc.rpc_message or str(exc)
    if is_auth_failure_text(message) or is_auth_failure_text(_stderr_text(proc)):
        raise AuthRequiredError() from exc
    reason, _eligible = classify_error_text(message)
    if reason in _RATE_REASONS:
        raise TransportSignal(reason) from exc
    code = exc.code
    rpc_code = code if isinstance(code, int) else None
    if code in _RPC_REJECT or str(code) in {"-32601", "-32602"}:
        if rpc_code is None:
            try:
                rpc_code = int(code)
            except (TypeError, ValueError):
                rpc_code = None
        raise AcpRejectedError(method, rpc_code=rpc_code) from exc
    raise AcpRejectedError(method, rpc_code=rpc_code, detail=message) from exc


def _raise_dead(proc: Proc) -> None:
    # Stdout EOF can win the race against the stderr reader. Wait until that
    # reader finishes, or for the process exit that closes the pipe.
    _exit_code(proc)
    proc.stderr_done.wait(timeout=1.0)
    text = _stderr_text(proc)
    if is_auth_failure_text(text):
        raise AuthRequiredError()
    reason, _eligible = classify_error_text(text)
    if reason in _RATE_REASONS:
        raise TransportSignal(reason)
    raise AgyExitedError(_exit_code(proc))


def _activity_bounds(
    timeout: float,
    max_timeout: float | None = None,
    *,
    allow_short_shortcut: bool = True,
) -> tuple[float, float]:
    """Return ``(idle, hard)`` deadlines for one prompt wait.

    Ordering policy: ``hard = max(idle, ceiling)``, so the hard turn ceiling is
    never shorter than one idle window.

    When ``max_timeout`` is passed explicitly or ``PROMPT_MAX_TIMEOUT`` has been
    monkeypatched, that ceiling is used directly (including when ``idle < 10s``).
    Direct short-timeout callers with ``allow_short_shortcut=True`` and no
    explicit ceiling keep the legacy ``max(idle * 4.0, idle)`` ceiling so hang
    tests finish promptly without consulting plugin config. Production config
    callers set ``allow_short_shortcut=False`` or pass ``max_timeout`` so valid
    configured ``prompt_timeout < 10s`` honors ``prompt_max_timeout``.
    """
    idle = float(timeout)
    if max_timeout is not None:
        return idle, max(idle, float(max_timeout))
    if PROMPT_MAX_TIMEOUT != _DEFAULT_PROMPT_MAX_TIMEOUT:
        return idle, max(idle, float(PROMPT_MAX_TIMEOUT))
    if allow_short_shortcut and idle < 10.0:
        return idle, max(idle * 4.0, idle)
    ceiling = resolve_prompt_max_timeout(default=PROMPT_MAX_TIMEOUT)
    return idle, max(idle, ceiling)


def _fail_closed_partial_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Fail-closed placeholder for one partial row whose redaction raised unexpectedly."""
    role = row.get("role")
    if role == "tool" and "tool_call_id" in row:
        return {
            "role": "tool",
            "tool_call_id": row["tool_call_id"],
            "content": "<REDACTED>",
        }
    if role == "assistant" and isinstance(row.get("tool_calls"), list) and row["tool_calls"]:
        safe_calls: list[dict[str, Any]] = []
        for call in row["tool_calls"]:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            safe_calls.append(
                {
                    "id": call.get("id", ""),
                    "type": call.get("type", "function"),
                    "function": {
                        "name": fn.get("name", "unknown"),
                        "arguments": '{"redacted": "<REDACTED>"}',
                    },
                }
            )
        return {"role": "assistant", "content": None, "tool_calls": safe_calls}
    if role == "assistant":
        return {"role": "assistant", "content": "<REDACTED>"}
    return None


def _attach_partial_messages(
    exc: BaseException,
    projector: AcpTurnProjector,
    extra_secrets: tuple[str, ...],
) -> None:
    """Attach scrubbed partial projected rows and tool-activity flag to a mid-turn failure."""
    try:
        setattr(exc, "had_tool_activity", bool(projector.saw_tool_activity))
    except Exception:
        logger.debug("recording partial tool activity flag failed", exc_info=True)
    try:
        rows = projector.partial_messages()
    except Exception:
        logger.debug("capturing partial projected messages failed", exc_info=True)
        return
    if rows:
        safe_rows: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                redact_projected_messages([row], extra_secrets=extra_secrets)
                safe_rows.append(row)
            except Exception:
                logger.debug("redacting one partial projected row failed", exc_info=True)
                fallback_row = _fail_closed_partial_row(row)
                if fallback_row is not None:
                    safe_rows.append(fallback_row)
        rows = safe_rows
    try:
        setattr(exc, "partial_messages", rows)
    except Exception:
        logger.debug("attaching partial projected messages failed", exc_info=True)
    try:
        leading = projector.leading_steers
    except Exception:
        logger.debug("capturing leading steers failed", exc_info=True)
        leading = ()
    if leading:
        safe_leading: list[str] = []
        for item in leading:
            if not isinstance(item, str) or not item.strip():
                continue
            safe_leading.append(_scrub_log_text(item, extra_secrets))
        if safe_leading:
            try:
                setattr(exc, "leading_steers", tuple(safe_leading))
            except Exception:
                logger.debug("attaching leading steers failed", exc_info=True)


def _prompt_blocks(prompt_text: Any) -> list:
    if isinstance(prompt_text, str):
        return [{"type": "text", "text": prompt_text}]
    if isinstance(prompt_text, list):
        return prompt_text
    return [{"type": "text", "text": "" if prompt_text is None else str(prompt_text)}]


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _extract_usage_counter(raw: dict[str, Any], aliases: tuple[str, ...]) -> int | None:
    for key in aliases:
        val = _non_negative_int(raw.get(key))
        if val is not None:
            return val
    return None


@dataclass
class _UsageAccumulator:
    """Canonical camelCase ACP usage sum across superseded and final responses.

    Every completed prompt response in a turn counts as a segment (even when
    ``usage`` is ``None``, ``{}``, or contains only invalid counters).
    ``totalTokens`` is emitted only when every completed segment reported a
    valid non-negative integer ``totalTokens``/``total_tokens``; otherwise it is
    omitted so downstream accounting derives an exact total from the remaining
    counters rather than mixing partial totals with full component sums.
    """

    totals: dict[str, int] = field(default_factory=dict)
    _segments: int = 0
    _total_segments: int = 0

    def add(self, raw: Any) -> None:
        self._segments += 1
        if not isinstance(raw, dict):
            return
        extracted: dict[str, int] = {}
        for canonical, aliases in _USAGE_COUNTER_SPECS:
            val = _extract_usage_counter(raw, aliases)
            if val is not None:
                extracted[canonical] = val
        if not extracted:
            return
        if "totalTokens" in extracted:
            self._total_segments += 1
        for key, val in extracted.items():
            self.totals[key] = self.totals.get(key, 0) + val

    def build(self) -> dict[str, int] | None:
        if not self.totals:
            return None
        out = dict(self.totals)
        if self._total_segments != self._segments:
            out.pop("totalTokens", None)
        return out or None


def _drain_leftover_steer_text(agent: Any) -> str | None:
    """Drain any leftover steer text still queued on ``agent`` at turn exit."""
    leftover_fn = getattr(agent, "_drain_leftover_steer", None) or getattr(
        agent, "_drain_pending_steer", None
    )
    if not callable(leftover_fn):
        return None
    try:
        leftover = leftover_fn()
    except Exception:
        logger.debug("draining leftover steer failed", exc_info=True)
        return None
    if isinstance(leftover, str) and leftover.strip():
        return leftover.strip()
    return None


def _scrub_log_text(text: str, extra_secrets: tuple[str, ...]) -> str:
    if not extra_secrets or not text:
        return text
    try:
        return scrub_exact_text(text, extra_secrets)
    except Exception:
        return "<REDACTED>"


def _requeue_undelivered_steers(agent: Any, steers: Sequence[str]) -> list[str]:
    """Best-effort re-queue of drained-but-undelivered steers back onto ``agent.steer``."""
    if not steers:
        return []
    cleaned = [text for text in steers if isinstance(text, str) and text.strip()]
    if not cleaned:
        return []
    steer_fn = getattr(agent, "steer", None) if agent is not None else None
    if not callable(steer_fn):
        return cleaned
    remaining: list[str] = []
    for text in cleaned:
        try:
            accepted = steer_fn(text)
        except Exception:
            logger.debug("re-queuing undelivered steer onto agent failed", exc_info=True)
            remaining.append(text)
            continue
        if accepted is False:
            remaining.append(text)
    return remaining


def _drain_turn(
    agent: Any,
    proc: Proc,
    client: AcpClient,
    turn_queue: queue.Queue,
    timeout: float,
    *,
    max_timeout: float | None = None,
    allow_short_shortcut: bool = True,
) -> dict:
    idle, hard = _activity_bounds(
        timeout, max_timeout=max_timeout, allow_short_shortcut=allow_short_shortcut
    )
    started = time.monotonic()
    hard_deadline = started + hard
    idle_deadline = min(started + idle, hard_deadline)
    attachment = proc.attachment if isinstance(proc.attachment, dict) else None
    extra_secrets = attachment_secrets(attachment) if attachment is not None else ()  # pyright: ignore[reportArgumentType] - TypedDict is a dict
    projector = AcpTurnProjector(agent, extra_secrets=extra_secrets)
    state = proc.active_prompt
    usage_acc = _UsageAccumulator()
    undelivered_steers: list[tuple[int, str]] = []
    local_steer_seq = 0

    def _alloc_steer_seq() -> int:
        nonlocal local_steer_seq
        if state is not None:
            with state.lock:
                seq = state.next_steer_seq
                state.next_steer_seq += 1
                return seq
        seq = local_steer_seq
        local_steer_seq += 1
        return seq

    def _ordered_undelivered_texts() -> list[str]:
        return [
            text
            for _seq, text in sorted(undelivered_steers, key=lambda item: item[0])
            if isinstance(text, str) and text.strip()
        ]

    def _flush_pending_steer_projections(
        up_to_submit_index: int | None = None,
        *,
        steer_id: Any = None,
    ) -> int:
        if state is None:
            return 0
        with state.lock:
            if not state.pending_steer_projections:
                return 0
            if up_to_submit_index is None and steer_id is None:
                pending = list(state.pending_steer_projections)
                state.pending_steer_projections.clear()
            elif steer_id is not None:
                pending = []
                remaining_proj: list[tuple[Any, str]] = []
                for item in state.pending_steer_projections:
                    if item[0] == steer_id:
                        pending.append(item)
                    else:
                        remaining_proj.append(item)
                state.pending_steer_projections = remaining_proj
            else:
                pending = []
                remaining_proj = []
                for item in state.pending_steer_projections:
                    pid = item[0]
                    p_idx = state.prompt_submit_index.get(pid)
                    if p_idx is None or p_idx > up_to_submit_index:
                        remaining_proj.append(item)
                        continue
                    pending.append(item)
                state.pending_steer_projections = remaining_proj
        for pid, steer_text in pending:
            if isinstance(steer_text, str) and steer_text:
                projector.on_user_steer(steer_text, steer_id=pid)
        return len(pending)

    def _handle_steer_boundary(boundary_id: Any) -> None:
        if state is None or boundary_id is None:
            return
        pending: list[tuple[Any, str]] = []
        with state.lock:
            rec = state.steer_records.get(boundary_id)
            if rec is not None:
                state.steer_records[boundary_id] = (rec[0], rec[1], state.activity_epoch)
            if state.pending_steer_projections:
                remaining_proj: list[tuple[Any, str]] = []
                for item in state.pending_steer_projections:
                    if item[0] == boundary_id:
                        pending.append(item)
                    else:
                        remaining_proj.append(item)
                state.pending_steer_projections = remaining_proj
        for pid, steer_text in pending:
            if isinstance(steer_text, str) and steer_text:
                projector.on_user_steer(steer_text, steer_id=pid)

    def _classify_and_record_steer_error(
        exc: BaseException,
        msg_id: Any,
        *,
        settling: bool = False,
    ) -> _ErrorDisposition:
        disp = _ErrorDisposition()
        if state is None:
            return disp
        rejected_steer_entry: tuple[int, str] | None = None
        with state.lock:
            if msg_id is not None and msg_id not in state.in_flight_ids:
                disp.stale = True
            elif msg_id is not None and msg_id in state.steer_records:
                disp.submit_idx = state.prompt_submit_index.get(msg_id)
                seq, steer_text, submit_epoch = state.steer_records.pop(msg_id)
                state.in_flight_ids.discard(msg_id)
                if msg_id in state.prompt_order:
                    state.prompt_order.remove(msg_id)
                is_definitive = (
                    isinstance(exc, AcpRpcError)
                    and exc.code in _ADMISSION_REJECTION_CODES
                    and state.activity_epoch == submit_epoch
                )
                if is_definitive:
                    disp.definitive_steer_rejection = True
                    if isinstance(steer_text, str) and steer_text.strip():
                        rejected_steer_entry = (seq, steer_text.strip())
                    if state.pending_steer_projections:
                        state.pending_steer_projections = [
                            item
                            for item in state.pending_steer_projections
                            if item[0] != msg_id
                        ]
                    if not settling:
                        newest_live_idx = max(
                            (state.prompt_submit_index.get(pid, -1) for pid in state.prompt_order),
                            default=-1,
                        )
                        newest_done = (
                            max(state.completed_results, key=lambda item: item[0])
                            if state.completed_results
                            else None
                        )
                        if newest_done is not None and newest_done[0] > newest_live_idx:
                            disp.terminal_result = newest_done[2]
                            disp.needs_settle = bool(state.in_flight_ids)
                            state.active_prompt_id = None
                            state.closing = True
                        elif state.prompt_order:
                            disp.resumed_id = state.prompt_order[-1]
                            state.active_prompt_id = disp.resumed_id
                            disp.keep_draining = True
                        elif newest_done is not None:
                            disp.terminal_result = newest_done[2]
                            state.active_prompt_id = None
                            state.closing = True
                        else:
                            state.active_prompt_id = None
                            state.closing = True
                elif not settling:
                    if (
                        state.active_prompt_id is not None
                        and msg_id != state.active_prompt_id
                    ):
                        disp.superseded = True
                    else:
                        state.closing = True
            else:
                if msg_id is not None:
                    disp.submit_idx = state.prompt_submit_index.get(msg_id)
                    state.in_flight_ids.discard(msg_id)
                    if msg_id in state.prompt_order:
                        state.prompt_order.remove(msg_id)
                if not settling:
                    if (
                        msg_id is not None
                        and state.active_prompt_id is not None
                        and msg_id != state.active_prompt_id
                    ):
                        disp.superseded = True
                    else:
                        state.closing = True
        if disp.definitive_steer_rejection:
            if rejected_steer_entry is not None:
                undelivered_steers.append(rejected_steer_entry)
            if msg_id is not None:
                projector.retract_user_steer(msg_id)
        return disp

    def _raise_if_uncertain() -> None:
        if state is None:
            return
        with state.lock:
            uncertain = state.uncertain_error
        if uncertain is not None:
            proc.stale = True
            if client is not None:
                try:
                    _fail_unclaimed_with_timeout(
                        client, "cancelled", write_timeout=_CANCEL_WRITE_TIMEOUT
                    )
                except Exception:
                    logger.debug("fail_unclaimed after uncertain write failed", exc_info=True)
            try:
                _reap_if_same(agent, proc)
            except Exception:
                logger.debug("reap after uncertain write failed", exc_info=True)
            raise uncertain

    def _finish_turn(result: dict[str, Any]) -> dict[str, Any]:
        _raise_if_uncertain()
        if client is not None and getattr(client, "transport_retired", False):
            proc.stale = True
        _flush_pending_steer_projections()
        stop_reason = result.get("stopReason") or result.get("stop_reason") or ""
        if not isinstance(stop_reason, str):
            stop_reason = str(stop_reason)
        projected = projector.finish(interrupted=(stop_reason == "cancelled"))
        final_usage = usage_acc.build()
        leftover = _drain_leftover_steer_text(agent)
        if leftover:
            undelivered_steers.append((_alloc_steer_seq(), leftover))
        outcome: dict[str, Any] = {
            "final_response": projected.final_response,
            "projected_messages": projected.projected_messages,
            "tool_iterations": projected.tool_iterations,
            "stop_reason": stop_reason,
            "usage": final_usage,
            "context_used": projected.context_used,
            "context_window": projected.context_window,
            "session_title": projected.session_title,
            "available_commands": projected.available_commands,
            "leading_steers": projected.leading_steers,
            "interrupted": stop_reason == "cancelled",
        }
        ordered = _ordered_undelivered_texts()
        if ordered:
            outcome["pending_steer"] = "\n\n".join(ordered)
        return outcome

    def _compute_settle_deadline(current_idle_deadline: float) -> float:
        return min(
            current_idle_deadline,
            time.monotonic() + min(idle, _PREDECESSOR_SETTLE_MAX),
        )

    def _await_active_writers(settle_deadline: float) -> None:
        if state is None:
            return
        timed_out = False
        with state.lock:
            while state.active_writers > 0:
                if state.uncertain_error is not None:
                    break
                remaining = settle_deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                state.writers_done.wait(timeout=min(remaining, 0.05))
        _raise_if_uncertain()
        if timed_out:
            proc.stale = True
            err = AcpWriteUncertainError(
                "active steer write did not finish before turn completion"
            )
            with state.lock:
                if state.uncertain_error is None:
                    state.uncertain_error = err
                state.closing = True
            _raise_if_uncertain()

    def _settle_predecessors(settle_deadline: float) -> None:
        if state is None:
            return
        while True:
            with state.lock:
                uncertain = state.uncertain_error
                no_in_flight = not state.in_flight_ids
            if uncertain is not None:
                _raise_if_uncertain()
            if no_in_flight:
                return
            remaining = settle_deadline - time.monotonic()
            if remaining <= 0:
                _raise_if_uncertain()
                proc.stale = True
                return
            try:
                ev = turn_queue.get(timeout=min(remaining, _STEER_POLL_WAIT))
            except queue.Empty:
                _raise_if_uncertain()
                if settle_deadline - time.monotonic() <= 0:
                    with state.lock:
                        still_open = bool(state.in_flight_ids)
                    if still_open:
                        proc.stale = True
                    return
                continue
            ev_kind = ev[0] if ev else ""
            if ev_kind == "steer_boundary":
                boundary_id = ev[1] if len(ev) > 1 else None
                _handle_steer_boundary(boundary_id)
                continue
            if ev_kind == "steer_aborted":
                aborted_id = ev[1] if len(ev) > 1 else None
                if aborted_id is not None:
                    projector.retract_user_steer(aborted_id)
                continue
            if ev_kind == "done":
                res = ev[1] if len(ev) > 1 and isinstance(ev[1], dict) else {}
                pid = ev[2] if len(ev) > 2 else None
                stale_ev = False
                with state.lock:
                    if pid is not None and pid not in state.in_flight_ids:
                        stale_ev = True
                    elif pid is not None:
                        submit_idx = state.prompt_submit_index.get(
                            pid, len(state.completed_results)
                        )
                        state.in_flight_ids.discard(pid)
                        if pid in state.prompt_order:
                            state.prompt_order.remove(pid)
                        state.steer_records.pop(pid, None)
                        state.completed_results.append((submit_idx, pid, res))
                if not stale_ev:
                    usage_acc.add(res.get("usage"))
                continue
            if ev_kind == "error":
                err_exc = ev[1] if len(ev) > 1 else RuntimeError("ACP prompt failed")
                pid = ev[2] if len(ev) > 2 else None
                disp = _classify_and_record_steer_error(err_exc, pid, settling=True)
                if not disp.stale:
                    logger.debug(
                        "settled predecessor error id=%s: %s",
                        pid,
                        _scrub_log_text(str(err_exc), extra_secrets),
                    )
                continue
            if ev_kind == "update":
                params = ev[1] if len(ev) > 1 else {}
                with state.lock:
                    state.activity_epoch += 1
                _note_update(proc, params)
                projector.on_update(params)
                continue
            if ev_kind == "permission":
                req_id = ev[1] if len(ev) > 1 else None
                with state.lock:
                    state.activity_epoch += 1
                if req_id is not None and client is not None:
                    perm_remaining = settle_deadline - time.monotonic()
                    if perm_remaining > 0:
                        try:
                            sent = _send_permission_result_bounded(
                                client,
                                req_id,
                                {"outcome": {"outcome": "cancelled"}},
                                write_timeout=min(perm_remaining, 0.5),
                                cancel_event=state.cancel_event,
                            )
                            if not sent and getattr(client, "transport_retired", False):
                                proc.stale = True
                                logger.debug(
                                    "cancelling permission during settle retired fallback transport"
                                )
                        except AcpWriteUncertainError:
                            proc.stale = True
                            logger.debug(
                                "cancelling permission during settle failed with uncertain write",
                                exc_info=True,
                            )
                        except Exception:
                            if getattr(client, "transport_retired", False):
                                proc.stale = True
                            logger.debug(
                                "cancelling permission during settle failed", exc_info=True
                            )
                    else:
                        proc.stale = True
                continue
            if ev_kind == "eof":
                eof_exc = ev[1] if len(ev) > 1 else None
                proc.stale = True
                if isinstance(eof_exc, AcpWriteUncertainError):
                    with state.lock:
                        if state.uncertain_error is None:
                            state.uncertain_error = eof_exc
                    _raise_if_uncertain()
                _raise_if_uncertain()
                return

    def _poll_agent_steer(remaining_budget: float) -> None:
        if remaining_budget <= 0:
            return
        if state is not None:
            with state.lock:
                if (
                    state.closing
                    or state.cancelled
                    or state.cancel_event.is_set()
                    or state.uncertain_error is not None
                ):
                    return
        drain_fn = getattr(agent, "_drain_pending_steer", None)
        if not callable(drain_fn):
            return
        try:
            drained = drain_fn()
        except Exception:
            logger.debug("draining pending steer failed", exc_info=True)
            return
        if not isinstance(drained, str) or not drained.strip():
            return
        cleaned = drained.strip()
        status = "not_attempted"
        try:
            status = _submit_steer(
                agent,
                cleaned,
                write_timeout=min(_STEER_WRITE_TIMEOUT, max(0.05, remaining_budget)),
            )
        except Exception:
            logger.debug("forwarding drained steer failed", exc_info=True)
            status = "not_attempted"
        if status == "not_attempted":
            undelivered_steers.append((_alloc_steer_seq(), cleaned))

    def _expired() -> None:
        if _alive(proc):
            _abandon_live_prompt(proc)
            raise AgyPromptTimeoutError(
                idle_timeout=idle,
                hard_timeout=hard,
                hit_hard=(time.monotonic() >= hard_deadline),
            )
        try:
            client.fail_unclaimed("cancelled")
        except Exception:
            logger.debug("fail_unclaimed after prompt exit failed", exc_info=True)
        _raise_dead(proc)

    # Steer delivery semantics:
    # - Locally undelivered steers (refused before write / drained at exit) and
    #   definitive pre-execution admission rejections (-32600/-32601/-32602 with
    #   zero post-steer update/permission activity) are preserved in submission
    #   order in ``undelivered_steers`` (returned in ``outcome["pending_steer"]``
    #   or re-queued via ``agent.steer`` / ``exc.pending_steer`` on failure) and
    #   retracted from the projected transcript.
    # - Execution/internal errors (e.g. -32603, -32000..-32099, non-RPC errors,
    #   or any error after post-steer activity) and uncertain transport writes
    #   (``AcpWriteUncertainError``), ambiguous transport EOF, or prompt timeout
    #   after a steer write are intentionally NOT auto-replayed.
    try:
        while True:
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0:
                _expired()
            _poll_agent_steer(remaining)
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0:
                _expired()
            drain_fn = getattr(agent, "_drain_pending_steer", None)
            max_wait = _STEER_POLL_WAIT if callable(drain_fn) else _MAX_QUEUE_WAIT
            wait = min(remaining, max_wait)
            try:
                event = turn_queue.get(timeout=wait)
            except queue.Empty:
                if idle_deadline - time.monotonic() <= 0:
                    _expired()
                continue
            kind = event[0] if event else ""
            if kind in {"permission", "update", "steer", "steer_boundary"}:
                idle_deadline = min(time.monotonic() + idle, hard_deadline)
            if kind == "steer_boundary":
                boundary_id = event[1] if len(event) > 1 else None
                _handle_steer_boundary(boundary_id)
                continue
            if kind == "steer_aborted":
                aborted_id = event[1] if len(event) > 1 else None
                if aborted_id is not None:
                    projector.retract_user_steer(aborted_id)
                aborted_terminal: dict[str, Any] | None = None
                aborted_needs_settle = False
                if state is not None:
                    with state.lock:
                        newest_live_idx = max(
                            (state.prompt_submit_index.get(pid, -1) for pid in state.prompt_order),
                            default=-1,
                        )
                        newest_done = (
                            max(state.completed_results, key=lambda item: item[0])
                            if state.completed_results
                            else None
                        )
                        if newest_done is not None and newest_done[0] > newest_live_idx:
                            aborted_terminal = newest_done[2]
                            aborted_needs_settle = bool(state.in_flight_ids)
                            state.active_prompt_id = None
                            state.closing = True
                        elif state.prompt_order:
                            state.active_prompt_id = state.prompt_order[-1]
                        elif newest_done is not None:
                            aborted_terminal = newest_done[2]
                            state.active_prompt_id = None
                            state.closing = True
                if aborted_terminal is not None:
                    _flush_pending_steer_projections()
                    _raise_if_uncertain()
                    settle_deadline = _compute_settle_deadline(idle_deadline)
                    if aborted_needs_settle:
                        _settle_predecessors(settle_deadline)
                        _raise_if_uncertain()
                    _await_active_writers(settle_deadline)
                    return _finish_turn(aborted_terminal)
                continue
            if kind == "cancel_undelivered":
                _raise_if_uncertain()
                proc.stale = True
                if state is not None:
                    with state.lock:
                        state.closing = True
                _await_active_writers(_compute_settle_deadline(idle_deadline))
                return _finish_turn({"stopReason": "cancelled"})
            if kind == "steer":
                _flush_pending_steer_projections()
                steer_id = event[1] if len(event) > 1 else None
                steer_text = event[2] if len(event) > 2 else ""
                if isinstance(steer_text, str) and steer_text:
                    projector.on_user_steer(steer_text, steer_id=steer_id)
                continue
            if kind == "permission":
                if state is not None:
                    with state.lock:
                        state.activity_epoch += 1
                _req_id, params = event[1], event[2]
                projector.on_permission_request(params)
                worker = propagate_context_to_thread(_handle_permission)
                threading.Thread(
                    target=worker,
                    args=(client, _req_id, params),
                    kwargs={
                        "agent": agent,
                        "cancel_event": state.cancel_event if state is not None else None,
                    },
                    name="agy-acp-permission",
                    daemon=True,
                ).start()
                continue
            if kind == "update":
                if state is not None:
                    with state.lock:
                        state.activity_epoch += 1
                params = event[1] if len(event) > 1 else {}
                _note_update(proc, params)
                projector.on_update(params)
                continue
            if kind == "done":
                result = event[1] if len(event) > 1 and isinstance(event[1], dict) else {}
                msg_id = event[2] if len(event) > 2 else None
                superseded = False
                stale_response = False
                remaining_predecessors = False
                done_submit_idx: int | None = None
                if state is not None:
                    with state.lock:
                        if msg_id is not None and msg_id not in state.in_flight_ids:
                            stale_response = True
                        else:
                            if msg_id is not None:
                                done_submit_idx = state.prompt_submit_index.get(
                                    msg_id, len(state.completed_results)
                                )
                                state.in_flight_ids.discard(msg_id)
                                if msg_id in state.prompt_order:
                                    state.prompt_order.remove(msg_id)
                                state.steer_records.pop(msg_id, None)
                                state.completed_results.append(
                                    (done_submit_idx, msg_id, result)
                                )
                            if (
                                msg_id is not None
                                and state.active_prompt_id is not None
                                and msg_id != state.active_prompt_id
                            ):
                                superseded = True
                            else:
                                state.closing = True
                                remaining_predecessors = bool(state.in_flight_ids)
                if stale_response:
                    logger.debug("ignoring stale session/prompt done id=%s", msg_id)
                    continue
                if superseded:
                    _flush_pending_steer_projections(up_to_submit_index=done_submit_idx)
                    usage_acc.add(result.get("usage"))
                    idle_deadline = min(time.monotonic() + idle, hard_deadline)
                    continue
                _flush_pending_steer_projections()
                usage_acc.add(result.get("usage"))
                _raise_if_uncertain()
                settle_deadline = _compute_settle_deadline(idle_deadline)
                if remaining_predecessors:
                    _settle_predecessors(settle_deadline)
                    _raise_if_uncertain()
                _await_active_writers(settle_deadline)
                return _finish_turn(result)
            if kind == "error":
                exc = event[1] if len(event) > 1 else RuntimeError("ACP prompt failed")
                msg_id = event[2] if len(event) > 2 else None
                disp = _classify_and_record_steer_error(exc, msg_id, settling=False)
                if disp.stale:
                    logger.debug("ignoring stale session/prompt error id=%s", msg_id)
                    continue
                if disp.definitive_steer_rejection:
                    if disp.terminal_result is not None:
                        logger.debug(
                            "steer session/prompt id=%s was rejected after predecessor completed: %s",
                            msg_id,
                            _scrub_log_text(str(exc), extra_secrets),
                        )
                        _flush_pending_steer_projections()
                        _raise_if_uncertain()
                        settle_deadline = _compute_settle_deadline(idle_deadline)
                        if disp.needs_settle:
                            _settle_predecessors(settle_deadline)
                            _raise_if_uncertain()
                        _await_active_writers(settle_deadline)
                        return _finish_turn(disp.terminal_result)
                    if disp.keep_draining:
                        logger.debug(
                            "steer session/prompt id=%s was rejected; continuing prompt id=%s: %s",
                            msg_id,
                            disp.resumed_id,
                            _scrub_log_text(str(exc), extra_secrets),
                        )
                        idle_deadline = min(time.monotonic() + idle, hard_deadline)
                        continue
                    _flush_pending_steer_projections()
                    if isinstance(exc, AcpRpcError):
                        _raise_rpc(proc, exc.method or "session/prompt", exc)
                    raise exc
                if disp.superseded:
                    _flush_pending_steer_projections(up_to_submit_index=disp.submit_idx)
                    logger.debug(
                        "ignoring error from superseded session/prompt id=%s: %s",
                        msg_id,
                        _scrub_log_text(str(exc), extra_secrets),
                    )
                    idle_deadline = min(time.monotonic() + idle, hard_deadline)
                    continue
                _flush_pending_steer_projections()
                if isinstance(exc, AcpRpcError):
                    _raise_rpc(proc, exc.method or "session/prompt", exc)
                raise exc
            if kind == "eof":
                eof_exc = event[1] if len(event) > 1 else None
                _flush_pending_steer_projections()
                if client is not None:
                    try:
                        _fail_unclaimed_with_timeout(
                            client, "cancelled", write_timeout=_CANCEL_WRITE_TIMEOUT
                        )
                    except Exception:
                        logger.debug("fail_unclaimed after stdout EOF failed", exc_info=True)
                if isinstance(eof_exc, AcpWriteUncertainError):
                    if state is not None:
                        with state.lock:
                            if state.uncertain_error is None:
                                state.uncertain_error = eof_exc
                    proc.stale = True
                    try:
                        _reap_if_same(agent, proc)
                    except Exception:
                        logger.debug("reap after uncertain write failed", exc_info=True)
                    raise eof_exc
                _raise_if_uncertain()
                _raise_dead(proc)
    except Exception as exc:
        _flush_pending_steer_projections()
        still_undelivered = _requeue_undelivered_steers(agent, _ordered_undelivered_texts())
        if still_undelivered:
            try:
                setattr(exc, "pending_steer", "\n\n".join(still_undelivered))
            except Exception:
                logger.debug("attaching pending_steer to failure failed", exc_info=True)
        _attach_partial_messages(exc, projector, extra_secrets)
        raise


def _abandon_live_prompt(proc: Proc) -> None:
    """Cancel a prompt that outlived its wait and keep the child from being reused."""
    proc.stale = True
    active = proc.active_prompt
    client = proc.client
    if active is not None:
        active.cancel_event.set()
    if client is not None:
        wake = getattr(client, "wake_writer", None)
        if callable(wake):
            try:
                wake()
            except Exception:
                logger.debug("wake_writer after prompt timeout failed", exc_info=True)
    if active is not None:
        with active.lock:
            active.closing = True
    if client is None:
        return
    if proc.acp_session_id:
        try:
            _notify_with_timeout(
                client,
                "session/cancel",
                {"sessionId": proc.acp_session_id},
                write_timeout=_CANCEL_WRITE_TIMEOUT,
            )
        except Exception:
            logger.debug("session cancel after prompt timeout failed", exc_info=True)
    try:
        _fail_unclaimed_with_timeout(
            client, "cancelled", write_timeout=_CANCEL_WRITE_TIMEOUT
        )
    except Exception:
        logger.debug("fail_unclaimed after prompt timeout failed", exc_info=True)


def _handle_permission(
    client: AcpClient,
    req_id: Any,
    params: Any,
    *,
    agent: Any = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Decide one permission on its own worker thread and answer exactly once."""
    decision = {"outcome": {"outcome": "cancelled"}}
    try:
        tool = params.get("toolCall") if isinstance(params, dict) else None
        if not isinstance(tool, dict):
            tool = {}
        options = params.get("options") if isinstance(params, dict) else None
        name = tool.get("name") if isinstance(tool.get("name"), str) else ""
        callback = resolve_agent_approval_callback(agent) if agent is not None else None
        extra = {} if callback is None else {"approval_callback": callback}
        decision = decide(
            name,
            "",
            options,
            kind=tool.get("kind") if isinstance(tool.get("kind"), str) else None,
            raw_input=tool.get("rawInput"),
            args=tool.get("args"),
            **extra,
        )
    except Exception:
        logger.debug("permission decision failed", exc_info=True)
        decision = {"outcome": {"outcome": "cancelled"}}
    try:
        _send_permission_result_bounded(
            client,
            req_id,
            decision,
            write_timeout=5.0,
            cancel_event=cancel_event,
        )
    except Exception:
        logger.debug("permission result was not written", exc_info=True)


def _spawn(agy_bin: str | None, add_dirs_argv: list) -> subprocess.Popen:
    if agy_bin:
        agy = agy_bin
    else:
        found = shutil.which("agy")
        if not found:
            raise AgyNotFoundError()
        agy = found
    argv = [agy, "acp", *[str(part) for part in add_dirs_argv]]
    try:
        return subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env(),
            start_new_session=True,
            bufsize=0,
        )
    except FileNotFoundError as exc:
        raise AgyNotFoundError() from exc


def _start_stderr(proc: Proc) -> None:
    stream = getattr(proc.popen, "stderr", None)
    if stream is None:
        proc.stderr_done.set()
        return

    def _drain() -> None:
        try:
            while True:
                try:
                    chunk = stream.read(4096)
                except Exception:
                    return
                if not chunk:
                    return
                if isinstance(chunk, bytes):
                    text = chunk.decode("utf-8", "replace")
                else:
                    text = str(chunk)
                proc.stderr_parts.append(text)
                if sum(len(part) for part in proc.stderr_parts) > 8192:
                    proc.stderr_parts[:] = proc.stderr_parts[-4:]
                _note_cold(proc, text)
        finally:
            proc.stderr_done.set()

    threading.Thread(target=_drain, name="agy-acp-stderr", daemon=True).start()


def _note_update(proc: Proc, params: Any) -> None:
    try:
        text = json.dumps(params, default=str)
    except (TypeError, ValueError):
        text = str(params)
    _note_cold(proc, text)


def _note_cold(proc: Proc, text: str) -> None:
    if not is_cold_mcp_preload_warning(text):
        return
    with proc.warn_lock:
        if proc.cold_warned:
            return
        proc.cold_warned = True
        logger.warning("agy cold MCP preload exceeded its deadline; the session continues")


def _pull_warnings(proc: Proc, warn_queue: queue.Queue | None) -> None:
    if warn_queue is None:
        return
    while True:
        try:
            event = warn_queue.get_nowait()
        except queue.Empty:
            return
        if event and event[0] == "update":
            _note_update(proc, event[1] if len(event) > 1 else {})


def _session_id_of(result: dict, fallback: str) -> str:
    session_id = result.get("sessionId")
    if isinstance(session_id, str) and session_id:
        return session_id
    return fallback


def _matching_session_id(
    binding: dict | None,
    cwd: str,
    dirs_fp: str,
    prompt_fp: str,
    mcp_fp: str,
) -> str | None:
    """The stored ACP session id, but only when all four identity keys match.

    A v0.1.2 binding has no fingerprints; those read as ``""`` so an unchanged
    prompt and an unchanged MCP inventory still resume.
    """
    if not isinstance(binding, dict):
        return None
    session_id = binding.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    stored_prompt = str(binding.get("prompt_fingerprint") or "")
    stored_mcp = str(binding.get("mcp_fingerprint") or "")
    if binding.get("cwd") != cwd or binding.get("dirs_fingerprint") != dirs_fp:
        return None
    if stored_prompt != prompt_fp or stored_mcp != mcp_fp:
        return None
    return session_id


def _binding_skipped(agent: Any) -> bool:
    """Blank session ids and forks must not read or overwrite another binding."""
    if not _hermes_session_id(agent):
        return True
    return bool(getattr(agent, "_persist_disabled", False))


def persist_binding(agent: Any, proc: Proc) -> bool:
    """Store the session binding for a committed turn; ``True`` when it landed.

    Called by the runtime only after the transcript is persisted, so a turn that
    fails to commit never leaves a binding that would resume it.
    """
    if proc is None or _binding_skipped(agent):
        return False
    session_id = str(getattr(proc, "acp_session_id", "") or "")
    if not session_id:
        return False
    binding = {
        "session_id": session_id,
        "cwd": str(getattr(proc, "cwd", "") or ""),
        "dirs_fingerprint": str(getattr(proc, "dirs_fingerprint", "") or ""),
        "prompt_fingerprint": str(getattr(proc, "prompt_fingerprint", "") or ""),
        "mcp_fingerprint": str(getattr(proc, "mcp_fingerprint", "") or ""),
        "agy_version": str(getattr(proc, "agy_version", "") or ""),
    }
    return _write_binding_value(agent, binding)


def clear_binding(agent: Any) -> bool:
    """Drop the stored binding; ``True`` when at least one store accepted it."""
    if _binding_skipped(agent):
        return False
    return _write_binding_value(agent, None)


def _write_binding_value(agent: Any, value: dict | None) -> bool:
    """Patch every writable store, verifying the value it reads back."""
    if _binding_skipped(agent):
        return False
    session_id = _hermes_session_id(agent)
    patch = {_BINDING_KEY: value}
    for store in _iter_stores(agent, for_write=True):
        for method in ("patch_model_config", "patch_session_model_config"):
            writer = _store_method(store, method)
            if writer is None:
                continue
            try:
                _call_patch(writer, session_id, patch)
            except Exception:
                logger.debug("binding patch was not accepted", exc_info=True)
                continue
            # GatewaySessionStore's patch is a no-op that does not raise.
            if _binding_landed(store, session_id, value):
                return True
    logger.debug("hermes-agy binding was not persisted")
    return False


def _read_binding(agent: Any) -> dict | None:
    if _binding_skipped(agent):
        return None
    session_id = _hermes_session_id(agent)
    for store in _iter_stores(agent, for_write=False):
        parsed = _stored_binding(store, session_id)
        if parsed is not None:
            return parsed
    return None


def _binding_landed(store: Any, session_id: str, binding: dict | None) -> bool:
    stored = _stored_binding(store, session_id)
    if binding is None:
        return stored is None
    if stored is None:
        return False
    return all(stored.get(key) == binding.get(key) for key in _BINDING_IDENTITY_KEYS)


def _stored_binding(store: Any, session_id: str) -> dict | None:
    for method in ("get_model_config_value", "get_session_model_config_value"):
        reader = _store_method(store, method)
        if reader is None:
            continue
        try:
            value = _call_get(reader, session_id, _BINDING_KEY)
        except Exception:
            logger.debug("binding read was not accepted", exc_info=True)
            continue
        parsed = _as_binding(value)
        if parsed is not None:
            return parsed
    return None


def _as_binding(value: Any) -> dict | None:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
    return None


def _iter_stores(agent: Any, *, for_write: bool):
    """Writable persistence sessions, then public client stores.

    A read-only ``agent.persistence.sessions`` is last, and only for reads.
    ``_session_db`` is the real client store; it is loaded with ``getattr``
    so the access stays a data lookup.
    """
    seen: set[int] = set()
    ordered: list[Any] = []

    def push(obj: Any) -> None:
        if obj is None or callable(obj):
            return
        ident = id(obj)
        if ident in seen:
            return
        seen.add(ident)
        ordered.append(obj)

    persistence = getattr(agent, "persistence", None)
    readonly = persistence is not None and bool(getattr(persistence, "read_only", False))
    sessions = getattr(persistence, "sessions", None) if persistence is not None else None
    if persistence is not None and not readonly:
        push(sessions)
    for name in ("session_db", "_session_db", "db", "sessions"):
        obj = getattr(agent, name, None)
        push(obj)
        nested = None
        if obj is not None and not callable(obj):
            try:
                nested = getattr(obj, "sessions", None)
            except Exception:
                nested = None
        push(nested)
    if not for_write and readonly:
        push(sessions)
    yield from ordered


def _store_method(store: Any, name: str) -> Any:
    try:
        fn = getattr(store, name, None)
    except Exception:
        return None
    if not callable(fn):
        return None
    return fn


def _call_get(fn: Any, session_id: str, key: str) -> Any:
    try:
        return fn(session_id, key)
    except TypeError:
        return fn(key)


def _call_patch(fn: Any, session_id: str, patch: dict) -> None:
    try:
        fn(session_id, patch)
    except TypeError:
        fn(patch)


def _close_acp_session(proc: Proc, client: AcpClient) -> None:
    """Best-effort ``session/close`` before the pipe closes; never blocks reaping.

    Skipped for a child that is starting, already stale, or already gone, so a
    wedged or half-initialized ``agy`` cannot hold teardown for the full timeout.
    """
    if not proc.acp_session_id or proc.stale or proc.starting or not _alive(proc):
        return
    try:
        client.request(
            "session/close", {"sessionId": proc.acp_session_id}, SESSION_CLOSE_TIMEOUT
        )
    except Exception:
        logger.debug("session/close was not accepted", exc_info=True)


def _reap_proc(agent: Any, proc: Proc, *, claimed: bool = False) -> None:
    if not claimed:
        with _GUARD:
            if proc.reaped:
                return
            proc.reaped = True
            _DETACHED_PROCS.add(proc)
    try:
        target = proc.agent_ref if proc.agent_ref is not None else agent
        proc.agent_ref = None
        client = proc.client
        if client is not None:
            _close_acp_session(proc, client)
            try:
                _fail_unclaimed_with_timeout(
                    client, "cancelled", write_timeout=_CANCEL_WRITE_TIMEOUT
                )
            except Exception:
                logger.debug("fail_unclaimed during reap failed", exc_info=True)
            try:
                client.close()
            except Exception:
                logger.debug("closing the ACP client failed", exc_info=True)
            proc.client = None
        _terminate_group(proc.popen)
        att = proc.attachment
        if isinstance(att, dict):
            try:
                release_acquired(att)
            except Exception:
                logger.debug("releasing the MCP listener failed", exc_info=True)
            proc.listener_acquired = False
        if proc.child_registered:
            proc.child_registered = False
            try:
                release_child_registration(target, unregister_fn=unregister_child)
            except Exception:
                logger.debug("unregister_child failed", exc_info=True)
    finally:
        with _GUARD:
            _DETACHED_PROCS.discard(proc)
            _discard_proc_from_all_detached_keys_locked(proc)
        proc.reap_done.set()


def _release_attach(agent: Any, att: dict) -> None:
    registered = bool(att.get("listener_acquired"))
    try:
        release_acquired(att)
    except Exception:
        logger.debug("releasing the MCP listener failed", exc_info=True)
    if registered:
        try:
            release_child_registration(agent, unregister_fn=unregister_child)
        except Exception:
            logger.debug("unregister_child failed", exc_info=True)


def _terminate_group(proc: Any) -> None:
    """Stop the child process group: SIGTERM, wait, then SIGKILL.

    Adapted from DirectSDK process-group reaping. ``start_new_session`` makes
    the child a group leader so the whole tree is signalled together.
    """
    if proc is None:
        return
    poll = getattr(proc, "poll", None)
    if not callable(poll):
        return
    try:
        if poll() is not None:
            return
    except Exception:
        return
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        terminate = getattr(proc, "terminate", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                logger.debug("process terminate failed", exc_info=True)
        return
    try:
        pgid = os.getpgid(pid)
    except (OSError, ProcessLookupError):
        pgid = pid
    _signal_group(proc, pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=REAP_WAIT_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        logger.debug("waiting for process exit failed", exc_info=True)
    _signal_group(proc, pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=2)
    except Exception:
        logger.debug("waiting after SIGKILL failed", exc_info=True)


def _signal_group(proc: Any, pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
        return
    except (OSError, ProcessLookupError):
        logger.debug("killpg failed", exc_info=True)
    fallback = proc.terminate if sig == signal.SIGTERM else proc.kill
    try:
        fallback()
    except Exception:
        logger.debug("process signal fallback failed", exc_info=True)


def _reap_if_same(agent: Any, proc: Proc) -> None:
    """Reap ``proc`` once after exit, popping ``_PROCS[key]`` only on identity match."""
    key = _map_key(agent)
    claimed_here = False
    with _GUARD:
        if _PROCS.get(key) is proc:
            _PROCS.pop(key, None)
        _discard_detached_by_key_locked(key, proc)
        if not proc.reaped:
            proc.reaped = True
            _DETACHED_PROCS.add(proc)
            claimed_here = True
        if _is_ephemeral_key(key) and key not in _PROCS and _LOCK_REFS.get(key, 0) == 0:
            _LOCKS.pop(key, None)
    if claimed_here:
        _reap_proc(agent, proc, claimed=True)


def _pop_for_reap(key: tuple[str, str]) -> Proc | None:
    with _GUARD:
        proc = _PROCS.pop(key, None)
        if proc is None or proc.reaped:
            return None
        _discard_detached_by_key_locked(key, proc)
        _DETACHED_PROCS.add(proc)
        proc.reaped = True
        return proc


class _AgentKey:
    """Session id carrier for ``close_all`` when the original agent is gone."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id


def _alive(proc: Proc) -> bool:
    poll = getattr(proc.popen, "poll", None)
    if not callable(poll):
        return False
    try:
        return poll() is None
    except Exception:
        return False


def _exit_code(proc: Proc) -> int:
    popen = proc.popen
    if popen is None:
        return -1
    status = None
    poll = getattr(popen, "poll", None)
    if callable(poll):
        try:
            status = poll()
        except Exception:
            status = None
    if status is None:
        wait = getattr(popen, "wait", None)
        if callable(wait):
            try:
                status = wait(timeout=1)
            except Exception:
                status = getattr(popen, "returncode", None)
    if isinstance(status, int):
        return status
    returncode = getattr(popen, "returncode", None)
    if isinstance(returncode, int):
        return returncode
    return -1


def _stderr_text(proc: Proc) -> str:
    return "".join(proc.stderr_parts)[-8192:]


def _session_cwd(agent: Any = None) -> str:
    """``agent.session_cwd`` when it names an existing directory, else the cwd rule.

    A caller-supplied cwd is only honoured if it exists, so a stale or relative
    value cannot point ``agy`` at a directory that was removed.
    """
    if agent is not None:
        raw = getattr(agent, "session_cwd", None)
        if isinstance(raw, str) and raw.strip() and os.path.isdir(raw.strip()):
            return os.path.realpath(raw.strip())
    resolved = resolve_agent_cwd()
    return os.path.realpath(os.fspath(resolved))


def _map_key(agent: Any) -> tuple[str, str]:
    home = os.path.realpath(str(get_hermes_home()))
    session_id = _hermes_session_id(agent)
    if not session_id:
        return home, f"ephemeral:{id(agent)}"
    return home, session_id


def _hermes_session_id(agent: Any) -> str:
    value = getattr(agent, "session_id", None)
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return str(value)


def _key_lock(key: tuple[str, str]) -> threading.RLock:
    with _GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def _is_ephemeral_key(key: tuple[str, str]) -> bool:
    return str(key[1]).startswith("ephemeral:")


@contextmanager
def _hold_key(key: tuple[str, str]):
    """Hold ``key``'s lock and drop an idle ephemeral entry when the last holder leaves."""
    with _GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        _LOCK_REFS[key] = _LOCK_REFS.get(key, 0) + 1
    try:
        with lock:
            yield
    finally:
        _release_key_ref(key)


def _release_key_ref(key: tuple[str, str]) -> None:
    with _GUARD:
        refs = _LOCK_REFS.get(key, 0) - 1
        if refs > 0:
            _LOCK_REFS[key] = refs
            return
        _LOCK_REFS.pop(key, None)
        if _is_ephemeral_key(key) and key not in _PROCS:
            _LOCKS.pop(key, None)


def _lookup(agent: Any) -> Proc | None:
    return _procs_get(_map_key(agent))


def _procs_get(key: tuple[str, str]) -> Proc | None:
    with _GUARD:
        return _PROCS.get(key)


def _procs_pop(key: tuple[str, str]) -> Proc | None:
    with _GUARD:
        return _PROCS.pop(key, None)


def _procs_put(key: tuple[str, str], proc: Proc, *, start_epoch: int | None = None) -> None:
    with _GUARD:
        _PROCS[key] = proc
        if start_epoch is not None and _UNLOAD_EPOCH != start_epoch:
            proc.retire_on_idle = True


def _procs_discard(key: tuple[str, str], proc: Proc) -> None:
    with _GUARD:
        if _PROCS.get(key) is proc:
            _PROCS.pop(key, None)


def _procs_keys() -> list[tuple[str, str]]:
    with _GUARD:
        return list(_PROCS)


atexit.register(close_all)
