"""Own one ``agy acp`` process per Hermes session and the profile binding.

Copyright (c) 2026 soyelmismo
Copyright (c) 2026 Alex Derzhi
Derived from antigravity-subscription-directsdk (MIT)

The process map is keyed by the real Hermes home plus the Hermes session id.
A blank session id uses ``ephemeral:<agent id>`` so concurrent oneshots do not
share one map entry. A blank session id or ``_persist_disabled`` never writes
the ``state.db`` binding. A detached ``_persist_disabled`` fork never writes or
resumes a parent session and never uses the parent's native thread: parent
identity comes from a trusted host ``_inherited_model_config`` snapshot when
supplied (no shared-store read; an explicit empty legacy snapshot retains only
in-process live identity/history protections), otherwise from a read-only,
identity-only lookup of the same logical/physical parent binding in the shared
profile store (both cold and live-parent paths); an unreadable or corrupt
parent record refuses instead of opening a default login. The ACP session id is a bearer handle: it is stored in the profile
binding and is not written to info logs. Process-group reaping sends
``SIGTERM``, waits, then ``SIGKILL``.
"""

from __future__ import annotations

import atexit
import copy
import inspect
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable, Sequence

from agent.runtime_cwd import resolve_agent_cwd
from agent.redact import redact_sensitive_text
from agent.transports.delegated_mcp_uds import unregister_child
from hermes_constants import get_hermes_home
from tools.thread_context import propagate_context_to_thread

try:
    from .acp_client import (
        AcpClient,
        AcpRpcError,
        AcpUpdateSeqChangedError,
        AcpWriteUncertainError,
        _acquire_lock_bounded,
    )
except ImportError:
    from acp_client import (
        AcpClient,
        AcpRpcError,
        AcpUpdateSeqChangedError,
        AcpWriteUncertainError,
        _acquire_lock_bounded,
    )

try:
    from .approval_policy import (
        decide,
        delegated_review_tools,
        is_background_review_attempt,
        resolve_agent_approval_callback,
    )
except ImportError:
    from approval_policy import (
        decide,
        delegated_review_tools,
        is_background_review_attempt,
        resolve_agent_approval_callback,
    )

try:
    from .errors import (
        AcpRejectedError,
        AgyAcpError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        CallerKindRefusedError,
        LoginBoundaryPersistenceError,
        classify_error_text,
        classify_native_failure_text,
        is_auth_failure_text,
        is_cold_mcp_preload_warning,
        native_warning_reset_seconds,
    )
except ImportError:
    from errors import (
        AcpRejectedError,
        AgyAcpError,
        AgyExitedError,
        AgyNotFoundError,
        AgyPromptTimeoutError,
        AuthRequiredError,
        CallerKindRefusedError,
        LoginBoundaryPersistenceError,
        classify_error_text,
        classify_native_failure_text,
        is_auth_failure_text,
        is_cold_mcp_preload_warning,
        native_warning_reset_seconds,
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
    from .model_catalog import base_model_id, child_env, supported_reasoning_efforts
except ImportError:
    from model_catalog import base_model_id, child_env, supported_reasoning_efforts

try:
    from .login_accounts import (
        DEFAULT_LOGIN as _DEFAULT_LOGIN,
        LoginUnavailable,
        accounts_configured as _accounts_configured,
        configured_logins as _configured_logins,
        decide_turn_login as _decide_turn_login,
        select_login as _select_login,
    )
except ImportError:
    from login_accounts import (
        DEFAULT_LOGIN as _DEFAULT_LOGIN,
        LoginUnavailable,
        accounts_configured as _accounts_configured,
        configured_logins as _configured_logins,
        decide_turn_login as _decide_turn_login,
        select_login as _select_login,
    )

try:
    from . import reservation_store as _reservation_store
except ImportError:
    try:
        import reservation_store as _reservation_store
    except ImportError:  # pragma: no cover - reserve support absent
        _reservation_store = None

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
    from .scope_isolation import (
        invalidate_probe_if_bus_lost,
        stop_scope_unit,
        sweep_dead_agy_scopes_once,
        systemd_user_bus_env,
        wrap_spawn_if_enabled,
    )
except ImportError:
    from scope_isolation import (
        invalidate_probe_if_bus_lost,
        stop_scope_unit,
        sweep_dead_agy_scopes_once,
        systemd_user_bus_env,
        wrap_spawn_if_enabled,
    )

try:
    from .session_config import (
        ACP_MODES,
        ACP_THOUGHT_LEVELS,
        ForwardedMcpConfig,
        compose_system_prompt,
        default_thought_level,
        load_forwarded_mcp_servers,
        parse_session_config,
        prompt_fingerprint,
        resolve_acp_mode,
        resolve_child_memory_max_mb,
        resolve_cli_spawn_options,
        resolve_idle_reap_seconds,
        resolve_prompt_max_timeout,
        resolve_prompt_timeout,
        resolve_scope_isolation,
        resolve_thought_level,
        should_forward_mcp_servers,
        should_include_project_dirs,
        split_model_effort,
    )
except ImportError:
    from session_config import (
        ACP_MODES,
        ACP_THOUGHT_LEVELS,
        ForwardedMcpConfig,
        compose_system_prompt,
        default_thought_level,
        load_forwarded_mcp_servers,
        parse_session_config,
        prompt_fingerprint,
        resolve_acp_mode,
        resolve_child_memory_max_mb,
        resolve_cli_spawn_options,
        resolve_idle_reap_seconds,
        resolve_prompt_max_timeout,
        resolve_prompt_timeout,
        resolve_scope_isolation,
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
    "fork_session",
    "get_session_tier",
    "has_live",
    "list_commands",
    "mark_login_history_crossed",
    "persist_binding",
    "prompt",
    "reap_idle_procs",
    "route_assignment",
    "set_verified_host_identity_resolver",
    "steer",
    "validate_turn_identity_response",
    "make_host_turn_identity_resolver",
]

logger = logging.getLogger(__name__)

_BINDING_KEY = "hermes_agy_acp"
_BINDING_IDENTITY_KEYS = ("session_id", "cwd", "dirs_fingerprint", "prompt_fingerprint", "mcp_fingerprint")
_LOGIN_KEYS = ("login_id", "login_root_id", "login_model")
_HISTORY_CROSSED_KEY = "login_history_crossed"
_OVERRIDE_KEY = "login_override"
_OVERRIDE_SOURCES = frozenset({"grant", "fallback"})
_NATIVE_BINDING_KEYS = (
    "session_id",
    "acp_session_id",
    "cwd",
    "dirs_fingerprint",
    "prompt_fingerprint",
    "mcp_fingerprint",
    "agy_version",
    "cli_fingerprint",
)
_LOGIN_DEFAULT_ID = "default"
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
# 0.0 = no hard ceiling, matching Hermes core's `agent.stream_max_lifetime`
# default. The idle timeout still ends an inactive turn; a positive
# `prompt_max_timeout` opts back in to a hard cap.
PROMPT_MAX_TIMEOUT = 0.0
_DEFAULT_PROMPT_TIMEOUT = PROMPT_TIMEOUT
_DEFAULT_PROMPT_MAX_TIMEOUT = PROMPT_MAX_TIMEOUT
_MAX_QUEUE_WAIT = 60.0
_STEER_POLL_WAIT = 0.25
_STEER_WRITE_TIMEOUT = 10.0
_INITIAL_PROMPT_WRITE_TIMEOUT = 30.0
_CANCEL_WRITE_TIMEOUT = 0.25
REAP_WAIT_SECONDS = 3.0
SESSION_CLOSE_TIMEOUT = 3.0
IDLE_REAP_SECONDS = 900.0
_DEFAULT_IDLE_REAP_SECONDS = IDLE_REAP_SECONDS
_IDLE_REAPER_MAX_POLL_SECONDS = 30.0
_CLIENT_VERSION = "0.2.20"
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
# Open viewer prompts (approval, clarify, secret, vault) keyed by Hermes session
# id. ``_GUARD`` is a leaf lock: these helpers never take ``state.lock`` or do I/O.
# Tracked ids are capped per session; further ids stay open via an overflow count
# so settling a tracked id cannot pretend an unanswered prompt settled. Session
# entries are capped too, but an open prompt, an in-flight ``_drain_turn``, or a
# live ``_PROCS`` child is never evicted and may exceed the cap. Only settled
# inactive epochs are evicted down to the cap. ``_VIEWER_PROMPT_EPOCH`` increments
# when that accounting changes, so a prompt that opens and settles between polls
# still refreshes idle. Dropping the last live child evicts those epochs too.
_MAX_VIEWER_PROMPTS = 32
_MAX_VIEWER_SESSIONS = 128
_VIEWER_PROMPTS: dict[str, dict[str, str | None]] = {}
_VIEWER_PROMPT_OVERFLOW: dict[str, int] = {}
_VIEWER_PROMPT_EPOCH: dict[str, int] = {}
_ACTIVE_DRAIN_SESSIONS: dict[str, int] = {}
_ACTIVE_DRAIN_GEN: int = 0
_PROCS: dict[tuple[str, str], "Proc"] = {}
_DETACHED_PROCS: set["Proc"] = set()
_DETACHED_BY_KEY: dict[tuple[str, str], set["Proc"]] = {}
_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_LOCK_REFS: dict[tuple[str, str], int] = {}
_ACTIVE_KEYS: dict[tuple[str, str], int] = {}
_UNLOAD_EPOCH: int = 0
_IDLE_REAPER_THREAD: threading.Thread | None = None
_IDLE_REAPER_STOP: threading.Event | None = None
_TURN_LOCAL = threading.local()


_SAFE_LOGIN_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")


def _safe_login_id(value: Any) -> str:
    """A configured login ID (or ``default``) only; never a path or free text."""
    if isinstance(value, str):
        text = value.strip()
        if text == "default" or _SAFE_LOGIN_ID_RE.match(text):
            return text
    return ""


def _native_signal_kind(text: str) -> tuple[str | None, float | None]:
    """Structured native failure kind + reset seconds from error text.

    Only these sanitized values leave the classifier; the text itself is never
    attached to the exception, its cause, logs, history or UI.
    """
    kind = classify_native_failure_text(text)
    if kind not in ("quota", "auth"):
        return None, None
    seconds = native_warning_reset_seconds(text) if kind == "quota" else None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        seconds = None
    elif not math.isfinite(float(seconds)) or float(seconds) <= 0.0:
        seconds = None
    return kind, (float(seconds) if seconds is not None else None)


class TransportSignal(Exception):
    """A classified transport or account reason the runtime maps onto ``error``."""

    def __init__(
        self,
        reason: str,
        *,
        native_kind: str | None = None,
        native_reset_seconds: float | None = None,
        login_id: str = "",
    ) -> None:
        self.reason = reason
        self.native_kind = native_kind if native_kind in ("quota", "auth") else None
        if isinstance(native_reset_seconds, bool) or not isinstance(
            native_reset_seconds, (int, float)
        ):
            native_reset_seconds = None
        elif not math.isfinite(float(native_reset_seconds)) or float(native_reset_seconds) <= 0.0:
            native_reset_seconds = None
        self.native_reset_seconds = (
            float(native_reset_seconds) if native_reset_seconds is not None else None
        )
        self.login_id = _safe_login_id(login_id)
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
    supports_fork: bool = False
    review_tools: frozenset[str] | None = None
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
    available_commands: list[dict[str, Any]] = field(default_factory=list)
    advertised_thought_levels: tuple[str, ...] | None = None
    advertised_thought_levels_by_family: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reported_model_id: str = ""
    reported_model_family: str = ""
    reported_thought_level: str | None = None
    reported_mode: str | None = None
    mode_unsafe_epoch: int = 0
    mode_safe_verified_epoch: int = 0
    mode_unsafe_seq: int = 0
    last_confirmed_mode_seq: int = 0
    mode_unseq_unsafe_epoch: int = 0
    mode_unseq_safe_epoch: int = 0
    mode_state_seq: int = 0
    model_state_seq: int = 0
    thought_state_seq: int = 0
    review_expected_model: tuple[str, str | None] | None = None
    plan_revision: int = 0
    tier: dict[str, str] | None = None
    tier_supported: bool = False
    cli_fingerprint: str = ""
    last_title: str = ""
    last_context_used: int | None = None
    last_context_window: int | None = None
    idle_delivery: Any = None
    scope_unit: str | None = None
    last_activity_monotonic: float = field(default_factory=time.monotonic)
    # Resolved Antigravity login identity for this child (selector ``Login``).
    login: Any = None
    login_id: str = _LOGIN_DEFAULT_ID
    login_root_id: str = _LOGIN_DEFAULT_ID
    login_label: str = _LOGIN_DEFAULT_ID
    login_model: str = ""
    # Additive binding keys written on persist; ``None`` keeps the legacy
    # single-account binding shape byte-identical.
    login_pin: dict[str, str] | None = None
    login_override: dict[str, str] | None = None
    login_source: str = "ordinary"
    history_restricted: bool = False


@dataclass
class _TurnFrame:
    """One thread-local ``active_turn`` activation and the exact procs it pinned."""

    key: tuple[str, str]
    enter_epoch: int
    pinned_procs: list[Proc] = field(default_factory=list)
    close_on_exit: bool = False


@dataclass
class EnsureResult:
    """The process ``ensure`` kept and the trusted login boundary for seeding."""

    proc: Proc
    is_new_session: bool
    prior_login_root_id: str = ""
    login_root_id: str = ""
    login_root_changed: bool = False
    history_seed_allowed: bool = True
    seed_blocked_reason: str = ""
    login_notice: str = ""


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
            p.last_activity_monotonic = time.monotonic()
            if frame.close_on_exit or frame.enter_epoch != _UNLOAD_EPOCH:
                p.retire_on_idle = True
            if (
                p.retire_on_idle
                and p.active_turns == 0
                and not p.starting
                and not p.reaped
            ):
                _pop_proc_locked(key, p)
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
                _pop_proc_locked(key)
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


def _live_compact_login_matches(proc: "Proc", login: _ResolvedLogin) -> bool:
    """Whether the cached live child's effective login is the currently authorized login."""
    proc_id = str(getattr(proc, "login_id", "") or "")
    proc_root = str(getattr(proc, "login_root_id", "") or "")
    resolved_id = str(getattr(login, "id", "") or "")
    resolved_root = str(getattr(login, "root_id", "") or "")
    if not proc_id or not proc_root or proc_id != resolved_id or proc_root != resolved_root:
        return False
    proc_override = getattr(proc, "login_override", None)
    proc_source = str(getattr(proc, "login_source", "") or "")
    temporary_proc = proc_override is not None or proc_source in ("grant", "fallback")
    resolved_source = str(getattr(login, "source", "") or "")
    resolved_override = getattr(login, "override", None)
    if temporary_proc:
        if not isinstance(proc_override, Mapping) or not isinstance(resolved_override, Mapping):
            return False
        if resolved_source not in ("grant", "fallback"):
            return False
        return (
            str(resolved_override.get("login_id", "")) == str(proc_override.get("login_id", ""))
            and str(resolved_override.get("login_root_id", ""))
            == str(proc_override.get("login_root_id", ""))
        )
    if resolved_source in ("grant", "fallback") or resolved_override is not None:
        return False
    return True


def _validate_live_compact_login(agent: Any, proc: "Proc") -> None:
    """Revalidate the actual cached child's effective root and fresh authority before compact."""
    configured = _login_accounts_configured()
    binding = _session_identity_binding(
        agent,
        review_attempt=False,
        review_parent_binding=None,
        cand=proc,
        configured=configured,
    )
    model_base = _login_base_model(
        getattr(agent, "model", None) or getattr(proc, "login_model", None)
    )
    proc_login_id = str(getattr(proc, "login_id", "") or "")
    try:
        resolved = _resolve_login_for_turn(
            model_base=model_base,
            identity_binding=binding,
            session_id=_hermes_session_id(agent),
            agent=agent,
            warm_login=proc_login_id,
        )
    except LoginUnavailable:
        raise
    except Exception as exc:
        raise LoginUnavailable("unknown", login_id=proc_login_id) from exc
    if not _live_compact_login_matches(proc, resolved):
        raise LoginUnavailable(
            "missing",
            login_id=proc_login_id,
            message=(
                "The active Antigravity login is no longer authorized for this session; "
                "refusing live compaction."
            ),
        )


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
            _validate_live_compact_login(agent, proc)
            yield proc
    finally:
        _exit_turn_frame(agent, frames, frame)


def ensure(
    agent: Any,
    *,
    agy_bin: str | None = None,
    model: str | None = None,
    history_present: bool = False,
) -> EnsureResult:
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

    A live child started by a different agent object (a rebuilt agent that
    resumes the same Hermes session) is never adopted, because ``agent_ref`` is
    also the UDS bridge registration identity: an idle one is reaped under its
    own owner and a mid-turn one is detached to retire on idle, while this
    agent starts a fresh child and resumes the persisted ACP thread.
    """
    review_attempt = is_background_review_attempt(agent)
    review_tools: frozenset[str] | None = None
    review_parent_binding: dict[str, Any] | None = None
    if review_attempt:
        review_tools = delegated_review_tools(agent)
        if review_tools is None:
            raise CallerKindRefusedError("background_review_invalid")
        if model is not None:
            raw_agent_model = getattr(agent, "model", None)
            agent_model = raw_agent_model.strip() if isinstance(raw_agent_model, str) else ""
            req_model = model.strip() if isinstance(model, str) else ""
            if not isinstance(model, str) or req_model != agent_model:
                raise CallerKindRefusedError("background_review_model_mismatch")
        parent = getattr(agent, "_delegated_review_parent", None)
        parent_sid = getattr(parent, "session_id", None) if parent is not None else None
        if not isinstance(parent_sid, str) or not parent_sid.strip():
            raise AgyAcpError("background review parent session binding is unavailable")
        home = os.path.realpath(str(get_hermes_home()))
        review_parent_binding = _live_binding_for_parent(parent_sid, parent=parent, home=home)
        if review_parent_binding is None:
            review_parent_binding = _read_named_binding(parent_sid, agent=parent)
        if not _binding_acp_id(review_parent_binding):
            raise AgyAcpError("background review parent ACP binding is unavailable")
        cwd = (
            _usable_cwd((review_parent_binding or {}).get("cwd"))
            or _usable_cwd(getattr(parent, "session_cwd", None))
            or _usable_cwd(getattr(agent, "session_cwd", None))
            or _session_cwd(parent)
        )
    else:
        cwd = _session_cwd(agent)
    extra_dirs = _merged_extra_dirs(cwd)
    dirs_fp = dirs_fingerprint(extra_dirs)
    forwarded = (
        ForwardedMcpConfig(entries=(), fingerprint="", secrets=())
        if review_attempt
        else _forwarded_mcp()
    )
    mcp_fp = forwarded.fingerprint
    cli_options = resolve_cli_spawn_options()
    cli_fp = cli_options.fingerprint()
    cli_argv = list(cli_options.argv())
    if review_attempt:
        cli_argv = [
            part
            for part in cli_argv
            if not part.startswith("--include-default-customizations")
        ]
        cli_argv.append("--include-default-customizations=false")
    if model is None:
        model = getattr(agent, "model", None)
    model_id = model.strip() if isinstance(model, str) and model.strip() else None
    model_base = _login_base_model(model_id)
    key = _map_key(agent)
    with _hold_key(key):
        current: Proc | None = None
        pinned_for_reuse = False
        pinned_frame: _TurnFrame | None = None
        with _GUARD:
            cand = _PROCS.get(key)
        configured_logins = _login_accounts_configured()
        identity_binding = _session_identity_binding(
            agent,
            review_attempt=review_attempt,
            review_parent_binding=review_parent_binding,
            cand=cand,
            configured=configured_logins,
        )
        login = _resolve_login_for_turn(
            model_base=model_base,
            identity_binding=identity_binding,
            session_id=_hermes_session_id(agent),
            locked_identity=review_attempt or _is_detached_fork(agent),
            agent=agent,
            warm_login=(cand.login_id if cand is not None else None),
        )
        if review_attempt:
            _require_review_parent_identity(review_parent_binding, login)
        boundary = _seed_boundary(
            identity_binding,
            login,
            configured=bool(configured_logins),
        )
        restrict_history = bool(
            _history_restricted(identity_binding)
            or boundary.seed_blocked_reason in ("login_root_changed", "history_crossed")
            or (
                boundary.seed_blocked_reason == "identity_unknown"
                and bool(history_present)
            )
        )
        with _GUARD:
            # ``agent_ref`` is also the UDS bridge registration identity, so a
            # child started by another agent object is never adopted: it is
            # retired below and this agent starts (and resumes) its own child.
            owner_rotate = cand is not None and not _proc_owned_by(cand, agent)
            if (
                cand is not None
                and not owner_rotate
                and not cand.stale
                and not cand.retire_on_idle
                and not cand.reaped
                and not cand.starting
                and cand.login_id == login.id
                and cand.login_root_id == login.root_id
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
        cli_rotate = False
        if current is not None:
            try:
                reuse_prompt_fp = _reuse_prompt_fingerprint(agent, current, forwarded)
                prompt_ok = _alive(current) and current.prompt_fingerprint == reuse_prompt_fp
                if prompt_ok and current.cli_fingerprint == cli_fp:
                    _select_model(agent, current, model_id)
                    _apply_session_mode(agent, current)
                    if login.pin is not None and current.login_model != login.pin.get(
                        "login_model", ""
                    ):
                        _note_login_model_change(agent, current, login)
                    _touch_activity(current)
                    if pinned_for_reuse:
                        with _GUARD:
                            current.active_turns = max(current.active_turns - 1, 0)
                            current.last_activity_monotonic = time.monotonic()
                            pinned_for_reuse = False
                    return EnsureResult(
                        current,
                        False,
                        prior_login_root_id=boundary.prior_login_root_id,
                        login_root_id=boundary.login_root_id,
                        login_root_changed=boundary.login_root_changed,
                        history_seed_allowed=boundary.history_seed_allowed,
                        seed_blocked_reason=boundary.seed_blocked_reason,
                        login_notice=login.notice,
                    )
                if prompt_ok:
                    cli_rotate = True
                else:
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
                            _pop_proc_locked(key, current)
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
            popped = _pop_proc_locked(key)
            if popped is not None:
                if popped.active_turns > 0 or popped.starting:
                    popped.retire_on_idle = True
                    _DETACHED_PROCS.add(popped)
                    _DETACHED_BY_KEY.setdefault(key, set()).add(popped)
                elif not popped.reaped:
                    popped.reaped = True
                    _DETACHED_PROCS.add(popped)
                    reap_popped = True
        should_clear_binding = False if cli_rotate else reuse_rejected
        if popped is not None and not should_clear_binding and not cli_rotate:
            # A healthy replaced child keeps the binding so the new owner can
            # resume the persisted ACP thread. A stale or dead one cannot be
            # resumed, so its binding is dropped even when the replacement is a
            # different agent object (``owner_rotate``).
            only_retiring = (
                (popped.retire_on_idle or owner_rotate)
                and not popped.stale
                and _alive(popped)
                and popped.login_id == login.id
                and popped.login_root_id == login.root_id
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
        result = _start(
            agent,
            key,
            cwd,
            extra_dirs,
            dirs_fp,
            forwarded,
            agy_bin,
            model_id,
            cli_fp=cli_fp,
            cli_argv=cli_argv,
            review_tools=review_tools,
            parent_binding=review_parent_binding,
            login=login,
            restrict_history=restrict_history,
        )
        result.prior_login_root_id = boundary.prior_login_root_id
        result.login_root_id = boundary.login_root_id
        result.login_root_changed = boundary.login_root_changed
        result.history_seed_allowed = boundary.history_seed_allowed
        result.seed_blocked_reason = boundary.seed_blocked_reason
        result.login_notice = login.notice
        return result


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
    """Resolve the prompt hard ceiling; ``0.0`` disables it.

    A monkeypatched ``PROMPT_MAX_TIMEOUT`` wins over plugin config. A boolean
    patch disables the ceiling (``False`` equals ``0.0``, so it must not fall
    through to plugin config), and a non-positive, boolean, or non-finite patch
    likewise disables the ceiling rather than producing an unusable deadline.
    """
    if (
        isinstance(PROMPT_MAX_TIMEOUT, bool)
        or PROMPT_MAX_TIMEOUT != _DEFAULT_PROMPT_MAX_TIMEOUT
    ):
        patched = _positive_ceiling(PROMPT_MAX_TIMEOUT, 0.0)
        return 0.0 if patched is None else patched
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
            raise _agy_exited(proc, where="prompt")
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
            proc.last_activity_monotonic = time.monotonic()
        try:
            if proc.warn_queue is not None:
                _pull_warnings(proc, proc.warn_queue)
            set_cancel = getattr(client, "set_turn_cancel_event", None)
            if callable(set_cancel):
                set_cancel(state.cancel_event)
            previous_queue = client.register_queue(turn_queue)
            # Idle updates selected before the swap are already in the FIFO.
            # Apply them before this turn's queue is drained.
            _drain_idle_delivery(proc)
            if previous_queue is not None:
                _pull_warnings(proc, previous_queue)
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
                        is_review_prompt = proc.review_tools is not None
                        while True:
                            with state.lock:
                                if state.cancelled or state.closing or state.cancel_event.is_set():
                                    state.closing = True
                                    cancelled_early = True
                            if cancelled_early:
                                break
                            require_update_seq: int | None = None
                            if is_review_prompt:
                                if not _has_atomic_review_handoff(client):
                                    raise AgyAcpError(
                                        "background review requires selectable non-blocking stdio pipes"
                                    )
                                raw_seq = getattr(client, "update_rx_seq", None)
                                if not isinstance(raw_seq, int) or isinstance(raw_seq, bool):
                                    raise AgyAcpError(
                                        "background review requires a valid client update sequence"
                                    )
                                require_update_seq = raw_seq
                                _drain_idle_delivery(proc)
                                _drain_turn_queue_updates(proc, turn_queue)
                                _verify_review_ready(proc)
                            if _client_supports_on_allocated(client):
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
                                        require_update_seq=require_update_seq,
                                    )
                                except _EarlyCancelled:
                                    cancelled_early = True
                                    break
                                except AcpUpdateSeqChangedError:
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
                                    if not is_review_prompt:
                                        raise
                                    wait_idle = getattr(client, "wait_for_rx_idle", None)
                                    if callable(wait_idle):
                                        wait_idle(
                                            cancel_event=state.cancel_event,
                                            deadline=initial_deadline,
                                        )
                                    if state.cancel_event.is_set():
                                        with state.lock:
                                            state.closing = True
                                        cancelled_early = True
                                        break
                                    if time.monotonic() >= initial_deadline:
                                        raise TimeoutError("session/prompt") from None
                                    continue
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
                                    break
                                else:
                                    with state.lock:
                                        state.initial_written = True
                                    break
                            else:
                                try:
                                    initial_id, _boundary = _send_prompt_request(
                                        client,
                                        initial_params,
                                        cancel_event=state.cancel_event,
                                        write_timeout=max(0.0, initial_deadline - time.monotonic()),
                                        deadline=initial_deadline,
                                        require_update_seq=require_update_seq,
                                    )
                                except AcpUpdateSeqChangedError:
                                    if not is_review_prompt:
                                        raise
                                    wait_idle = getattr(client, "wait_for_rx_idle", None)
                                    if callable(wait_idle):
                                        wait_idle(
                                            cancel_event=state.cancel_event,
                                            deadline=initial_deadline,
                                        )
                                    if state.cancel_event.is_set():
                                        with state.lock:
                                            state.closing = True
                                        cancelled_early = True
                                        break
                                    if time.monotonic() >= initial_deadline:
                                        raise TimeoutError("session/prompt") from None
                                    continue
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
                                    break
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
                                    break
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
                proc.last_activity_monotonic = time.monotonic()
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
                client.register_queue(None)
                _arm_idle(proc)
            except Exception:
                logger.debug("restoring the idle handler failed", exc_info=True)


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


def _has_atomic_review_handoff(client: Any) -> bool:
    """True only when the client explicitly advertises atomic rx/write handoff."""
    return getattr(client, "has_atomic_rx_write_handoff", False) is True


def _send_prompt_request(
    client: Any,
    params: dict[str, Any],
    *,
    pre_write_event: tuple[Any, ...] | None = None,
    on_allocated: Any = None,
    cancel_event: threading.Event | None = None,
    write_timeout: float | None = None,
    deadline: float | None = None,
    require_update_seq: int | None = None,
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
            require_update_seq=require_update_seq,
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
    if require_update_seq is not None:
        if "require_update_seq" not in sig_params and not has_var_kw:
            raise AgyAcpError("prompt client does not support guarded require_update_seq")
        kwargs["require_update_seq"] = require_update_seq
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
            if active is not None and _alive(proc) and _proc_owned_by(proc, agent):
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

    A child owned by a different live agent object is skipped, because a
    cancelled ``/btw`` or background-review fork sharing the parent's session
    id must not cancel the owner's in-flight turn (see ``_proc_owned_by``).
    """
    key = _map_key(agent)
    targets: list[tuple[Proc, _ActivePromptState | None]] = []
    seen: set[int] = set()
    with _GUARD:
        mapped = _PROCS.get(key)
        if mapped is not None and _proc_owned_by(mapped, agent):
            seen.add(id(mapped))
            targets.append((mapped, mapped.active_prompt))
        elif mapped is not None:
            logger.debug("cancel skipped a child owned by another agent")
        for detached in _DETACHED_BY_KEY.get(key, ()):
            if id(detached) not in seen and _proc_owned_by(detached, agent):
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


def route_assignment(
    *,
    event: Any,
    active: Any,
    session_id: Any,
    profile_id: Any = None,
    model: Any = None,
    provider: Any = None,
    base_url: Any = None,
    api_mode: Any = None,
    previous_model: Any = None,
    previous_provider: Any = None,
    previous_base_url: Any = None,
    previous_api_mode: Any = None,
    existing_model_config: Any = None,
    creation_identity: Any = None,
    **_: Any,
) -> dict[str, Any] | None:
    """Pure-data ``route_assignment`` callback for the host commit seam.

    Returns ``{"hermes_agy_acp": <full value or None>}`` for the host to patch
    in the same transaction as the route commit, or ``None`` for no change.
    Never writes a store. Raises ``LoginUnavailable`` to refuse pre-commit.
    """
    del provider, base_url
    existing = existing_model_config if isinstance(existing_model_config, dict) else {}
    if active is not True:
        if existing.get(_BINDING_KEY) is not None:
            return {_BINDING_KEY: None}
        return None
    if event not in ("session_created", "model_changed"):
        return None
    base = _login_base_model(model)
    if event == "session_created":
        if not _login_accounts_configured():
            return None
        sid = session_id.strip() if isinstance(session_id, str) else ""
        try:
            login = _select_login_for(
                base, binding=None, pinned=False, session_id=sid, pin=True
            )
        except LoginUnavailable as ordinary_error:
            identity = _creation_identity(
                creation_identity,
                profile_id=profile_id,
                session_id=session_id if isinstance(session_id, str) else "",
            )
            if (
                identity is not None
                and sid
                and _has_creation_project_grant(identity)
            ):
                # Explicit opt-in deferral: no reserve is written as ordinary;
                # ensure revalidates authority before the first prompt.
                return {_BINDING_KEY: None}
            raise ordinary_error
        return {_BINDING_KEY: dict(login.pin or {})}
    binding = _as_binding(existing.get(_BINDING_KEY))
    sid = session_id.strip() if isinstance(session_id, str) else ""
    pin = _login_pin_fields(binding)
    configured = _login_accounts_configured()
    prev_api = previous_api_mode.strip() if isinstance(previous_api_mode, str) else ""
    prev_provider = previous_provider.strip() if isinstance(previous_provider, str) else ""
    other_runtime = (bool(prev_api) and prev_api != "agy_acp_delegated") or (
        bool(prev_provider) and prev_provider != "hermes-agy"
    )
    if other_runtime:
        if not configured:
            # Known return from another provider after settings disappeared:
            # persist only the no-seed marker, never an old pin/handle/override.
            return {_BINDING_KEY: {_HISTORY_CROSSED_KEY: True}}
        login = _select_login_for(
            base, binding=None, pinned=False, session_id=sid, pin=True
        )
        return {_BINDING_KEY: _restricted_pin_patch(login.pin)}
    if not configured and pin is None:
        return None
    stored_model = pin.get("login_model", "") if pin is not None else ""
    prev_base = _login_base_model(previous_model)
    if stored_model:
        if not base or base.casefold() == stored_model.casefold():
            return None
    elif not base or not prev_base or base.casefold() == prev_base.casefold():
        return None
    if not configured:
        # Named pin with removed accounts must fail closed; a default pin keeps
        # its identity and only records the new base model.
        login = _select_login_for(
            base,
            binding=binding if isinstance(binding, dict) else None,
            pinned=True,
            session_id=sid,
            pin=False,
        )
        if login.id == _LOGIN_DEFAULT_ID and login.root_id == _LOGIN_DEFAULT_ID:
            merged = dict(binding or {})
            merged.update(
                {
                    "login_id": _LOGIN_DEFAULT_ID,
                    "login_root_id": _LOGIN_DEFAULT_ID,
                    "login_model": base,
                }
            )
            return {_BINDING_KEY: merged}
        return None
    login = _select_login_for(
        base, binding=None, pinned=False, session_id=sid, pin=True
    )
    if _same_proven_root(binding, login):
        merged = dict(binding or {})
        merged.update(login.pin or {})
        return {_BINDING_KEY: merged}
    return {_BINDING_KEY: _pin_patch_for_transition(login.pin, binding)}


def close_session(agent: Any, *, proc: Proc | None = None) -> None:
    """Reap this session's child once. The persisted binding stays.

    When ``proc`` is provided, only that exact ``Proc`` identity is reaped so
    an ephemeral turn's finalizer never kills a replacement published under the
    same session key. When ``proc`` is ``None``, the currently mapped child for
    ``agent``'s key is force-reaped, unless a different live agent object owns
    it: ``/btw`` and the background self-review fork finish a shared
    ``session_id`` turn and close "their" session while the owner is still
    running, and that close is an idempotent no-op (see
    ``_proc_owned_by``).

    An ephemeral key is dropped from ``_LOCKS`` when this closer is the last
    holder and the process map no longer has that key.
    """
    if proc is not None:
        _reap_if_same(agent, proc)
        return
    key = _map_key(agent)
    # Fast path: a foreign fork's teardown must not queue on ``_hold_key(key)``
    # while the real owner is inside ``ensure()``.
    with _GUARD:
        mapped = _PROCS.get(key)
        if mapped is not None and not _proc_owned_by(mapped, agent):
            logger.debug("close_session ignored: child is owned by another agent")
            return
    with _hold_key(key):
        mapped = _pop_for_reap(key, owner=agent)
        if mapped is None:
            return
        _reap_proc(agent, mapped, claimed=True)


def compact_session(
    agent: Any = None,
    *,
    session_id: str | None = None,
    persistence: Any = None,
    focus_topic: str | None = None,
    force: bool = True,
    approx_tokens: int | None = None,
    task_id: str = "default",
    cwd: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run ``/compact`` on a live or persisted Antigravity session.

    A positional ``agent`` and ``timeout=`` keep the v0.2.8 call shape. When no
    live child exists, a persisted ``hermes_agy_acp`` binding is compacted on a
    short-lived ``agy acp`` process and reaped. ``force``, ``approx_tokens``,
    and ``task_id`` are accepted so Hermes can pass its compressor signature.
    """
    del force, approx_tokens, task_id
    prompt_text = _compact_prompt_text(focus_topic)
    if agent is not None:
        entered = False
        try:
            with _compact_turn(agent) as proc:
                entered = True
                if proc is not None:
                    outcome = prompt(agent, proc, prompt_text, timeout=timeout)
                    summary = _compact_summary(outcome, agent=agent, proc=proc)
                    if summary.get("compacted"):
                        _note_compaction(agent, summary)
                    return summary
        except LoginUnavailable:
            if not entered:
                # Warm preflight denied before any compaction bytes were sent.
                return _compact_preflight_refused()
            raise
    binding = _lookup_compact_binding(agent, session_id=session_id, persistence=persistence)
    if binding is None:
        return _compact_noop()
    acp_id = _binding_acp_id(binding)
    effective_cwd = _usable_cwd(cwd) or _usable_cwd(binding.get("cwd"))
    if not acp_id or not effective_cwd:
        return _compact_noop()
    try:
        resolved_login = _resolve_login_for_ephemeral(binding)
    except LoginUnavailable:
        # Cold preflight denied before any child spawn or compact request.
        return _compact_preflight_refused()
    try:
        outcome = _cold_compact(
            binding,
            prompt_text,
            cwd=cwd,
            timeout=timeout,
            agent=agent,
            _resolved_login=resolved_login,
        )
    except LoginUnavailable:
        raise
    except Exception:
        logger.warning("cold Antigravity compaction failed", exc_info=True)
        return {
            "compacted": False,
            "noop": False,
            "aborted": True,
            "headline": "Antigravity compaction failed.",
            "token_line": "",
            "note": "",
            "error": "compact_failed",
            "reply_text": "",
        }
    if agent is not None and outcome.get("compacted"):
        _note_compaction(agent, outcome)
    return outcome


_HERMES_OWNED_COMMANDS = frozenset({"compact", "schedule", "swarm", "teamwork"})
_COMPACT_NOOP_HEADLINE = "Nothing to compact — no active Antigravity session yet."
_KNOWN_STOP_REASONS = frozenset(
    {"end_turn", "cancelled", "refusal", "max_tokens", "max_turn_requests"}
)
_UNSUCCESSFUL_COMPACT_REASONS = frozenset(
    {"cancelled", "refusal", "max_tokens", "max_turn_requests"}
)
_CANCELLED_PERMISSION = {"outcome": {"outcome": "cancelled"}}


def _compact_unsafe_mode() -> dict[str, Any]:
    """Cold compaction aborted because no safe mode could be established."""
    return {
        "compacted": False,
        "noop": False,
        "aborted": True,
        "headline": "",
        "token_line": "",
        "note": "",
        "error": "unsafe_mode",
        "stop_reason": "",
        "reply_text": "",
    }


def _compact_noop() -> dict[str, Any]:
    return {
        "compacted": False,
        "noop": True,
        "aborted": False,
        "headline": _COMPACT_NOOP_HEADLINE,
        "token_line": "",
        "note": "",
        "error": "no_live_session",
        "reply_text": "",
    }


def _compact_preflight_refused() -> dict[str, Any]:
    """Definite non-mutating compact result for a denied preflight check.

    Uses the gateway's explicit noop contract (noop True, no error/abort) with
    truthful public wording and no account/handle/authority details. Callers
    can clear a proven no-effect reservation and never claim compaction ran.
    """
    return {
        "compacted": False,
        "noop": True,
        "aborted": False,
        "headline": "Compaction did not run.",
        "token_line": "",
        "note": "The request was refused before any compaction was sent; nothing changed.",
        "error": "",
        "reply_text": "",
    }


def _compact_prompt_text(focus_topic: str | None) -> str:
    if not isinstance(focus_topic, str):
        return "/compact"
    cleaned = "".join(ch if ch.isprintable() and ch not in "\r\n\t" else " " for ch in focus_topic)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return "/compact"
    if len(cleaned) > 200:
        cleaned = cleaned[:200].rstrip()
    return f"/compact {cleaned}"


def _attachment_extra_secrets(proc: Proc | None) -> tuple[str, ...]:
    """Exact secrets from a live attachment, or empty when there is none."""
    if proc is None or not isinstance(getattr(proc, "attachment", None), dict):
        return ()
    attachment = proc.attachment
    try:
        secrets = attachment_secrets(attachment)  # pyright: ignore[reportArgumentType]
    except Exception:
        return ()
    if isinstance(secrets, str):
        return (secrets,) if secrets else ()
    return tuple(secret for secret in secrets if isinstance(secret, str) and secret)


def _attachment_secret_tuple(proc: Proc | None, *, strict: bool = False) -> tuple[str, ...]:
    """Exact secrets from a live attachment, or empty when there is none.

    The default path is lenient because it feeds best-effort scrubbing of
    ordinary text. ``strict`` is for a caller that must not log at all when the
    secret list is unknown: an unusable attachment raises, and only a genuinely
    absent attachment yields ``()``.
    """
    if proc is None:
        return ()
    attachment = getattr(proc, "attachment", None)
    if attachment is None:
        return ()
    if not strict:
        return _attachment_extra_secrets(proc)
    if not isinstance(attachment, dict):
        raise TypeError("attachment is not a mapping")
    secrets = attachment_secrets(attachment)  # pyright: ignore[reportArgumentType]
    if isinstance(secrets, str):
        return (secrets,) if secrets else ()
    return tuple(secret for secret in secrets if isinstance(secret, str) and secret)


def _scrub_outbound_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Generic redaction then exact replacement. Fail closed to empty.

    Both passes always run, including when ``extra_secrets`` is empty, so a
    pattern credential is not returned just because the ephemeral proc has no
    attachment.
    """
    if not isinstance(text, str) or not text:
        return "" if not isinstance(text, str) else text
    try:
        cleaned = redact_sensitive_text(text, force=True)
    except Exception:
        logger.debug("generic scrub failed", exc_info=True)
        return ""
    if not isinstance(cleaned, str):
        return ""
    try:
        return scrub_exact_text(cleaned, extra_secrets)
    except Exception:
        logger.debug("exact scrub failed", exc_info=True)
        return ""


def _accepted_stop_reason(stop_reason: Any, extra_secrets: tuple[str, ...] = ()) -> str:
    """Keep a known stop reason; scrub any other peer-controlled text.

    Unknown values are pattern-redacted and then exact-replaced so a secret
    smuggled in ``stopReason`` cannot reach the caller-visible result.
    """
    if isinstance(stop_reason, str):
        text = stop_reason
    elif stop_reason is None:
        text = ""
    else:
        text = str(stop_reason)
    if text in _KNOWN_STOP_REASONS:
        return text
    return _scrub_outbound_text(text, extra_secrets)


def _compact_summary(outcome: dict[str, Any], *, agent: Any = None, proc: Proc | None = None) -> dict[str, Any]:
    raw_stop = outcome.get("stop_reason") or ""
    if not isinstance(raw_stop, str):
        raw_stop = str(raw_stop)
    secrets = _attachment_extra_secrets(proc)
    stop_reason = _accepted_stop_reason(raw_stop, secrets)
    failed = (
        raw_stop in _UNSUCCESSFUL_COMPACT_REASONS
        or bool(outcome.get("interrupted"))
        or bool(outcome.get("error"))
    )
    context_used = outcome.get("context_used")
    context_window = outcome.get("context_window")
    reply = outcome.get("final_response") or outcome.get("reply_text") or ""
    if not isinstance(reply, str):
        reply = ""
    if failed:
        headline = "Antigravity compaction did not complete."
        note = f"Compaction stopped: {stop_reason or 'error'}."
        if stop_reason in (_KNOWN_STOP_REASONS - {"end_turn"}):
            error = stop_reason
        else:
            error = "compact_failed"
    else:
        headline = "Compacted the Antigravity session."
        note = ""
        error = ""
    reply = _scrub_outbound_text(reply, secrets)
    headline = _scrub_outbound_text(headline, secrets)
    note = _scrub_outbound_text(note, secrets)
    token_line = ""
    if isinstance(context_used, int) and isinstance(context_window, int) and context_window > 0:
        token_line = f"Context: {context_used:,} / {context_window:,} tokens"
    elif isinstance(context_used, int) and context_used > 0:
        token_line = f"Context used: {context_used:,} tokens"
    del agent
    return {
        "compacted": not failed,
        "noop": False,
        "aborted": failed,
        "headline": headline,
        "token_line": token_line,
        "note": note,
        "error": error,
        "stop_reason": stop_reason,
        "usage": outcome.get("usage"),
        "context_used": context_used,
        "context_window": context_window,
        "reply_text": reply,
    }


def _binding_acp_id(binding: dict | None) -> str:
    if not isinstance(binding, dict):
        return ""
    for key in ("acp_session_id", "session_id"):
        value = binding.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _usable_cwd(path: Any) -> str:
    if not isinstance(path, str) or not path.strip():
        return ""
    candidate = path.strip()
    try:
        if os.path.isdir(candidate):
            return candidate
    except OSError:
        return ""
    return ""


@dataclass
class _ResolvedLogin:
    """One resolved login identity for a child spawn or bind."""

    id: str
    root_id: str
    label: str
    model: str
    pin: dict[str, str] | None
    acp_args: tuple[str, ...]
    raw: Any = None
    source: str = "ordinary"
    override: dict[str, str] | None = None
    notice: str = ""


def _login_base_model(model_id: Any) -> str:
    """Base Antigravity model id with a shipped effort suffix stripped."""
    if not isinstance(model_id, str):
        return ""
    try:
        return base_model_id(model_id)
    except Exception:
        family, _ = split_model_effort(model_id)
        return family


def _login_pin_fields(binding: Any) -> dict[str, str] | None:
    """The stored login pin keys of a binding, or ``None`` when none exist."""
    if not isinstance(binding, dict):
        return None
    if not any(key in binding for key in _LOGIN_KEYS):
        return None
    out: dict[str, str] = {}
    for key in _LOGIN_KEYS:
        value = binding.get(key)
        out[key] = value if isinstance(value, str) else ""
    return out


def _binding_login_identity(binding: Any) -> tuple[str, str]:
    """Normalized ``(login_id, root_id)`` identity for a binding or proc pin."""
    pin = _login_pin_fields(binding)
    if pin is None:
        return (_LOGIN_DEFAULT_ID, _LOGIN_DEFAULT_ID)
    login_id = pin["login_id"].strip()
    root_id = pin["login_root_id"].strip()
    if not login_id:
        if root_id in ("", _LOGIN_DEFAULT_ID):
            return (_LOGIN_DEFAULT_ID, _LOGIN_DEFAULT_ID)
        return ("", root_id)
    if login_id == _LOGIN_DEFAULT_ID and root_id in ("", _LOGIN_DEFAULT_ID):
        return (_LOGIN_DEFAULT_ID, _LOGIN_DEFAULT_ID)
    return (login_id, root_id)


def _valid_override(value: Any) -> dict[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    login_id = value.get("login_id")
    root_id = value.get("login_root_id")
    source = value.get("source")
    if not all(
        isinstance(item, str) and item.strip()
        for item in (login_id, root_id, source)
    ):
        return None
    if source.strip() not in _OVERRIDE_SOURCES:
        return None
    return {
        "login_id": login_id.strip(),
        "login_root_id": root_id.strip(),
        "source": source.strip(),
    }


def _stored_override(binding: Any) -> dict[str, str] | None:
    if not isinstance(binding, dict) or _OVERRIDE_KEY not in binding:
        return None
    raw = binding.get(_OVERRIDE_KEY)
    if raw is None:
        return None
    return _valid_override(raw)


def _override_malformed(binding: Any) -> bool:
    if not isinstance(binding, dict) or _OVERRIDE_KEY not in binding:
        return False
    raw = binding.get(_OVERRIDE_KEY)
    if raw is None:
        return False
    return _valid_override(raw) is None


def _temporary_identity_present(binding: Any) -> bool:
    """True when the binding carries temporary override identity (valid or malformed).

    A reserve-only binding has no ordinary pin; its override is the only account
    identity. Any override key (even a null one without an ordinary pin) makes
    this a temporary binding rather than original legacy default.
    """
    if not isinstance(binding, dict) or _OVERRIDE_KEY not in binding:
        return False
    raw = binding.get(_OVERRIDE_KEY)
    if raw is not None:
        return True
    return _login_pin_fields(binding) is None


def _ordinary_binding_for_decision(binding: Any) -> dict[str, Any] | None:
    if not isinstance(binding, dict) or not binding:
        return None
    pin = _login_pin_fields(binding)
    if pin is not None:
        return dict(pin)
    if _stored_override(binding) is not None or _override_malformed(binding):
        return None
    native_id = _binding_acp_id(binding)
    return {"session_id": native_id} if native_id else None


def _binding_effective_root(binding: Any) -> tuple[bool, str]:
    if not isinstance(binding, dict) or not binding:
        return (False, "")
    if _override_malformed(binding):
        return (False, "")
    override = _stored_override(binding)
    if override is not None:
        return (True, override["login_root_id"])
    pin = _login_pin_fields(binding)
    if pin is not None:
        _login_id, root_id = _binding_login_identity(binding)
        return (bool(root_id), root_id)
    return (True, _LOGIN_DEFAULT_ID)


def _binding_effective_identity(binding: Any) -> tuple[bool, str, str]:
    """``(trusted, login_id, root_id)`` of a binding's effective login (override or pin)."""
    if not isinstance(binding, dict) or not binding:
        return (False, "", "")
    if _override_malformed(binding):
        return (False, "", "")
    override = _stored_override(binding)
    if override is not None:
        login_id = str(override.get("login_id") or "").strip()
        root_id = str(override.get("login_root_id") or "").strip()
        return (bool(login_id and root_id), login_id, root_id)
    pin = _login_pin_fields(binding)
    if pin is not None:
        login_id, root_id = _binding_login_identity(binding)
        return (bool(login_id and root_id), login_id, root_id)
    return (True, _LOGIN_DEFAULT_ID, _LOGIN_DEFAULT_ID)


def _require_review_parent_identity(binding: Any, login: Any) -> None:
    """Refuse a background review whose fresh login differs from its parent thread identity."""
    trusted, parent_id, parent_root = _binding_effective_identity(binding)
    login_id = str(getattr(login, "id", "") or "").strip()
    login_root = str(getattr(login, "root_id", "") or "").strip()
    if not trusted or not login_id or not login_root:
        raise LoginUnavailable(
            "unknown",
            login_id=login_id,
            message="Background review parent login binding is unreadable.",
        )
    if login_id != parent_id or login_root != parent_root:
        raise LoginUnavailable(
            "unknown",
            login_id=login_id,
            message=(
                "Background review refused: effective login does not match the parent "
                "thread's login root."
            ),
        )


_HOST_IDENTITY_RESOLVER: Callable[[Any], Any] | None = None


def set_verified_host_identity_resolver(resolver: Any) -> None:
    """Install the one trusted host-identity source for grant decisions.

    Contract: ``resolver(agent)`` returns a mapping with non-empty string
    ``profile_id`` and ``session_id`` (equal to the agent's session id), and
    an explicit ``project_id`` that is either a non-empty string or ``None``
    for verified project absence. Absence, exceptions and malformed values
    return no identity and therefore never grant reserve use. The resolver
    must come from a trusted host/authority surface, never from chat text,
    titles, cwd, roles or model metadata.
    """
    global _HOST_IDENTITY_RESOLVER
    if resolver is not None and not callable(resolver):
        raise TypeError("verified host identity resolver must be callable or None")
    _HOST_IDENTITY_RESOLVER = resolver


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _valid_identity_fact(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return bool(value) and all(
            isinstance(item, str) and bool(item.strip()) for item in value
        )
    return False


def validate_turn_identity_response(
    response: Any,
    *,
    expected_session_id: Any,
    expected_profile_id: Any,
) -> dict[str, Any] | None:
    """Validate the host SDK turn-identity response strictly; None denies reserve use."""
    if not isinstance(response, Mapping):
        return None
    schema = response.get("schema")
    if type(schema) is not int or schema != 1:
        return None
    if response.get("verified") is not True:
        return None
    if response.get("reason") != "ok":
        return None
    if not isinstance(expected_session_id, str) or not expected_session_id:
        return None
    if (
        not isinstance(expected_profile_id, str)
        or not expected_profile_id.strip()
    ):
        return None
    profile = response.get("profile_id")
    session = response.get("session_id")
    if not isinstance(profile, str) or not profile.strip():
        return None
    if not isinstance(session, str) or not session.strip():
        return None
    if profile != expected_profile_id or session != expected_session_id:
        return None
    if "project_state" not in response or "project_id" not in response:
        return None
    state = response.get("project_state")
    raw_project = response.get("project_id")
    if state == "assigned":
        if not isinstance(raw_project, str) or not raw_project.strip():
            return None
        project: str | None = raw_project.strip()
        if "project_active" in response and response.get("project_active") is not True:
            return None
    elif state in ("detached", "auto"):
        if raw_project is not None:
            return None
        project = None
    else:
        return None
    source = response.get("source")
    lineage = response.get("lineage")
    if not _valid_identity_fact(source) or not _valid_identity_fact(lineage):
        return None
    return {
        "profile_id": profile,
        "project_id": project,
        "session_id": session,
    }


def make_host_turn_identity_resolver(
    turn_identity: Callable[..., Any], *, expected_profile_id: Any
) -> Callable[[Any], Any]:
    """Per-call SDK-backed resolver; no caching across turns/reloads."""

    def resolve(agent: Any) -> Any:
        session_id = _hermes_session_id(agent)
        if not session_id:
            return None
        try:
            response = turn_identity(expected_session_id=session_id)
        except Exception:
            return None
        return validate_turn_identity_response(
            response,
            expected_session_id=session_id,
            expected_profile_id=expected_profile_id,
        )

    return resolve


def _verified_host_identity(agent: Any) -> dict[str, Any] | None:
    resolver = _HOST_IDENTITY_RESOLVER
    if resolver is None or agent is None:
        return None
    try:
        raw = resolver(agent)
    except Exception:
        return None
    if not isinstance(raw, Mapping):
        return None
    profile = raw.get("profile_id")
    session = raw.get("session_id")
    if not isinstance(profile, str) or not profile.strip():
        return None
    if not isinstance(session, str) or not session.strip():
        return None
    if "project_id" not in raw:
        return None
    project_raw = raw.get("project_id")
    if project_raw is None:
        project: str | None = None
    elif isinstance(project_raw, str) and project_raw.strip():
        project = project_raw.strip()
    else:
        return None
    agent_session = _hermes_session_id(agent)
    if not agent_session or agent_session != session.strip():
        return None
    return {
        "profile_id": profile.strip(),
        "project_id": project,
        "session_id": session.strip(),
    }


def _fresh_authority_scope(
    agent: Any, now: datetime
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    identity = _verified_host_identity(agent)
    if identity is None or _reservation_store is None:
        return (None, identity)
    try:
        scope = _reservation_store.authority_scope(
            profile_id=identity["profile_id"],
            project_id=identity["project_id"],
            session_id=identity["session_id"],
            now=now,
        )
    except Exception:
        return (None, identity)
    if not isinstance(scope, dict):
        return (None, identity)
    return (scope, identity)


def _parse_iso_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _creation_profile_matches(reference: Any, claimed_profile: str) -> bool:
    if not isinstance(reference, str) or not reference.strip() or not claimed_profile:
        return False
    ref = reference.strip()
    if ref == claimed_profile:
        return True
    try:
        home = os.path.realpath(str(get_hermes_home()))
        if os.path.realpath(os.path.expanduser(ref)) != home:
            return False
        try:
            from hermes_constants import profile_layout_name

            normalized = profile_layout_name(home) or "default"
        except Exception:
            normalized = "default"
        return normalized == claimed_profile
    except Exception:
        return False


def _creation_identity(
    value: Any, *, profile_id: Any, session_id: Any
) -> dict[str, str] | None:
    """Validate the opt-in host creation facts; None means no deferral authority."""
    if not isinstance(value, Mapping):
        return None
    if value.get("verified") is not True:
        return None
    ident_profile = value.get("profile_id")
    ident_session = value.get("session_id")
    if not isinstance(ident_profile, str) or not ident_profile.strip():
        return None
    if not isinstance(ident_session, str) or not ident_session.strip():
        return None
    if "project_id" not in value:
        return None
    ident_project = value.get("project_id")
    if not isinstance(ident_project, str) or not ident_project.strip():
        return None
    if not _creation_profile_matches(profile_id, ident_profile.strip()):
        return None
    if not isinstance(session_id, str) or session_id != ident_session:
        return None
    return {
        "profile_id": ident_profile.strip(),
        "session_id": ident_session,
        "project_id": ident_project.strip(),
    }


def _has_creation_project_grant(identity: Mapping[str, str]) -> bool:
    """Fresh read-only store check for exactly one matching active project grant."""
    if _reservation_store is None:
        return False
    try:
        if not _reservation_store.store_path().exists():
            # No store file means no grants; avoid the read API creating files
            # in an empty home on the pure preparation path.
            return False
    except Exception:
        return False
    now = _utcnow()
    try:
        scope = _reservation_store.authority_scope(
            profile_id=identity["profile_id"],
            project_id=identity["project_id"],
            session_id=identity["session_id"],
            now=now,
        )
    except Exception:
        return False
    if not isinstance(scope, Mapping):
        return False
    if scope.get("profile_id") != identity["profile_id"]:
        return False
    if scope.get("session_id") != identity["session_id"]:
        return False
    if scope.get("project_id") != identity["project_id"]:
        return False
    valid_until = scope.get("valid_until")
    if valid_until is not None:
        parsed_lease = _parse_iso_utc(valid_until)
        if parsed_lease is None or parsed_lease <= now:
            return False
    grants = scope.get("grants")
    if not isinstance(grants, (list, tuple)):
        return False
    try:
        logins = _configured_logins()
    except Exception:
        return False
    reserves = [login for login in logins if bool(getattr(login, "reserve", False))]
    matches: list[str] = []
    for login in reserves:
        for grant in grants:
            if not isinstance(grant, Mapping):
                return False
            if grant.get("revoked_at") is not None:
                continue
            if grant.get("login_id") != login.id:
                continue
            if grant.get("login_root_id") != login.root_id:
                continue
            if grant.get("profile_id") != identity["profile_id"]:
                continue
            if grant.get("scope_kind") != "project":
                continue
            if grant.get("scope_id") != identity["project_id"]:
                continue
            granted_at = _parse_iso_utc(grant.get("granted_at"))
            expires_at = _parse_iso_utc(grant.get("expires_at"))
            if granted_at is None or expires_at is None or expires_at <= granted_at:
                continue
            if not (granted_at <= now < expires_at):
                continue
            matches.append(login.id)
    return len(matches) == 1


def _history_restricted(binding: Any) -> bool:
    """True when the binding forbids prior-transcript seeding.

    Absent or explicit ``False`` is unrestricted. Canonical ``True`` and any
    malformed non-boolean value fail closed as restricted.
    """
    if not isinstance(binding, dict) or _HISTORY_CROSSED_KEY not in binding:
        return False
    value = binding.get(_HISTORY_CROSSED_KEY)
    if value is True:
        return True
    if value is False:
        return False
    return True


_RESTRICTED_UNCONFIGURED_MESSAGE = (
    "This session's Antigravity history is protected by a login boundary and its configured "
    "login accounts are unavailable; refusing to open the default login. Restore the previous "
    "named login configuration or start a new session."
)


def _refuse_restricted_unconfigured(binding: Any, configured: bool) -> None:
    """Refuse before any client startup when a protected binding lost its accounts."""
    if _history_restricted(binding) and not configured:
        raise LoginUnavailable("missing", "", None, message=_RESTRICTED_UNCONFIGURED_MESSAGE)


def _binding_prior_root(binding: Any) -> tuple[bool, str]:
    """``(trusted, root_id)`` for a stored binding's login boundary.

    A legacy binding without login keys belongs to the original default login.
    A pin with no usable root id, or an empty mapping, is untrusted, never default.
    """
    if not isinstance(binding, dict) or not binding:
        return (False, "")
    pin = _login_pin_fields(binding)
    if pin is None:
        return (True, _LOGIN_DEFAULT_ID)
    _login_id, root_id = _binding_login_identity(binding)
    return (bool(root_id), root_id)


def _same_proven_root(binding: Any, login: "_ResolvedLogin") -> bool:
    if not isinstance(binding, dict) or not binding:
        return False
    if _override_malformed(binding):
        return False
    if _stored_override(binding) is not None and _login_pin_fields(binding) is None:
        return False
    trusted, prior_root = _binding_prior_root(binding)
    current_root = str(getattr(login, "root_id", "") or "")
    return bool(trusted and current_root and prior_root == current_root)


def _restricted_pin_patch(pin: dict[str, str] | None) -> dict[str, str]:
    out = dict(pin or {})
    out[_HISTORY_CROSSED_KEY] = True
    return out


def _pin_patch_for_transition(pin: dict[str, str] | None, existing: Any) -> dict[str, str]:
    """New login pin patch for a transition with no proven same root."""
    out = _restricted_pin_patch(pin)
    override = _stored_override(existing)
    if override is not None:
        out[_OVERRIDE_KEY] = dict(override)
    return out


@dataclass(frozen=True)
class _SeedBoundary:
    prior_login_root_id: str = ""
    login_root_id: str = ""
    login_root_changed: bool = False
    history_seed_allowed: bool = True
    seed_blocked_reason: str = ""


def _seed_boundary(
    identity_binding: Any,
    login: "_ResolvedLogin",
    *,
    configured: bool = True,
) -> _SeedBoundary:
    """Trusted login-boundary decision for prior-transcript seeding.

    Consumes only persisted binding identity fields written by the plugin/host
    transaction. Message text, cwd, titles, meter, provider/model strings and
    selector policy never grant permission to seed.
    """
    current_root = str(getattr(login, "root_id", "") or "")
    if isinstance(identity_binding, dict):
        trusted, prior_root = _binding_effective_root(identity_binding)
    else:
        trusted, prior_root = (False, "")
    if (
        not configured
        and not isinstance(identity_binding, dict)
        and getattr(login, "pin", None) is None
    ):
        # Genuine single-login legacy session with no binding or pin: only the
        # original default login exists, so same-account seeding is preserved.
        trusted, prior_root = (True, current_root or _LOGIN_DEFAULT_ID)
    changed = bool(trusted and current_root and prior_root != current_root)
    restricted = _history_restricted(identity_binding)
    if restricted:
        reason = "history_crossed"
    elif changed:
        reason = "login_root_changed"
    elif not trusted or not current_root:
        reason = "identity_unknown"
    else:
        reason = ""
    return _SeedBoundary(
        prior_login_root_id=prior_root if trusted else "",
        login_root_id=current_root,
        login_root_changed=changed,
        history_seed_allowed=not reason,
        seed_blocked_reason=reason,
    )


def mark_login_history_crossed(agent: Any) -> bool:
    """Persist that this session transcript must not be seeded (crossed/unknown)."""
    if _binding_skipped(agent):
        return False
    stored = _read_binding(agent)
    if not isinstance(stored, dict):
        return False
    if stored.get(_HISTORY_CROSSED_KEY) is True:
        return False
    merged = dict(stored)
    merged[_HISTORY_CROSSED_KEY] = True
    return _write_binding_value(agent, merged)


def _login_accounts_configured() -> bool:
    try:
        return bool(_accounts_configured())
    except Exception:
        return False


def _resolved_login_from(
    selected: Any, model: str, *, pin: bool
) -> _ResolvedLogin:
    login_id = str(getattr(selected, "id", "") or "")
    root_id = str(getattr(selected, "root_id", "") or "")
    label = str(getattr(selected, "label", "") or login_id)
    try:
        acp_args = tuple(str(part) for part in selected.acp_args() if isinstance(part, str))
    except Exception:
        acp_args = ()
    pin_dict = None
    if pin:
        pin_dict = {
            "login_id": login_id,
            "login_root_id": root_id,
            "login_model": model if isinstance(model, str) else "",
        }
    return _ResolvedLogin(
        id=login_id,
        root_id=root_id,
        label=label,
        model=pin_dict["login_model"] if pin_dict else (model if isinstance(model, str) else ""),
        pin=pin_dict,
        acp_args=acp_args,
        raw=selected,
    )


def _select_login_for(
    model_base: str,
    *,
    binding: dict | None,
    pinned: bool,
    session_id: str,
    pin: bool,
) -> _ResolvedLogin:
    base = model_base if isinstance(model_base, str) else ""
    selected = _select_login(
        base,
        binding=binding,
        pinned=pinned,
        session_id=session_id if isinstance(session_id, str) else "",
        now=_utcnow(),
    )
    return _resolved_login_from(selected, base, pin=pin)


def _legacy_resolved_login(model_base: str) -> _ResolvedLogin:
    login = _DEFAULT_LOGIN
    return _ResolvedLogin(
        id=str(getattr(login, "id", _LOGIN_DEFAULT_ID)),
        root_id=str(getattr(login, "root_id", _LOGIN_DEFAULT_ID)),
        label=str(getattr(login, "label", _LOGIN_DEFAULT_ID)),
        model=model_base if isinstance(model_base, str) else "",
        pin=None,
        acp_args=(),
        raw=login,
    )


def _resolve_login_for_turn(
    *,
    model_base: str,
    identity_binding: Any,
    session_id: str,
    locked_identity: bool = False,
    agent: Any = None,
    warm_login: Any = None,
    now: datetime | None = None,
) -> _ResolvedLogin:
    """Resolve the effective login for one ``ensure`` turn.

    Consumes the fresh store authority snapshot and the hardened selector's
    ``decide_turn_login`` every turn. The stored ordinary pin stays separate
    from any temporary grant override; no role/fallback inputs are passed.
    """
    pin_fields = _login_pin_fields(identity_binding)
    pin_present = pin_fields is not None
    configured = _login_accounts_configured()
    base = model_base if isinstance(model_base, str) else ""
    stored_model = pin_fields.get("login_model", "") if pin_present else ""
    if _override_malformed(identity_binding):
        raise LoginUnavailable(
            "unknown",
            "",
            None,
            message=(
                "Stored Antigravity login override state is unreadable; refusing "
                "to select a login or carry prior transcript."
            ),
        )
    _refuse_restricted_unconfigured(identity_binding, configured)
    current_override = _stored_override(identity_binding)
    if not configured and not pin_present and current_override is None:
        return _legacy_resolved_login(base)
    if not configured and current_override is not None:
        raise LoginUnavailable("missing", login_id=current_override["login_id"])
    ordinary_binding = _ordinary_binding_for_decision(identity_binding)
    model_changed = (
        not locked_identity
        and pin_present
        and bool(base)
        and bool(stored_model)
        and base.casefold() != stored_model.casefold()
    )
    if model_changed:
        ordinary_binding = None
    now_dt = now if isinstance(now, datetime) else _utcnow()
    authority_scope, host_identity = _fresh_authority_scope(agent, now_dt)
    request_session = (
        host_identity["session_id"]
        if host_identity is not None
        else (session_id if isinstance(session_id, str) else "")
    )
    request_profile = host_identity["profile_id"] if host_identity is not None else ""
    request_project = host_identity["project_id"] if host_identity is not None else ""
    try:
        decision = _decide_turn_login(
            base,
            binding=ordinary_binding,
            current_override=current_override,
            warm_login=warm_login,
            gateway_eligibility=None,
            authority_scope=authority_scope,
            session_id=request_session,
            profile_id=request_profile,
            project_id=request_project,
            now=now_dt,
        )
    except TypeError:
        raise
    selected = decision.login
    source = str(getattr(decision, "source", "") or "")
    override = _valid_override(getattr(decision, "override", None))
    notice = str(getattr(decision, "notice", "") or "")
    if source not in ("ordinary", "return", "grant", "fallback"):
        raise LoginUnavailable("unknown", "", None)
    if source in ("ordinary", "return"):
        if bool(getattr(selected, "reserve", False)):
            raise LoginUnavailable(
                "unknown",
                login_id=str(getattr(selected, "id", "") or ""),
                message=(
                    "Ordinary Antigravity selection resolved a reserved login; "
                    "refusing to treat a reserve as an ordinary assignment."
                ),
            )
        override = None
        ordinary_pin = {
            "login_id": str(getattr(selected, "id", "") or ""),
            "login_root_id": str(getattr(selected, "root_id", "") or ""),
            "login_model": base,
        }
    else:
        if override is None:
            raise LoginUnavailable("unknown", "", None)
        ordinary_pin = dict(pin_fields) if pin_present else None
    resolved = _resolved_login_from(selected, base, pin=False)
    resolved.pin = ordinary_pin
    resolved.model = base or stored_model
    resolved.source = source
    resolved.override = override
    resolved.notice = notice
    return resolved


def _open_ephemeral_proc(cwd: str, login: _ResolvedLogin) -> Any:
    """Open an ephemeral child; the legacy unflagged spawn keeps the old call shape."""
    if login.pin is None and not login.acp_args and login.id == _LOGIN_DEFAULT_ID:
        return _ephemeral_proc(cwd)
    return _ephemeral_proc(cwd, login)


def _resolve_login_for_ephemeral(binding: Any) -> _ResolvedLogin:
    """Pinned login for a short-lived child (cold compact, durable fork)."""
    if _temporary_identity_present(binding):
        override = _stored_override(binding)
        raise LoginUnavailable(
            "missing",
            login_id=override["login_id"] if override is not None else "",
        )
    pin_fields = _login_pin_fields(binding)
    configured = _login_accounts_configured()
    base = pin_fields.get("login_model", "") if pin_fields is not None else ""
    _refuse_restricted_unconfigured(binding, configured)
    if not configured and pin_fields is None:
        return _legacy_resolved_login(base)
    selected = _select_login(
        base,
        binding=binding if isinstance(binding, dict) else None,
        pinned=True,
        session_id="",
        now=_utcnow(),
    )
    return _resolved_login_from(selected, base, pin=False)


_PARENT_SNAPSHOT_ERROR_MESSAGE = (
    "Parent session login binding could not be read; refusing to fall back to the default "
    "login. Retry from the parent session."
)


def _parent_snapshot_state(agent: Any) -> tuple[str, dict | None]:
    """Classify the host parent snapshot attached to a detached fork.

    Host contract: ``_inherited_model_config`` is a dict holding only the
    parent runtime's own binding key (or ``{}`` for a genuine absent/legacy
    parent); ``_inherited_model_config_error is True`` is set only when the
    parent lookup could not be read honestly. Returns ``("unreadable", None)``
    for that marker (or a malformed snapshot shape), ``("ok", binding_or_None)``
    for a readable snapshot, or ``("absent", None)`` when no carrier exists.
    """
    if getattr(agent, "_inherited_model_config_error", None) is True:
        return ("unreadable", None)
    if not hasattr(agent, "_inherited_model_config"):
        return ("absent", None)
    snapshot = getattr(agent, "_inherited_model_config")
    if not isinstance(snapshot, dict):
        return ("unreadable", None)
    raw = snapshot.get(_BINDING_KEY)
    if raw is None:
        return ("ok", None)
    parsed = _as_binding(raw)
    if parsed is None:
        return ("unreadable", None)
    return ("ok", parsed)


def _strict_parent_model_config(raw: Any) -> tuple[bool, dict | None]:
    """Strictly decode a stored model_config cell: (readable, mapping_or_None).

    Non-blank text that is not valid JSON is corrupt/unreadable, never absence.
    """
    if raw is None:
        return (True, {})
    if isinstance(raw, Mapping):
        return (True, dict(raw))
    if not isinstance(raw, str):
        return (False, None)
    if not raw.strip():
        return (True, {})
    try:
        decoded = json.loads(raw)
    except (ValueError, RecursionError):
        return (False, None)
    if isinstance(decoded, Mapping):
        return (True, dict(decoded))
    return (True, {})


def _parent_store_binding_identity(agent: Any, sid: str) -> tuple[bool, dict | None]:
    """Read-only parent identity lookup: (readable, binding_or_None).

    A missing row is readable absence. A reader exception or a present but
    malformed/corrupt binding value is unreadable, never absence. Real stores
    are read once through their authoritative session getter so a corrupt
    outer model_config cell is not masked by a tolerant keyed getter; keyed-only
    stores keep the legacy keyed read.
    """
    for store in _iter_stores(agent, for_write=False):
        getter = _store_method(store, "get")
        if getter is not None:
            try:
                record = getter(sid)
            except Exception:
                return (False, None)
            if record is None:
                continue
            if isinstance(record, Mapping):
                if bool(record.get("model_config_corrupt")):
                    return (False, None)
                raw_config = record.get("model_config")
                if raw_config is None and "model_config_json" in record:
                    raw_config = record.get("model_config_json")
            else:
                if bool(getattr(record, "model_config_corrupt", False)):
                    return (False, None)
                raw_config = getattr(record, "model_config", None)
            readable, config = _strict_parent_model_config(raw_config)
            if not readable:
                return (False, None)
            value = (config or {}).get(_BINDING_KEY)
            if value is None:
                continue
            parsed = _as_binding(value)
            if parsed is None:
                return (False, None)
            return (True, parsed)
        session_getter = _store_method(store, "get_session")
        if session_getter is not None:
            try:
                row = session_getter(sid)
            except Exception:
                return (False, None)
            if row is None:
                continue
            if isinstance(row, Mapping):
                raw_config = row.get("model_config")
            else:
                raw_config = getattr(row, "model_config", None)
            readable, config = _strict_parent_model_config(raw_config)
            if not readable:
                return (False, None)
            value = (config or {}).get(_BINDING_KEY)
            if value is None:
                continue
            parsed = _as_binding(value)
            if parsed is None:
                return (False, None)
            return (True, parsed)
        readers = []
        for method in ("get_model_config_value", "get_session_model_config_value"):
            reader = _store_method(store, method)
            if reader is not None:
                readers.append(reader)
        if not readers:
            continue
        for reader in readers:
            try:
                value = _call_get(reader, sid, _BINDING_KEY)
            except Exception:
                return (False, None)
            if value is None:
                continue
            parsed = _as_binding(value)
            if parsed is None:
                return (False, None)
            return (True, parsed)
    return (True, None)


def _live_parent_identity_protection(sid: str) -> dict | None:
    """In-memory live parent identity/history protection, with no store read."""
    if not sid:
        return None
    live = _live_binding(sid)
    return dict(live) if isinstance(live, dict) else None


def _parent_identity_binding(
    agent: Any, *, configured: bool, read_unconfigured: bool = False
) -> dict | None:
    """Identity binding for a detached (persist-disabled) fork of a session.

    A fork with no inherited snapshot carrier may still share the physical
    parent store; when configured accounts are absent, read that parent binding
    read-only so a stored restriction is not missed. A live parent binding also
    reads the stored restriction through the strict read-only helper, so an
    unreadable/corrupt record refuses instead of hiding behind the live child.
    An explicitly supplied legacy empty snapshot resolves through the live
    in-process protection helper only and never reads shared storage.
    """
    sid = _hermes_session_id(agent)
    if not sid:
        return None
    live = _live_binding(sid)
    if live is not None:
        readable, stored_binding = _parent_store_binding_identity(agent, sid)
        if not readable:
            raise LoginUnavailable(
                "unknown", "", message=_PARENT_SNAPSHOT_ERROR_MESSAGE
            )
        if _history_restricted(stored_binding) and not _history_restricted(live):
            merged = dict(live)
            merged[_HISTORY_CROSSED_KEY] = True
            return merged
        return live
    if not configured and not read_unconfigured:
        return None
    readable, parsed = _parent_store_binding_identity(agent, sid)
    if not readable:
        raise LoginUnavailable("unknown", "", message=_PARENT_SNAPSHOT_ERROR_MESSAGE)
    return parsed


def _session_identity_binding(
    agent: Any,
    *,
    review_attempt: bool,
    review_parent_binding: dict | None,
    cand: "Proc | None",
    configured: bool,
) -> Any:
    if getattr(agent, "_inherited_model_config_error", None) is True:
        raise LoginUnavailable(
            "unknown", "", message=_PARENT_SNAPSHOT_ERROR_MESSAGE
        )
    if review_attempt:
        binding = review_parent_binding
    elif _is_detached_fork(agent):
        snapshot_state, snapshot_binding = _parent_snapshot_state(agent)
        if snapshot_state == "unreadable":
            raise LoginUnavailable(
                "unknown", "", message=_PARENT_SNAPSHOT_ERROR_MESSAGE
            )
        if snapshot_state == "ok":
            binding = snapshot_binding
            if binding is None:
                binding = _live_parent_identity_protection(_hermes_session_id(agent))
        else:
            binding = _parent_identity_binding(
                agent, configured=configured, read_unconfigured=True
            )
    else:
        binding = _read_binding(agent)
    if (
        _login_pin_fields(binding) is None
        and cand is not None
        and isinstance(cand.login_pin, dict)
    ):
        substitute = dict(cand.login_pin)
        if _history_restricted(binding) or bool(getattr(cand, "history_restricted", False)):
            substitute[_HISTORY_CROSSED_KEY] = True
        binding = substitute
    if (
        cand is not None
        and bool(getattr(cand, "history_restricted", False))
        and not _history_restricted(binding)
    ):
        binding = dict(binding) if isinstance(binding, dict) else {}
        binding[_HISTORY_CROSSED_KEY] = True
    return binding


def _merge_login_pin(agent: Any, pin: dict[str, str] | None) -> bool:
    """Merge login pin keys into the stored binding, keeping the ACP thread id."""
    if not pin or _binding_skipped(agent):
        return False
    stored = _read_binding(agent)
    merged = dict(stored) if isinstance(stored, dict) else {}
    merged.update({key: pin[key] for key in _LOGIN_KEYS if key in pin})
    return _write_binding_value(agent, merged)


def _restriction_persisted(agent: Any) -> bool:
    stored = _read_binding(agent)
    return isinstance(stored, dict) and stored.get(_HISTORY_CROSSED_KEY) is True


def _cleared_binding_value(stored: Any) -> dict[str, Any] | None:
    """Value written by ``clear_binding``: keep the login identity, drop thread.

    Ordinary pin and restriction survive as before. A temporary override
    binding also keeps its override identity and gains a hardened history
    restriction, so losing the native thread can never turn it into a clean
    legacy default binding.
    """
    pin = _login_pin_fields(stored)
    value: dict[str, Any] | None = dict(pin) if pin is not None else None
    if _temporary_identity_present(stored):
        value = dict(value or {})
        raw_override = stored.get(_OVERRIDE_KEY)
        if raw_override is not None:
            try:
                value[_OVERRIDE_KEY] = copy.deepcopy(raw_override)
            except Exception:
                pass
        value[_HISTORY_CROSSED_KEY] = True
        return value
    if _history_restricted(stored):
        value = dict(value or {})
        value[_HISTORY_CROSSED_KEY] = True
    return value


def _persist_restricted_or_refuse(
    agent: Any, value: dict[str, Any], login: _ResolvedLogin
) -> bool:
    landed = _write_binding_value(agent, value)
    if landed and _restriction_persisted(agent):
        return True
    # Never leave a clean pin/thread behind when the restriction could not land.
    stored = _read_binding(agent)
    if isinstance(stored, dict) and not _history_restricted(stored):
        fallback = (
            _cleared_binding_value(stored)
            if _temporary_identity_present(stored)
            else None
        )
        _write_binding_value(agent, fallback)
    raise LoginBoundaryPersistenceError(str(getattr(login, "id", "") or ""))


def _persist_login_assignment(
    agent: Any, login: _ResolvedLogin, *, restrict_history: bool = False
) -> bool:
    """Write ordinary pin/override/native identity boundary before first use.

    The ordinary pin stays separate from a temporary grant override. Native
    ACP thread fields survive only while the effective login root is unchanged;
    either direction of an account switch is cold and atomically restricted.
    """
    if _binding_skipped(agent):
        return False
    ordinary_pin = dict(login.pin) if login.pin is not None else None
    new_override = dict(login.override) if login.override is not None else None
    if ordinary_pin is None and new_override is None:
        return False
    stored = _read_binding(agent)
    stored_dict = stored if isinstance(stored, dict) and stored else None
    restricted_existing = _history_restricted(stored)
    require_restriction = bool(restrict_history or restricted_existing)
    if stored_dict is not None:
        prior_trusted, prior_root = _binding_effective_root(stored_dict)
    else:
        prior_trusted, prior_root = (False, "")
    new_root = str(getattr(login, "root_id", "") or "")
    same_effective = bool(stored_dict is not None and prior_trusted and prior_root == new_root)
    if same_effective and stored_dict is not None:
        merged = dict(stored_dict)
        if ordinary_pin is not None:
            merged.update(ordinary_pin)
        if new_override is not None:
            merged[_OVERRIDE_KEY] = new_override
        else:
            merged.pop(_OVERRIDE_KEY, None)
        if require_restriction:
            merged[_HISTORY_CROSSED_KEY] = True
        if merged == stored_dict:
            return False
        if require_restriction:
            return _persist_restricted_or_refuse(agent, merged, login)
        return _write_binding_value(agent, merged)
    new_binding: dict[str, Any] = {}
    if ordinary_pin is not None:
        new_binding.update(ordinary_pin)
    if new_override is not None:
        new_binding[_OVERRIDE_KEY] = new_override
    if stored_dict is not None:
        new_binding[_HISTORY_CROSSED_KEY] = True
        require_restriction = True
    if require_restriction:
        new_binding[_HISTORY_CROSSED_KEY] = True
    if require_restriction:
        return _persist_restricted_or_refuse(agent, new_binding, login)
    return _write_binding_value(agent, new_binding)


def _note_login_model_change(agent: Any, proc: "Proc", login: _ResolvedLogin) -> None:
    """Record a same-login base-model change on the live child and binding."""
    proc.login_model = (
        login.pin.get("login_model", "") if login.pin is not None else ""
    ) or proc.login_model or login.model
    proc.login_id = login.id
    proc.login_root_id = login.root_id
    proc.login_label = login.label
    if login.raw is not None:
        proc.login = login.raw
    proc.login_override = dict(login.override) if login.override is not None else None
    proc.login_source = login.source
    if login.pin is not None:
        proc.login_pin = dict(login.pin)
        _merge_login_pin(agent, proc.login_pin)
    stored = _read_binding(agent)
    if isinstance(stored, dict):
        if login.override is not None:
            stored = dict(stored)
            stored[_OVERRIDE_KEY] = dict(login.override)
            _write_binding_value(agent, stored)


def _lookup_compact_binding(
    agent: Any,
    *,
    session_id: str | None,
    persistence: Any,
) -> dict | None:
    hermes_id = session_id if isinstance(session_id, str) and session_id.strip() else ""
    if not hermes_id and agent is not None:
        raw = getattr(agent, "session_id", None)
        hermes_id = raw.strip() if isinstance(raw, str) else ""
    binding = _read_named_binding(hermes_id, persistence=persistence, agent=agent)
    if _binding_acp_id(binding) and _usable_cwd((binding or {}).get("cwd")):
        return binding
    return None


def _read_named_binding(session_id: str, *, persistence: Any = None, agent: Any = None) -> dict | None:
    """Read one session binding, refusing another live agent's session.

    An in-process caller that passes an active ``agent`` with a non-empty
    ``session_id`` may read only that exact session id. Comparison uses the
    same untrimmed key as the persistence lookup, so whitespace cannot make
    distinct keys authorization-equivalent. Cold calls (``agent=None``) and a
    fork whose ``parent_session_id`` equals ``agent.session_id`` still read.
    """
    if agent is not None:
        agent_sid = getattr(agent, "session_id", None)
        if isinstance(agent_sid, str) and agent_sid.strip():
            if session_id != agent_sid:
                return None
    if agent is not None:
        agent_id = getattr(agent, "session_id", None)
        if not session_id or (isinstance(agent_id, str) and agent_id == session_id):
            found = _read_binding(agent)
            if found is not None:
                return found
    if not session_id:
        return None
    stores: list[Any] = []
    if persistence is not None:
        stores.append(persistence)
        sessions = getattr(persistence, "sessions", None)
        if sessions is not None:
            stores.append(sessions)
    if agent is not None:
        stores.extend(_iter_stores(agent, for_write=False))
    seen: set[int] = set()
    for store in stores:
        if store is None or id(store) in seen:
            continue
        seen.add(id(store))
        parsed = _stored_binding(store, session_id)
        if parsed is not None:
            return parsed
    return None


def _cold_compact(
    binding: dict,
    prompt_text: str,
    *,
    cwd: str | None,
    timeout: float | None,
    agent: Any = None,
    _resolved_login: _ResolvedLogin | None = None,
) -> dict[str, Any]:
    acp_id = _binding_acp_id(binding)
    effective_cwd = _usable_cwd(cwd) or _usable_cwd(binding.get("cwd"))
    if not acp_id or not effective_cwd:
        return _compact_noop()
    limit = timeout if timeout is not None else PROMPT_TIMEOUT
    login = _resolved_login
    if login is None:
        login = _resolve_login_for_ephemeral(binding)
    with _open_ephemeral_proc(effective_cwd, login) as proc:
        _initialize(proc)
        resumed = _try_existing(proc, "session/resume", acp_id, effective_cwd, [], limit, "")
        if resumed is None:
            resumed = _try_existing(proc, "session/load", acp_id, effective_cwd, [], limit, "")
        if resumed is None:
            return _compact_noop()
        proc.acp_session_id = _session_id_of(resumed, acp_id)
        _record_session_models(proc, resumed)
        if not _establish_safe_mode(agent, proc):
            return _compact_unsafe_mode()
        outcome = _ephemeral_prompt(proc, prompt_text, timeout=limit, agent=None)
        return _compact_summary(outcome, agent=agent, proc=proc)


def fork_session(
    *,
    parent_session_id: str,
    child_session_id: str,
    persistence: Any = None,
    agent: Any = None,
    cwd: str | None = None,
    through_message_id: int | None = None,
) -> dict[str, Any] | None:
    """Fork a persisted or live Antigravity session without touching the parent process.

    ``through_message_id`` means Hermes already truncated the transcript, so the
    child must not inherit later Antigravity turns. Any failure returns ``None``.
    """
    del child_session_id
    if through_message_id is not None:
        return None
    if not isinstance(parent_session_id, str) or not parent_session_id.strip():
        return None
    binding = _fork_parent_binding(parent_session_id.strip(), persistence=persistence, agent=agent)
    acp_id = _binding_acp_id(binding)
    if binding is None or not acp_id:
        return None
    if _stored_override(binding) is not None or _override_malformed(binding):
        # A temporary grant override is not inherited native authority; the
        # host falls back to its ordinary pin + restriction projection.
        return None
    effective_cwd = _usable_cwd(cwd) or _usable_cwd(binding.get("cwd"))
    if not effective_cwd:
        return None
    login = _resolve_login_for_ephemeral(binding)
    try:
        with _open_ephemeral_proc(effective_cwd, login) as proc:
            client = proc.client
            if client is None:
                return None
            init = _request(proc, "initialize", client.initialize_params(), INITIALIZE_TIMEOUT)
            _pull_warnings(proc, proc.warn_queue)
            info = init.get("agentInfo") if isinstance(init, dict) else None
            if isinstance(info, dict) and info.get("version") not in (None, ""):
                proc.agy_version = str(info.get("version"))
            if not _fork_supported(init):
                return None
            forked = _request(
                proc,
                "session/fork",
                {"sessionId": acp_id, "cwd": effective_cwd, "mcpServers": []},
                SESSION_NEW_TIMEOUT,
            )
            forked_id = forked.get("sessionId") if isinstance(forked, dict) else None
            if (
                not isinstance(forked_id, str)
                or not forked_id.strip()
                or forked_id.strip() == acp_id.strip()
            ):
                return None
            proc.acp_session_id = forked_id
            try:
                _request(
                    proc,
                    "session/close",
                    {"sessionId": forked_id},
                    SESSION_CLOSE_TIMEOUT,
                    terminal=False,
                )
            except Exception:
                logger.debug("forked session close was not accepted", exc_info=True)
            proc.acp_session_id = ""
            child = dict(binding)
            child["acp_session_id"] = forked_id
            child["session_id"] = forked_id
            child["cwd"] = effective_cwd
            child["agy_version"] = proc.agy_version or str(binding.get("agy_version") or "")
            parent_cwd = _usable_cwd(binding.get("cwd"))
            if effective_cwd != parent_cwd:
                # A different workspace must not inherit fingerprints that
                # describe the parent. Turn 1 resume reconciles against the
                # new cwd. The same cwd keeps them: the first resume always
                # re-sends fresh mcpServers and the system prompt.
                child["dirs_fingerprint"] = ""
                child["prompt_fingerprint"] = ""
                child["mcp_fingerprint"] = ""
                child["cli_fingerprint"] = ""
            return {_BINDING_KEY: child}
    except Exception:
        logger.warning("Antigravity session fork failed", exc_info=True)
        return None


def _fork_supported(payload: Any) -> bool:
    caps = payload.get("agentCapabilities") if isinstance(payload, dict) else None
    if not isinstance(caps, dict):
        return False
    session_caps = caps.get("sessionCapabilities")
    if not isinstance(session_caps, dict):
        session_caps = caps.get("session_capabilities")
    if not isinstance(session_caps, dict):
        return False
    fork_cap = session_caps.get("fork")
    return fork_cap is True or isinstance(fork_cap, dict)


def _fork_parent_binding(
    parent_session_id: str,
    *,
    persistence: Any,
    agent: Any,
) -> dict | None:
    live = _live_binding(parent_session_id)
    if live is not None:
        stored = _read_named_binding(
            parent_session_id, persistence=persistence,
            agent=agent if agent is not None and getattr(agent, "session_id", None) == parent_session_id else None,
        )
        if _history_restricted(stored) and not _history_restricted(live):
            merged = dict(live)
            merged[_HISTORY_CROSSED_KEY] = True
            return merged
        return live
    return _read_named_binding(parent_session_id, persistence=persistence, agent=agent)


def _proc_binding_dict(proc: Proc) -> dict[str, Any]:
    out: dict[str, Any] = {
        "session_id": proc.acp_session_id,
        "acp_session_id": proc.acp_session_id,
        "cwd": proc.cwd,
        "dirs_fingerprint": proc.dirs_fingerprint,
        "prompt_fingerprint": proc.prompt_fingerprint,
        "mcp_fingerprint": proc.mcp_fingerprint,
        "cli_fingerprint": proc.cli_fingerprint,
        "agy_version": proc.agy_version,
    }
    if proc.login_pin:
        out.update({key: str(proc.login_pin[key]) for key in _LOGIN_KEYS if key in proc.login_pin})
    if getattr(proc, "login_override", None):
        out[_OVERRIDE_KEY] = dict(proc.login_override)
    if getattr(proc, "history_restricted", False):
        out[_HISTORY_CROSSED_KEY] = True
    return out


def _live_binding_for_parent(
    parent_session_id: str,
    *,
    parent: Any,
    home: str,
) -> dict | None:
    """Return the exact parent agent's live ACP binding within ``home``."""
    with _GUARD:
        cand = _PROCS.get((home, parent_session_id))
        binding: dict[str, Any] | None = None
        if (
            cand is not None
            and cand.agent_ref is parent
            and cand.hermes_session_id == parent_session_id
            and bool(cand.acp_session_id)
            and not cand.stale
            and not cand.reaped
            and _alive(cand)
        ):
            binding = _proc_binding_dict(cand)
        else:
            for detached in _DETACHED_BY_KEY.get((home, parent_session_id), ()):
                if (
                    detached.agent_ref is parent
                    and detached.hermes_session_id == parent_session_id
                    and bool(detached.acp_session_id)
                    and not detached.stale
                    and not detached.reaped
                    and _alive(detached)
                ):
                    binding = _proc_binding_dict(detached)
                    break
    if isinstance(binding, dict):
        try:
            stored = _read_binding(parent)
        except Exception:
            stored = None
        if _history_restricted(stored) and not _history_restricted(binding):
            binding = dict(binding)
            binding[_HISTORY_CROSSED_KEY] = True
    return binding


def _live_binding(parent_session_id: str) -> dict | None:
    home = os.path.realpath(str(get_hermes_home()))
    with _GUARD:
        items = list(_PROCS.items())
    for key, proc in items:
        if key[0] != home:
            continue
        if proc.hermes_session_id != parent_session_id or not proc.acp_session_id:
            continue
        if proc.stale or proc.reaped or not _alive(proc):
            continue
        return _proc_binding_dict(proc)
    return None


def list_commands(agent: Any) -> list[dict[str, Any]]:
    """Sanitized Antigravity commands, excluding Hermes-owned slash commands."""
    proc = _lookup(agent)
    raw = list(getattr(proc, "available_commands", []) or []) if proc is not None else []
    visible: list[dict[str, Any]] = []
    for command in _sanitize_commands(raw, extra_secrets=_attachment_extra_secrets(proc)):
        name = str(command.get("name") or "").strip().lstrip("/").lower()
        if not name or name in _HERMES_OWNED_COMMANDS:
            continue
        visible.append(command)
    return visible


def get_session_tier(agent: Any) -> dict[str, str] | None:
    """Read-only tier diagnostic for the live session, or ``None``."""
    proc = _lookup(agent)
    tier = getattr(proc, "tier", None) if proc is not None else None
    if not isinstance(tier, dict):
        return None
    name = tier.get("name")
    ident = tier.get("id")
    if not isinstance(name, str) or not isinstance(ident, str) or not name or not ident:
        return None
    return {"name": name, "id": ident}


def _sanitize_commands(
    commands: Any,
    extra_secrets: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    if not isinstance(commands, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for command in commands:
        if not isinstance(command, dict):
            continue
        raw_name = command.get("name")
        if not isinstance(raw_name, str):
            continue
        raw_description = command.get("description")
        raw_text = raw_description if isinstance(raw_description, str) else ""
        try:
            scrubbed_name = _scrub_outbound_text(raw_name, extra_secrets=extra_secrets)
            scrubbed_text = _scrub_outbound_text(raw_text, extra_secrets=extra_secrets)
        except Exception:
            logger.debug("command scrub failed", exc_info=True)
            continue
        name = " ".join(scrubbed_name.replace("/", " ").split()).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        text = " ".join(scrubbed_text.split())
        cleaned.append({"name": name[:80], "description": text[:240]})
    return cleaned


_IDLE_UNBOUND_CAP = 128


class _OrderedIdleDelivery:
    """One FIFO for startup and later idle updates, kept for the Proc's life.

    Every update is appended under ``self._lock`` in arrival order. Applying
    an update takes ``self._apply_lock`` and never holds ``self._lock`` or
    ``client._lock``. ``bind_and_drain`` publishes the Proc and drains from
    the head, so a live update that lands in the handoff window is applied
    after older buffered updates and cannot be overwritten by them.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._apply_lock = threading.Lock()
        self._buffer: deque[Any] = deque()
        self._proc: Proc | None = None
        # Tests pause here after bind and before drain. Production leaves it unset.
        self._after_bind: Any = None

    def buffer_update_seq(self, payload: Any, rx_seq: int | None) -> None:
        """Append one sequenced update. Does not apply it. Safe under ``client._lock``."""
        with self._lock:
            if self._proc is None and len(self._buffer) >= _IDLE_UNBOUND_CAP:
                self._buffer.popleft()
            self._buffer.append((rx_seq, payload))

    def buffer_update(self, payload: Any) -> None:
        """Append one update. Does not apply it. Safe under ``client._lock``."""
        self.buffer_update_seq(payload, None)

    def on_permission(self, req_id: Any, params: Any = None) -> None:
        """Cancel an idle permission off the read loop via the reply worker."""
        del params
        enqueue = getattr(self._client, "_enqueue_reader_reply", None)
        if not callable(enqueue):
            logger.debug("idle permission was not cancelled")
            return
        enqueue(("cancel_permission", req_id))

    def __call__(self, kind: str, payload: Any) -> None:
        if kind == "permission":
            # The read loop calls ``on_permission`` with the JSON-RPC id.
            # Do not guess that id from tool-call params, and do not block.
            return
        if kind != "update":
            return
        self.buffer_update(payload)
        self.drain()

    def bind(self, proc: Proc) -> None:
        with self._lock:
            self._proc = proc

    def bind_and_drain(self, proc: Proc) -> None:
        with self._lock:
            self._proc = proc
            hook = self._after_bind
        if callable(hook):
            hook(proc)
        self._drain(proc)

    def drain(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is None:
            return
        self._drain(proc)

    def _drain(self, proc: Proc) -> None:
        with self._apply_lock:
            while True:
                with self._lock:
                    if not self._buffer:
                        return
                    entry = self._buffer.popleft()
                if isinstance(entry, tuple) and len(entry) == 2 and (
                    entry[0] is None or (isinstance(entry[0], int) and not isinstance(entry[0], bool))
                ):
                    rx_seq, payload = entry
                else:
                    rx_seq, payload = None, entry
                try:
                    if rx_seq is None:
                        _replay_startup_update(proc, payload)
                    else:
                        _replay_startup_update(proc, payload, rx_seq=rx_seq)
                except Exception:
                    logger.debug("idle update apply failed", exc_info=True)


def _replay_startup_update(proc: Proc, payload: Any, *, rx_seq: int | None = None) -> None:
    _note_update(proc, payload)
    _apply_live_update(proc, payload, rx_seq=rx_seq)


def _arm_idle(proc: Proc) -> None:
    client = proc.client
    if client is None:
        return
    delivery = getattr(proc, "idle_delivery", None)
    bind = getattr(delivery, "bind_and_drain", None) if delivery is not None else None
    if callable(bind):
        try:
            bind(proc)
        except Exception:
            logger.debug("idle delivery bind failed", exc_info=True)
    else:
        setter = getattr(client, "set_idle_handler", None)
        if callable(setter):
            setter(lambda kind, payload, proc=proc: _on_idle_event(proc, kind, payload))
    previous = None
    try:
        previous = client.register_queue(None)
    except Exception:
        logger.debug("detaching the idle queue failed", exc_info=True)
    if previous is not None:
        _pull_warnings(proc, previous)


def _drain_idle_delivery(proc: Proc) -> None:
    """Apply idle updates already buffered before this turn's queue is drained."""
    delivery = getattr(proc, "idle_delivery", None)
    drain = getattr(delivery, "drain", None) if delivery is not None else None
    if not callable(drain):
        return
    try:
        drain()
    except Exception:
        logger.debug("draining idle updates before the turn failed", exc_info=True)


def _on_idle_event(proc: Proc, kind: str, payload: Any) -> None:
    if kind == "update":
        _apply_live_update(proc, payload)
        return
    if kind == "permission":
        logger.debug("cancelled an idle Antigravity permission request")


def _mark_mode_unsafe_locked(proc: Proc, *, rx_seq: int | None = None) -> None:
    """Caller must hold ``_GUARD``."""
    proc.mode_unsafe_epoch += 1
    if rx_seq is not None:
        if rx_seq > proc.mode_unsafe_seq:
            proc.mode_unsafe_seq = rx_seq
    else:
        proc.mode_unseq_unsafe_epoch += 1


def _note_mode_unsafe(proc: Proc, *, rx_seq: int | None = None) -> None:
    with _GUARD:
        _mark_mode_unsafe_locked(proc, rx_seq=rx_seq)


def _drain_turn_queue_updates(proc: Proc, turn_queue: queue.Queue) -> None:
    """Replay already-queued ``update`` events without reordering other events."""
    pending: list[Any] = []
    while True:
        try:
            event = turn_queue.get_nowait()
        except queue.Empty:
            break
        if isinstance(event, tuple) and event and event[0] == "update":
            payload = event[1] if len(event) > 1 else {}
            try:
                _replay_startup_update(proc, payload)
            except Exception:
                logger.debug("queued update apply failed", exc_info=True)
        else:
            pending.append(event)
    if pending:
        with turn_queue.mutex:
            for event in reversed(pending):
                turn_queue.queue.appendleft(event)
            turn_queue.not_empty.notify_all()


def _apply_live_update(proc: Proc, params: Any, *, rx_seq: int | None = None) -> None:
    _touch_activity(proc)
    if not isinstance(params, dict):
        return
    nested = params.get("update")
    update = nested if isinstance(nested, dict) else params
    kind = update.get("sessionUpdate")
    if kind == "available_commands_update":
        proc.available_commands = _sanitize_commands(
            update.get("availableCommands"),
            extra_secrets=_attachment_extra_secrets(proc),
        )
    elif kind in {"config_option_update", "session_info_update", "usage_update", "current_mode_update"}:
        if kind == "config_option_update":
            _capture_session_config(proc, update, rx_seq=rx_seq)
        if kind == "current_mode_update" and "currentModeId" in update:
            mode = update.get("currentModeId")
            with _GUARD:
                mode_stale = rx_seq is not None and rx_seq < proc.mode_state_seq
                if not mode_stale:
                    if isinstance(mode, str):
                        normalized = mode.strip().lower()
                        proc.reported_mode = normalized
                        proc.applied_mode = normalized if normalized in ACP_MODES else None
                        if rx_seq is not None and rx_seq > proc.mode_state_seq:
                            proc.mode_state_seq = rx_seq
                        if normalized not in ACP_MODES:
                            _mark_mode_unsafe_locked(proc, rx_seq=rx_seq)
                    else:
                        proc.reported_mode = ""
                        proc.applied_mode = None
                        if rx_seq is not None and rx_seq > proc.mode_state_seq:
                            proc.mode_state_seq = rx_seq
                        _mark_mode_unsafe_locked(proc, rx_seq=rx_seq)
        if kind == "usage_update":
            used = update.get("used")
            size = update.get("size")
            if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
                proc.last_context_used = used
            if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                proc.last_context_window = size
        if kind == "session_info_update":
            title = update.get("title")
            if isinstance(title, str) and title.strip():
                proc.last_title = " ".join(title.split())[:120]
    elif kind is None and ("configOptions" in update or "modes" in update or "models" in update):
        _capture_session_config(proc, update, rx_seq=rx_seq)


def _on_ephemeral_idle(proc: Proc, kind: str, payload: Any) -> None:
    """Idle path for a short-lived child. Permissions are cancelled by the client."""
    if kind == "permission":
        logger.debug("cancelled an ephemeral startup permission request")
        return
    if kind == "update":
        _note_update(proc, payload)
        _apply_live_update(proc, payload)


def _establish_safe_mode(agent: Any, proc: Proc) -> bool:
    """Return True only when a safe mode is already reported or a setter ack is acceptable.

    ``True`` requires ``proc.reported_mode in ACP_MODES`` or a mode-setting RPC
    whose acknowledgement is not an unsafe or non-string mode. Cold compaction
    must not send ``/compact`` when this returns ``False``.
    """
    safe_mode = resolve_acp_mode(agent)
    if safe_mode not in ACP_MODES:
        safe_mode = "default"
    with _GUARD:
        unsafe_epoch = proc.mode_unsafe_epoch
        unseq_before = proc.mode_unseq_unsafe_epoch
        verified_epoch = proc.mode_safe_verified_epoch
        unseq_verified = proc.mode_unseq_safe_epoch
        if (
            unsafe_epoch == verified_epoch
            and unseq_before == unseq_verified
            and proc.reported_mode == safe_mode
            and proc.reported_mode in ACP_MODES
        ):
            proc.applied_mode = safe_mode
            return True
        if proc.reported_mode not in ACP_MODES:
            proc.applied_mode = None
    if _set_config_option(proc, "mode", safe_mode):
        _drain_idle_delivery(proc)
        with _GUARD:
            if proc.reported_mode not in ACP_MODES:
                return False
            if proc.mode_unseq_unsafe_epoch != unseq_before:
                return False
            if proc.mode_unsafe_epoch != unsafe_epoch:
                # Permit an older in-flight unsafe update only when a strictly
                # newer confirmed safe mode reply superseded it (N4).
                if not (
                    proc.last_confirmed_mode_seq > proc.mode_unsafe_seq
                    and proc.last_confirmed_mode_seq > 0
                ):
                    return False
            proc.mode_safe_verified_epoch = proc.mode_unsafe_epoch
            proc.mode_unseq_safe_epoch = proc.mode_unseq_unsafe_epoch
            proc.applied_mode = proc.reported_mode
            return True
    return False


def _cancel_ephemeral_permission(client: Any, req_id: Any, deadline: float) -> None:
    """Fail closed. Compaction and startup must not run host tools."""
    try:
        _send_permission_result_bounded(
            client,
            req_id,
            dict(_CANCELLED_PERMISSION),
            write_timeout=1.0,
            deadline=deadline,
        )
    except Exception:
        logger.debug("ephemeral permission cancel failed", exc_info=True)


def _ephemeral_prompt(
    proc: Proc,
    prompt_text: str,
    *,
    timeout: float,
    agent: Any = None,
) -> dict[str, Any]:
    client = proc.client
    if client is None or not proc.acp_session_id:
        raise _agy_exited(proc, where="ephemeral_prompt")
    side: queue.Queue = queue.Queue()
    previous = client.register_queue(side)
    if previous is not None:
        _pull_warnings(proc, previous)
    deadline = time.monotonic() + max(float(timeout), 0.0)
    msg_id = None
    try:
        write_budget = max(0.0, min(float(timeout), deadline - time.monotonic()))
        msg_id = client.send_request(
            "session/prompt",
            {"sessionId": proc.acp_session_id, "prompt": _prompt_blocks(prompt_text)},
            write_timeout=write_budget,
            deadline=deadline,
        )
        return _drain_ephemeral_prompt(
            proc, client, side, msg_id, deadline, agent=agent
        )
    finally:
        try:
            client.register_queue(None)
        except Exception:
            logger.debug("detaching ephemeral prompt queue failed", exc_info=True)
        if msg_id is not None:
            discard = getattr(client, "discard_turn_ids", None)
            if callable(discard):
                try:
                    discard((msg_id,))
                except Exception:
                    logger.debug("discarding ephemeral prompt id failed", exc_info=True)


def _drain_ephemeral_prompt(
    proc: Proc,
    client: Any,
    side: queue.Queue,
    msg_id: Any,
    deadline: float,
    *,
    agent: Any = None,
) -> dict[str, Any]:
    """Drain prompt events and answer permissions before the prompt can stall."""
    del agent  # compaction never executes host tools, even when an agent exists
    context_used = None
    context_window = None
    reply_parts: list[str] = []
    result: Any = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("session/prompt")
        try:
            event = side.get(timeout=min(remaining, 0.25))
        except queue.Empty:
            continue
        if not event:
            continue
        kind = event[0]
        if kind == "permission":
            req_id = event[1] if len(event) > 1 else None
            _cancel_ephemeral_permission(client, req_id, deadline)
            continue
        if kind == "update":
            params = event[1] if len(event) > 1 else {}
            _apply_live_update(proc, params)
            nested = params.get("update") if isinstance(params, dict) else None
            update = nested if isinstance(nested, dict) else params
            if not isinstance(update, dict):
                continue
            if update.get("sessionUpdate") == "usage_update":
                used = update.get("used")
                size = update.get("size")
                if isinstance(used, int) and not isinstance(used, bool):
                    context_used = used
                if isinstance(size, int) and not isinstance(size, bool):
                    context_window = size
            elif update.get("sessionUpdate") == "agent_message_chunk":
                content = update.get("content")
                text = content.get("text") if isinstance(content, dict) else content
                if isinstance(text, str):
                    reply_parts.append(text)
            continue
        if kind == "done":
            event_id = event[2] if len(event) > 2 else None
            if event_id is not None and event_id != msg_id:
                continue
            result = event[1] if len(event) > 1 else {}
            break
        if kind == "error":
            event_id = event[2] if len(event) > 2 else None
            if event_id is not None and event_id != msg_id:
                continue
            exc = event[1] if len(event) > 1 else TimeoutError("session/prompt")
            if isinstance(exc, BaseException):
                raise exc
            raise TimeoutError("session/prompt")
        if kind == "eof":
            exc = event[1] if len(event) > 1 else EOFError("agy stdout closed")
            if isinstance(exc, BaseException):
                raise exc
            raise EOFError("agy stdout closed")
    if not isinstance(result, dict):
        result = {}
    stop_reason = result.get("stopReason") or result.get("stop_reason") or ""
    if not isinstance(stop_reason, str):
        stop_reason = str(stop_reason)
    accepted_stop = _accepted_stop_reason(stop_reason, _attachment_secret_tuple(proc))
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else None
    reply = _scrub_outbound_text("".join(reply_parts), _attachment_secret_tuple(proc))
    return {
        "final_response": reply,
        "stop_reason": accepted_stop,
        "usage": usage,
        "context_used": context_used if context_used is not None else proc.last_context_used,
        "context_window": context_window if context_window is not None else proc.last_context_window,
        "interrupted": stop_reason == "cancelled",
    }


@contextmanager
def _ephemeral_proc(cwd: str, login: _ResolvedLogin | None = None):
    """Spawn a short-lived ``agy acp`` child and always reap it."""
    popen = None
    client = None
    proc: Proc | None = None
    if login is None:
        login = _legacy_resolved_login("")
    try:
        popen = _spawn(None, [], login_args=login.acp_args)
        client = AcpClient(popen.stdin, popen.stdout, version=_CLIENT_VERSION)
        warn_queue: queue.Queue = queue.Queue()
        proc = Proc(
            popen=popen,
            client=client,
            cwd=cwd,
            dirs_fingerprint="",
            warn_queue=warn_queue,
            cli_fingerprint=resolve_cli_spawn_options().fingerprint(),
            scope_unit=getattr(popen, "_hermes_agy_scope_unit", None),
            login=login.raw,
            login_id=login.id,
            login_root_id=login.root_id,
            login_label=login.label,
            login_model=login.model,
        )
        setter = getattr(client, "set_idle_handler", None)
        if callable(setter):
            setter(lambda kind, payload, bound=proc: _on_ephemeral_idle(bound, kind, payload))
        # Idle mode, not the warning queue: a permission during resume/load/fork
        # is cancelled by the non-blocking idle path instead of sitting unread.
        client.register_queue(None)
        _start_stderr(proc)
        yield proc
    finally:
        if proc is not None:
            with _GUARD:
                if not proc.reaped:
                    proc.reaped = True
                    _DETACHED_PROCS.add(proc)
            try:
                _reap_proc(None, proc, claimed=True)
            except Exception:
                logger.debug("reaping ephemeral agy process failed", exc_info=True)
        else:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logger.debug("closing partial ephemeral client failed", exc_info=True)
            if popen is not None:
                _terminate_group(popen)
                ephemeral_scope = getattr(popen, "_hermes_agy_scope_unit", None)
                if ephemeral_scope:
                    try:
                        stop_scope_unit(ephemeral_scope, no_block=True)
                    except Exception:
                        logger.debug("stopping partial ephemeral scope failed", exc_info=True)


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


def _viewer_session_key(session_id: Any) -> str:
    if isinstance(session_id, str):
        return session_id.strip()
    return ""


def _bump_viewer_epoch_locked(sid: str) -> None:
    # Pop then insert so iteration order is recency. Eviction drops the oldest
    # inactive epoch-only sessions from the front.
    current = _VIEWER_PROMPT_EPOCH.pop(sid, 0)
    _VIEWER_PROMPT_EPOCH[sid] = current + 1
    _evict_inactive_viewer_epochs_locked()


def _viewer_session_open_locked(sid: str) -> bool:
    if _VIEWER_PROMPTS.get(sid):
        return True
    return _VIEWER_PROMPT_OVERFLOW.get(sid, 0) > 0


def _forget_viewer_session_locked(sid: str) -> None:
    _VIEWER_PROMPTS.pop(sid, None)
    _VIEWER_PROMPT_OVERFLOW.pop(sid, None)
    _VIEWER_PROMPT_EPOCH.pop(sid, None)


def _release_empty_viewer_session_locked(sid: str) -> None:
    """Drop a session's prompt bucket only after every id has settled.

    The epoch stays so an in-flight drain can still see a between-poll settle.
    ``_evict_inactive_viewer_epochs_locked`` bounds those leftover entries.
    """
    overflow = _VIEWER_PROMPT_OVERFLOW.get(sid, 0)
    if overflow > 0:
        if sid not in _VIEWER_PROMPTS:
            _VIEWER_PROMPTS[sid] = {}
        return
    bucket = _VIEWER_PROMPTS.get(sid)
    if bucket:
        return
    _VIEWER_PROMPTS.pop(sid, None)


def _protected_viewer_sids_locked() -> set[str]:
    protected = {sid for sid, count in _ACTIVE_DRAIN_SESSIONS.items() if count > 0 and sid}
    for key, proc in _PROCS.items():
        sid = key[1] if len(key) > 1 else ""
        if isinstance(sid, str) and sid:
            protected.add(sid)
        proc_sid = getattr(proc, "hermes_session_id", None)
        if isinstance(proc_sid, str) and proc_sid.strip():
            protected.add(proc_sid.strip())
    return protected


def _evict_inactive_viewer_sessions_locked() -> None:
    """Drop oldest settled inactive sessions once a map exceeds the cap.

    Must be called with ``_GUARD`` held. An open tracked or overflow prompt, an
    in-flight drain, or a live child is never evicted and may exceed
    ``_MAX_VIEWER_SESSIONS``. Only settled inactive epochs — not draining, not
    in ``_PROCS``, and with zero open tracked or overflow prompts — are eligible.
    """
    _evict_inactive_viewer_epochs_locked()
    if len(_VIEWER_PROMPTS) < _MAX_VIEWER_SESSIONS:
        return
    retained = _epoch_retained_sids_locked()
    while len(_VIEWER_PROMPTS) >= _MAX_VIEWER_SESSIONS:
        victim = next((sid for sid in _VIEWER_PROMPTS if sid not in retained), None)
        if victim is None:
            return
        _forget_viewer_session_locked(victim)


def _epoch_retained_sids_locked() -> set[str]:
    """Sessions whose epoch must survive cap eviction.

    Must be called with ``_GUARD`` held. Keeps in-flight drains, live children,
    and sessions that still have an open prompt.
    """
    retained = _protected_viewer_sids_locked()
    for sid, bucket in _VIEWER_PROMPTS.items():
        if bucket:
            retained.add(sid)
    for sid, count in _VIEWER_PROMPT_OVERFLOW.items():
        if count > 0 and sid:
            retained.add(sid)
    return retained


def _evict_inactive_viewer_epochs_locked() -> None:
    """Drop oldest inactive epoch-only sessions once the map exceeds the cap.

    Must be called with ``_GUARD`` held. Never evicts a session in
    ``_ACTIVE_DRAIN_SESSIONS``, a live ``_PROCS`` child, or a session that still
    has an open prompt. If every epoch is retained, the map may exceed
    ``_MAX_VIEWER_SESSIONS``.
    """
    if len(_VIEWER_PROMPT_EPOCH) <= _MAX_VIEWER_SESSIONS:
        return
    retained = _epoch_retained_sids_locked()
    while len(_VIEWER_PROMPT_EPOCH) > _MAX_VIEWER_SESSIONS:
        victim = next(
            (sid for sid in _VIEWER_PROMPT_EPOCH if sid not in retained),
            None,
        )
        if victim is None:
            return
        _VIEWER_PROMPT_EPOCH.pop(victim, None)


def _pop_proc_locked(key: tuple[str, str], expected: Proc | None = None) -> Proc | None:
    """Pop one ``_PROCS`` entry and evict epochs that lost their last child.

    Must be called with ``_GUARD`` held. This only mutates in-memory maps:
    ``_GUARD`` stays a leaf lock. When ``expected`` is set, a different mapped
    child is left in place and no eviction runs.
    """
    current = _PROCS.get(key)
    if current is None:
        return None
    if expected is not None and current is not expected:
        return None
    _PROCS.pop(key, None)
    _evict_inactive_viewer_epochs_locked()
    return current


def _enter_active_drain(session_id: str) -> int:
    """Reference-count one in-flight ``_drain_turn`` for ``session_id``.

    Returns the generation ``_leave_active_drain`` must present. ``close_all``
    bumps that generation so a late leave cannot clear a newer drain.
    """
    if not session_id:
        return -1
    with _GUARD:
        _ACTIVE_DRAIN_SESSIONS[session_id] = _ACTIVE_DRAIN_SESSIONS.get(session_id, 0) + 1
        return _ACTIVE_DRAIN_GEN


def _leave_active_drain(session_id: str, generation: int) -> None:
    if not session_id or generation < 0:
        return
    with _GUARD:
        if generation != _ACTIVE_DRAIN_GEN:
            return
        count = _ACTIVE_DRAIN_SESSIONS.get(session_id, 0) - 1
        if count <= 0:
            _ACTIVE_DRAIN_SESSIONS.pop(session_id, None)
            _evict_inactive_viewer_epochs_locked()
        else:
            _ACTIVE_DRAIN_SESSIONS[session_id] = count


def _reset_active_drains() -> None:
    global _ACTIVE_DRAIN_GEN
    with _GUARD:
        _ACTIVE_DRAIN_GEN += 1
        _ACTIVE_DRAIN_SESSIONS.clear()


def viewer_prompt_state(session_id: str) -> tuple[bool, int]:
    """Return ``(is_open, epoch)`` for one Hermes session, under ``_GUARD``."""
    sid = _viewer_session_key(session_id)
    if not sid:
        return False, 0
    with _GUARD:
        return _viewer_session_open_locked(sid), _VIEWER_PROMPT_EPOCH.get(sid, 0)


def note_viewer_prompt_opened(session_id: str, prompt_id: str, kind: str | None = None) -> None:
    """Record one open viewer prompt so its session's idle timeout can pause.

    Unknown or blank ids are ignored. Re-opening a tracked id is idempotent.
    Past the per-session id cap, further distinct ids increment an overflow
    count and stay open until each one settles or the session is cleared.
    New sessions evict only settled inactive epochs. An open prompt, an
    in-flight drain, or a live child is kept and may exceed the session cap.
    """
    sid = _viewer_session_key(session_id)
    if not sid or not isinstance(prompt_id, str) or not prompt_id:
        return
    stored_kind = kind if isinstance(kind, str) else None
    with _GUARD:
        if sid not in _VIEWER_PROMPTS:
            _evict_inactive_viewer_sessions_locked()
        bucket = _VIEWER_PROMPTS.setdefault(sid, {})
        if prompt_id in bucket:
            bucket[prompt_id] = stored_kind
            return
        if len(bucket) >= _MAX_VIEWER_PROMPTS:
            _VIEWER_PROMPT_OVERFLOW[sid] = _VIEWER_PROMPT_OVERFLOW.get(sid, 0) + 1
            _bump_viewer_epoch_locked(sid)
            return
        bucket[prompt_id] = stored_kind
        _bump_viewer_epoch_locked(sid)


def note_viewer_prompt_settled(session_id: str, prompt_id: str) -> None:
    """Drop one open viewer prompt.

    An unknown id decrements that session's overflow count when one is
    outstanding. Settling an unknown id with no overflow is a no-op.
    """
    sid = _viewer_session_key(session_id)
    if not sid or not isinstance(prompt_id, str) or not prompt_id:
        return
    with _GUARD:
        bucket = _VIEWER_PROMPTS.get(sid)
        if bucket is not None and prompt_id in bucket:
            bucket.pop(prompt_id, None)
            _bump_viewer_epoch_locked(sid)
            _release_empty_viewer_session_locked(sid)
            return
        overflow = _VIEWER_PROMPT_OVERFLOW.get(sid, 0)
        if overflow <= 0:
            return
        overflow -= 1
        if overflow > 0:
            _VIEWER_PROMPT_OVERFLOW[sid] = overflow
        else:
            _VIEWER_PROMPT_OVERFLOW.pop(sid, None)
        _bump_viewer_epoch_locked(sid)
        _release_empty_viewer_session_locked(sid)


def has_open_viewer_prompt(session_id: str) -> bool:
    """True when this Hermes session still has an unanswered viewer prompt."""
    open_now, _epoch = viewer_prompt_state(session_id)
    return open_now


def clear_viewer_prompts(session_id: str | None = None) -> None:
    """Drop tracked viewer prompts for one session, or every session."""
    with _GUARD:
        if session_id is None:
            _VIEWER_PROMPTS.clear()
            _VIEWER_PROMPT_OVERFLOW.clear()
            _VIEWER_PROMPT_EPOCH.clear()
            return
        sid = _viewer_session_key(session_id)
        if sid:
            _forget_viewer_session_locked(sid)


def close_all(*, defer_active: bool = False) -> None:
    """Reap mapped children. Safe to call more than once, including at exit.

    When ``defer_active`` is true (plugin unload during hot-reload), idle
    children are popped from the registry immediately and handed to a single
    background daemon reaper so the caller never blocks on session locks, ACP
    close RPCs, or process waits; children with an active turn or startup in
    progress are marked to retire on idle and stay reachable for cancellation.
    When false (default, used at process exit), every mapped and detached child
    is force-reaped synchronously and any already-running reaps are awaited.
    Tracked viewer prompts are cleared on every call so an unload or process
    exit cannot leave an idle pause behind.
    """
    clear_viewer_prompts()
    _reset_active_drains()
    _stop_idle_reaper()
    global _UNLOAD_EPOCH
    if defer_active:
        idle_to_reap: list[tuple[tuple[str, str], Proc]] = []
        with _GUARD:
            _UNLOAD_EPOCH += 1
            for key, proc in list(_PROCS.items()):
                if _ACTIVE_KEYS.get(key, 0) > 0 or proc.active_turns > 0 or proc.starting:
                    proc.retire_on_idle = True
                else:
                    _pop_proc_locked(key)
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
            _pop_proc_locked(key)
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
    *,
    cli_fp: str = "",
    cli_argv: list[str] | None = None,
    review_tools: frozenset[str] | None = None,
    parent_binding: dict[str, Any] | None = None,
    login: "_ResolvedLogin | None" = None,
    restrict_history: bool = False,
) -> EnsureResult:
    att: Any = None
    popen: Any = None
    proc: Proc | None = None
    published = False
    is_review = review_tools is not None
    if login is None:
        login = _legacy_resolved_login(_login_base_model(model_id))
    try:
        _persist_login_assignment(agent, login, restrict_history=restrict_history)
        with _GUARD:
            start_epoch = _UNLOAD_EPOCH
        if is_review:
            att = attachment(
                agent,
                add_dirs=extra_dirs,
                background_review=True,
            )
            if bool(att.get("degraded")) or not bool(att.get("listener_acquired")):
                raise AgyAcpError(
                    "background review requires an active delegated MCP listener"
                )
        else:
            att = attachment(agent, add_dirs=extra_dirs, forwarded_mcp=forwarded)
        system_prompt = compose_system_prompt(
            agent,
            extra_secrets=attachment_secrets(att),
            include_tool_guidance=False if is_review else _should_include_tool_guidance(att),
        )
        prompt_fp = prompt_fingerprint(system_prompt)
        mcp_fp = str(att.get("mcp_fingerprint") or "")
        popen = _spawn(
            agy_bin,
            att.get("add_dirs_argv") or [],
            cli_argv=cli_argv,
            login_args=login.acp_args,
        )
        client = AcpClient(popen.stdin, popen.stdout, version=_CLIENT_VERSION)
        startup = _OrderedIdleDelivery(client)
        client.set_idle_handler(startup)
        client.register_queue(None)
        warn_queue: queue.Queue = queue.Queue()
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
            cli_fingerprint=cli_fp,
            idle_delivery=startup,
            scope_unit=getattr(popen, "_hermes_agy_scope_unit", None),
            review_tools=review_tools,
            login=login.raw,
            login_id=login.id,
            login_root_id=login.root_id,
            login_label=login.label,
            login_model=login.model,
            login_pin=dict(login.pin) if login.pin is not None else None,
            login_override=dict(login.override) if login.override is not None else None,
            login_source=login.source,
            history_restricted=bool(restrict_history),
        )
        if is_review and not _has_atomic_review_handoff(client):
            raise AgyAcpError(
                "background review requires selectable non-blocking stdio pipes"
            )
        # Visible to cancel() before initialize/resume/load/new/set_model block.
        _procs_put(key, proc, start_epoch=start_epoch)
        _start_idle_reaper_if_needed()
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
            review_mode=is_review,
            parent_binding=parent_binding,
        )
        _select_model(agent, proc, model_id, strict_effort=is_review)
        if is_review:
            if not _establish_safe_mode(agent, proc):
                raise AgyAcpError("background review requires a safe ACP mode")
            _drain_idle_delivery(proc)
            expected_family, expected_effort = _review_expected_model_effort(
                agent, proc, model_id
            )
            with _GUARD:
                proc.review_expected_model = (expected_family, expected_effort)
            _verify_review_ready(proc)
        else:
            _apply_session_mode(agent, proc)
            _arm_idle(proc)
        _raise_if_startup_cancelled(proc)
        was_reaped = False
        with _GUARD:
            if proc.reaped:
                was_reaped = True
            else:
                proc.starting = False
                proc.last_activity_monotonic = time.monotonic()
                _pin_proc_to_active_turn_locked(key, proc)
        if was_reaped:
            raise _agy_exited(proc, where="startup")
        return EnsureResult(proc, is_new)
    except Exception:
        should_reap = False
        if proc is not None:
            with _GUARD:
                if published:
                    _pop_proc_locked(key, proc)
                _discard_detached_by_key_locked(key, proc)
                if not proc.reaped:
                    proc.reaped = True
                    _DETACHED_PROCS.add(proc)
                    should_reap = True
        if should_reap and proc is not None:
            if (
                is_review
                and proc.acp_session_id
                and not proc.stale
                and proc.client is not None
                and _alive(proc)
            ):
                # Post-fork startup failed before proc.starting cleared; send
                # best-effort session/close for the distinct forked ID.
                try:
                    proc.client.request(
                        "session/close",
                        {"sessionId": proc.acp_session_id},
                        SESSION_CLOSE_TIMEOUT,
                    )
                except Exception:
                    logger.debug("post-fork startup session/close failed", exc_info=True)
                proc.acp_session_id = ""
            _reap_proc(agent, proc, claimed=True)
        elif proc is None:
            if popen is not None:
                _terminate_group(popen)
                for pipe_name in ("stdin", "stdout", "stderr"):
                    stream = getattr(popen, pipe_name, None)
                    close = getattr(stream, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            logger.debug("closing %s after startup failure failed", pipe_name, exc_info=True)
                scope_unit = getattr(popen, "_hermes_agy_scope_unit", None)
                if scope_unit:
                    try:
                        stop_scope_unit(scope_unit, no_block=True)
                    except Exception:
                        logger.debug("stopping agy systemd scope failed", exc_info=True)
            if att is not None:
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
    proc.supports_fork = _fork_supported(result)
    proc.tier_supported = _tier_advertised(capabilities)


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


def _tier_advertised(capabilities: Any) -> bool:
    """True only when initialize advertises ``_meta.antigravity.tier``."""
    meta = capabilities.get("_meta") if isinstance(capabilities, dict) else None
    antigravity = meta.get("antigravity") if isinstance(meta, dict) else None
    return isinstance(antigravity, dict) and antigravity.get("tier") is True


def _open_review_fork_session(
    agent: Any,
    proc: Proc,
    cwd: str,
    extra_dirs: list[str],
    system_prompt: str,
    mcp_servers: list,
    *,
    parent_binding: dict[str, Any] | None = None,
) -> bool:
    """Open an isolated native ``session/fork`` for a validated background review."""
    if proc.supports_fork is not True:
        raise AgyAcpError("Antigravity ACP server does not advertise session/fork")
    binding = parent_binding
    if binding is None:
        parent = getattr(agent, "_delegated_review_parent", None)
        parent_sid = getattr(parent, "session_id", None) if parent is not None else None
        if not isinstance(parent_sid, str) or not parent_sid.strip():
            raise AgyAcpError("background review parent session binding is unavailable")
        home = os.path.realpath(str(get_hermes_home()))
        binding = _live_binding_for_parent(parent_sid, parent=parent, home=home)
        if binding is None:
            binding = _read_named_binding(parent_sid, agent=parent)
    parent_acp_id = _binding_acp_id(binding)
    if not parent_acp_id:
        raise AgyAcpError("background review parent ACP binding is unavailable")
    trusted, parent_id, parent_root = _binding_effective_identity(binding)
    if not trusted:
        raise LoginUnavailable(
            "unknown", message="Background review parent login binding is unreadable.",
        )
    if str(getattr(proc, "login_id", "") or "").strip() != parent_id or str(
        getattr(proc, "login_root_id", "") or ""
    ).strip() != parent_root:
        raise LoginUnavailable(
            "unknown", login_id=str(getattr(proc, "login_id", "") or ""),
            message="Background review refused: review client login does not match parent root.",
        )
    model_base = _login_base_model(
        getattr(agent, "model", None) or getattr(proc, "login_model", None)
    )
    fresh_login = _resolve_login_for_turn(
        model_base=model_base,
        identity_binding=binding,
        session_id=_hermes_session_id(agent),
        locked_identity=True,
        agent=agent,
        warm_login=getattr(proc, "login_id", None),
    )
    _require_review_parent_identity(binding, fresh_login)
    params: dict[str, Any] = {
        "sessionId": parent_acp_id,
        "cwd": cwd,
        "mcpServers": mcp_servers,
    }
    if extra_dirs:
        params["additionalDirectories"] = list(extra_dirs)
    meta = _system_prompt_meta(proc, system_prompt)
    if meta is not None:
        params["_meta"] = meta
    with _GUARD:
        before_fork_unsafe = proc.mode_unsafe_epoch
    forked, forked_seq = _request_with_seq(proc, "session/fork", params, SESSION_NEW_TIMEOUT)
    _pull_warnings(proc, proc.warn_queue)
    forked_id = forked.get("sessionId") if isinstance(forked, dict) else None
    if (
        not isinstance(forked_id, str)
        or not forked_id.strip()
        or forked_id.strip() == parent_acp_id.strip()
    ):
        raise AgyAcpError("session/fork did not return a distinct session id")
    proc.acp_session_id = forked_id
    # Drain notifications emitted during session/fork in wire order before
    # folding the fork response snapshot, without letting a safe snapshot clear
    # an earlier unsafe, empty, or null mode notification without a reset.
    _arm_idle(proc)
    with _GUARD:
        saw_unsafe_update = proc.mode_unsafe_epoch != before_fork_unsafe
    _record_session_models(proc, forked, rx_seq=forked_seq)
    with _GUARD:
        if saw_unsafe_update and proc.reported_mode in ACP_MODES:
            proc.reported_mode = ""
            proc.applied_mode = None
    return False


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
    *,
    review_mode: bool = False,
    parent_binding: dict[str, Any] | None = None,
) -> bool:
    mcp_servers = _mcp_servers(att)
    if review_mode:
        return _open_review_fork_session(
            agent,
            proc,
            cwd,
            extra_dirs,
            system_prompt,
            mcp_servers,
            parent_binding=parent_binding,
        )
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
            _raise_dead(proc, where=method)
        return None
    except TimeoutError:
        if not _alive(proc):
            _raise_dead(proc, where=method)
        return None
    _pull_warnings(proc, proc.warn_queue)
    return result if isinstance(result, dict) else {}


def _record_session_models(proc: Proc, payload: Any, *, rx_seq: int | None = None) -> None:
    """Capture available model ids and per-family thought levels from ACP session state."""
    _capture_session_config(proc, payload, rx_seq=rx_seq)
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


def _capture_session_config_locked(
    proc: Proc,
    parsed: Any,
    tier: dict[str, str] | None,
    *,
    rx_seq: int | None = None,
) -> None:
    """Apply already-parsed config state atomically; caller must hold ``_GUARD``."""
    previous_family = str(
        getattr(proc, "reported_model_family", "") or getattr(proc, "current_family", "") or ""
    ).casefold()
    model_stale = rx_seq is not None and rx_seq < proc.model_state_seq
    thought_stale = rx_seq is not None and rx_seq < proc.thought_state_seq
    mode_stale = rx_seq is not None and rx_seq < proc.mode_state_seq
    if not model_stale and parsed.has_model and parsed.model_id:
        proc.reported_model_id = parsed.model_id
        if parsed.family:
            proc.current_family = parsed.family
            proc.reported_model_family = parsed.family.casefold()
        if rx_seq is not None and rx_seq > proc.model_state_seq:
            proc.model_state_seq = rx_seq
    new_family = str(
        getattr(proc, "reported_model_family", "") or getattr(proc, "current_family", "") or ""
    ).casefold()
    if not thought_stale:
        stale_family_payload = model_stale and (
            parsed.has_model
            or (bool(parsed.family) and parsed.family.casefold() != new_family)
        )
        if parsed.has_thought_levels and not model_stale:
            _bind_advertised_thought_levels(
                proc, parsed.thought_levels, parsed.family or new_family
            )
            if rx_seq is not None and rx_seq > proc.thought_state_seq:
                proc.thought_state_seq = rx_seq
        elif not model_stale and new_family and previous_family and new_family != previous_family:
            proc.advertised_thought_levels = ()
            proc.reported_thought_level = None
            if rx_seq is not None and rx_seq > proc.thought_state_seq:
                proc.thought_state_seq = rx_seq
        if parsed.has_thought and parsed.thought_level and not stale_family_payload:
            proc.reported_thought_level = parsed.thought_level
            proc.applied_thought_level = parsed.thought_level
            if rx_seq is not None and rx_seq > proc.thought_state_seq:
                proc.thought_state_seq = rx_seq
    if not mode_stale:
        if parsed.mode_unsafe or (parsed.mode_present and parsed.mode not in ACP_MODES):
            proc.reported_mode = parsed.raw_mode
            proc.applied_mode = None
            if rx_seq is not None and rx_seq > proc.mode_state_seq:
                proc.mode_state_seq = rx_seq
            _mark_mode_unsafe_locked(proc, rx_seq=rx_seq)
        elif parsed.has_mode and parsed.mode in ACP_MODES:
            proc.reported_mode = parsed.mode
            proc.applied_mode = parsed.mode
            if rx_seq is not None and rx_seq > proc.mode_state_seq:
                proc.mode_state_seq = rx_seq
    if tier is not None:
        proc.tier = tier


def _capture_session_config(proc: Proc, payload: Any, *, rx_seq: int | None = None) -> None:
    """Fold configOptions, modes, currentModelId, and tier into the live proc."""
    parsed = parse_session_config(payload)
    tier = _tier_from_payload(payload) if proc.tier_supported and isinstance(payload, dict) else None
    with _GUARD:
        _capture_session_config_locked(proc, parsed, tier, rx_seq=rx_seq)


def _bind_advertised_thought_levels(
    proc: Proc,
    levels: tuple[str, ...],
    family: str = "",
) -> None:
    """Remember thought levels only for the family that advertised them."""
    family_key = (family or proc.reported_model_family or proc.current_family or "").casefold()
    if family_key:
        proc.advertised_thought_levels_by_family[family_key] = tuple(levels)
    proc.advertised_thought_levels = tuple(levels)


def _note_applied_model_locked(
    proc: Proc,
    wire_model_id: str,
    parsed: Any,
    *,
    reply_seq: int | None = None,
) -> None:
    """Caller must hold ``_GUARD``."""
    model_stale = reply_seq is not None and reply_seq < proc.model_state_seq
    thought_stale = reply_seq is not None and reply_seq < proc.thought_state_seq
    if model_stale:
        return
    previous = (proc.reported_model_family or proc.current_family or "").casefold()
    if getattr(parsed, "has_model", False) and getattr(parsed, "model_id", ""):
        family = parsed.family or split_model_effort(parsed.model_id)[0]
    else:
        proc.reported_model_id = ""
        family = split_model_effort(wire_model_id)[0] if wire_model_id else ""
        if family:
            proc.current_family = family
    family_key = (family or "").casefold()
    if family_key:
        proc.reported_model_family = family_key
    if reply_seq is not None and reply_seq > proc.model_state_seq:
        proc.model_state_seq = reply_seq
    if thought_stale:
        return
    thought_updated = bool(getattr(parsed, "has_thought_levels", False))
    if family_key and previous and family_key != previous and not thought_updated:
        proc.advertised_thought_levels = ()
        proc.reported_thought_level = None
        if reply_seq is not None and reply_seq > proc.thought_state_seq:
            proc.thought_state_seq = reply_seq
    elif not getattr(parsed, "has_thought", False):
        proc.reported_thought_level = None
        if reply_seq is not None and reply_seq > proc.thought_state_seq:
            proc.thought_state_seq = reply_seq


def _note_applied_model(
    proc: Proc,
    wire_model_id: str,
    parsed: Any,
    *,
    reply_seq: int | None = None,
) -> None:
    """Record a successful model change when the response omitted a fresh report."""
    with _GUARD:
        _note_applied_model_locked(proc, wire_model_id, parsed, reply_seq=reply_seq)


def _acknowledge_applied_config(
    proc: Proc,
    config_id: str,
    value: str,
    result: Any,
    *,
    reply_seq: int | None = None,
) -> None:
    """Update reported fields after a successful mutation with a partial response."""
    parsed = parse_session_config(result)
    tier = _tier_from_payload(result) if proc.tier_supported and isinstance(result, dict) else None
    with _GUARD:
        _capture_session_config_locked(proc, parsed, tier, rx_seq=reply_seq)
        if config_id == "mode":
            mode_stale = reply_seq is not None and reply_seq < proc.mode_state_seq
            if mode_stale:
                return
            if parsed.mode_unsafe or (parsed.mode_present and parsed.mode not in ACP_MODES):
                proc.reported_mode = parsed.raw_mode
                proc.applied_mode = None
                if reply_seq is not None and reply_seq > proc.mode_state_seq:
                    proc.mode_state_seq = reply_seq
            elif parsed.has_mode and parsed.mode in ACP_MODES:
                if reply_seq is not None and reply_seq > proc.last_confirmed_mode_seq:
                    proc.last_confirmed_mode_seq = reply_seq
            elif not parsed.has_mode and value in ACP_MODES:
                proc.reported_mode = value
                if reply_seq is not None and proc.review_tools is not None and reply_seq > proc.mode_state_seq:
                    proc.mode_state_seq = reply_seq
        elif config_id == "thought_level":
            thought_stale = reply_seq is not None and reply_seq < proc.thought_state_seq
            if not thought_stale and not parsed.has_thought and isinstance(value, str) and value:
                proc.reported_thought_level = value
                if reply_seq is not None and reply_seq > proc.thought_state_seq:
                    proc.thought_state_seq = reply_seq
        elif config_id == "model":
            _note_applied_model_locked(proc, value, parsed, reply_seq=reply_seq)


def _tier_from_payload(payload: dict[str, Any]) -> dict[str, str] | None:
    meta = payload.get("_meta")
    antigravity = meta.get("antigravity") if isinstance(meta, dict) else None
    raw = antigravity.get("tier") if isinstance(antigravity, dict) else None
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    ident = raw.get("id")
    if not isinstance(name, str) or not isinstance(ident, str):
        return None
    cleaned_name = " ".join(name.split())
    cleaned_id = " ".join(ident.split())
    if not cleaned_name or not cleaned_id:
        return None
    if any(ord(ch) < 32 for ch in cleaned_name + cleaned_id):
        return None
    return {"name": cleaned_name[:80], "id": cleaned_id[:80]}


def _supported_efforts_for(proc: Proc, family: str) -> tuple[str, ...] | None:
    """Best-known offered thought levels for *family*: that family's ladder only."""
    family_key = family.casefold() if isinstance(family, str) and family else ""
    by_family = getattr(proc, "advertised_thought_levels_by_family", None)
    if isinstance(by_family, dict) and family_key and family_key in by_family:
        levels = by_family[family_key]
        if isinstance(levels, tuple):
            return levels
    reported = str(getattr(proc, "reported_model_family", "") or "").casefold()
    advertised = getattr(proc, "advertised_thought_levels", None)
    if (
        family_key
        and reported
        and family_key == reported
        and isinstance(advertised, tuple)
        and advertised
    ):
        return advertised
    if not family_key:
        return None
    if family_key in proc.family_efforts:
        return proc.family_efforts[family_key]
    account_key = getattr(proc, "login_root_id", None)
    if not isinstance(account_key, str) or not account_key:
        return None
    return supported_reasoning_efforts(family, account_key=account_key)


def _model_already_current(proc: Proc, wire_model_id: str) -> bool:
    reported = proc.reported_model_id
    if not reported or not wire_model_id:
        return False
    return reported.casefold() == wire_model_id.casefold()


def _thought_already_current(proc: Proc, level: str | None) -> bool:
    if not isinstance(level, str) or not level:
        return False
    return proc.reported_thought_level == level


def _effective_reported_effort(proc: Proc) -> str | None:
    """Authoritative reported thought level, falling back to model-id suffix."""
    reported = proc.reported_thought_level
    if isinstance(reported, str) and reported.strip():
        return reported.strip().lower()
    reported_id = (proc.reported_model_id or "").strip()
    if reported_id:
        _, suffix = split_model_effort(reported_id)
        if suffix:
            return suffix.lower()
    return None


def _review_expected_model_effort(
    agent: Any,
    proc: Proc,
    model_id: str | None,
) -> tuple[str, str | None]:
    """Compute the required ``(family, target_effort)`` for a review fork."""
    family, model_effort = split_model_effort(model_id)
    effective_family = family or proc.current_family
    supported = _supported_efforts_for(proc, effective_family)
    override = resolve_thought_level(agent, model_id, supported_levels=supported)
    if not model_id:
        return ("", override)
    if supported == ():
        return (family, None)
    if override is not None:
        return (family, override)
    if model_effort is not None:
        return (family, model_effort)
    return (family, default_thought_level(supported))


def _verify_review_model_state(
    proc: Proc,
    *,
    expected_family: str,
    expected_effort: str | None,
) -> None:
    """Fail closed if reported model family or effective effort contradicts request."""
    with _GUARD:
        reported_id = (proc.reported_model_id or "").strip()
        reported_family = (proc.reported_model_family or "").strip()
        reported_thought = proc.reported_thought_level
    if reported_id and not reported_family:
        reported_family, _ = split_model_effort(reported_id)
    if expected_family:
        expected_cf = expected_family.casefold()
        if reported_family and reported_family.casefold() != expected_cf:
            raise AgyAcpError("background review model mismatch")
        if reported_id:
            rep_id_family, _ = split_model_effort(reported_id)
            if rep_id_family and rep_id_family.casefold() != expected_cf:
                raise AgyAcpError("background review model mismatch")
    if expected_effort:
        if isinstance(reported_thought, str) and reported_thought.strip():
            reported_effort: str | None = reported_thought.strip().lower()
        elif reported_id:
            _, suffix = split_model_effort(reported_id)
            reported_effort = suffix.lower() if suffix else None
        else:
            reported_effort = None
        if reported_effort and reported_effort != expected_effort.casefold():
            raise AgyAcpError("background review reasoning effort mismatch")


def _verify_review_ready(proc: Proc) -> None:
    """Fail closed unless mode and expected model/effort remain verified."""
    with _GUARD:
        unsafe_epoch = proc.mode_unsafe_epoch
        verified_epoch = proc.mode_safe_verified_epoch
        unseq_unsafe = proc.mode_unseq_unsafe_epoch
        unseq_safe = proc.mode_unseq_safe_epoch
        reported_mode = proc.reported_mode
        expected = proc.review_expected_model
    if (
        unsafe_epoch != verified_epoch
        or unseq_unsafe != unseq_safe
        or reported_mode not in ACP_MODES
    ):
        raise AgyAcpError("background review requires a safe ACP mode")
    if expected is not None:
        expected_family, expected_effort = expected
        _verify_review_model_state(
            proc,
            expected_family=expected_family,
            expected_effort=expected_effort,
        )


def _apply_reported_thought(proc: Proc, level: str | None, *, strict: bool = False) -> None:
    if not isinstance(level, str) or not level:
        return
    if _thought_already_current(proc, level) or (
        strict and _effective_reported_effort(proc) == level.casefold()
    ):
        proc.applied_thought_level = level
        return
    if level != proc.applied_thought_level or strict:
        if _set_config_option(proc, "thought_level", level):
            proc.applied_thought_level = level
        elif strict:
            raise AgyAcpError("background review reasoning effort was rejected")
    if strict:
        _verify_review_model_state(proc, expected_family="", expected_effort=level)


def _select_model(
    agent: Any,
    proc: Proc,
    model_id: str | None,
    *,
    strict_effort: bool = False,
) -> None:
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

        already_matching_family_effort = (
            strict_effort
            and target_effort is not None
            and bool(family)
            and proc.reported_model_id.casefold() == family.casefold()
            and _effective_reported_effort(proc) == target_effort.casefold()
        )
        if _model_already_current(proc, wire_model_id) or already_matching_family_effort:
            _apply_reported_thought(proc, target_effort, strict=strict_effort)
            if strict_effort:
                _verify_review_model_state(
                    proc, expected_family=family, expected_effort=target_effort
                )
            return

        params = {"sessionId": proc.acp_session_id, "modelId": wire_model_id}
        try:
            prior_family = proc.reported_model_family
            result, result_seq = _request_with_seq(
                proc, "session/set_model", params, SET_MODEL_TIMEOUT, terminal=False
            )
            result_parsed = parse_session_config(result)
            _acknowledge_applied_config(proc, "model", wire_model_id, result, reply_seq=result_seq)
            with _GUARD:
                model_not_superseded = result_seq is None or result_seq >= proc.model_state_seq
                if (
                    strict_effort
                    and model_not_superseded
                    and not result_parsed.has_model
                    and prior_family
                    and family
                    and prior_family.casefold() != family.casefold()
                ):
                    proc.reported_model_family = prior_family
                    rollback_unconfirmed = True
                else:
                    rollback_unconfirmed = False
            if rollback_unconfirmed:
                raise AgyAcpError("background review model change was not confirmed")
            _, wire_effort = split_model_effort(wire_model_id.casefold())
            pending_effort_step = supported != () and (
                (wire_effort is not None and override is not None and override != wire_effort)
                or (
                    wire_effort is None
                    and target_effort is not None
                    and not _thought_already_current(proc, target_effort)
                )
            )
            if strict_effort:
                _verify_review_model_state(
                    proc,
                    expected_family=family,
                    expected_effort=None if pending_effort_step else target_effort,
                )
            if supported == ():
                proc.applied_thought_level = None
            elif wire_effort is not None:
                if override is not None and override != wire_effort:
                    if _set_config_option(proc, "thought_level", override):
                        proc.applied_thought_level = override
                    elif strict_effort:
                        raise AgyAcpError("background review reasoning effort was rejected")
                    else:
                        proc.applied_thought_level = wire_effort
                elif strict_effort and target_effort and _effective_reported_effort(proc) is None:
                    if _set_config_option(proc, "thought_level", target_effort):
                        proc.applied_thought_level = target_effort
                    else:
                        raise AgyAcpError("background review reasoning effort was rejected")
                elif wire_model_id != model_id:
                    proc.applied_thought_level = wire_effort
                else:
                    proc.applied_thought_level = None
            elif target_effort is not None and not _thought_already_current(proc, target_effort):
                if target_effort != proc.applied_thought_level or strict_effort:
                    if _set_config_option(proc, "thought_level", target_effort):
                        proc.applied_thought_level = target_effort
                    elif strict_effort:
                        raise AgyAcpError("background review reasoning effort was rejected")
            if strict_effort:
                _verify_review_model_state(
                    proc, expected_family=family, expected_effort=target_effort
                )
            return
        except AcpRpcError as exc:
            if not _alive(proc):
                _raise_dead(proc, where="session/set_model")
            message = exc.rpc_message or str(exc)
            if is_auth_failure_text(message) or is_auth_failure_text(_stderr_text(proc)):
                raise AuthRequiredError(login_id=getattr(proc, "login_id", "")) from exc
        except TimeoutError:
            if not _alive(proc):
                _raise_dead(proc, where="session/set_model")
            raise
        model_value = family or model_id
        prior_family = proc.reported_model_family
        result, result_seq = _request_with_seq(
            proc,
            "session/set_config_option",
            {"sessionId": proc.acp_session_id, "configId": "model", "value": model_value},
            SET_MODEL_TIMEOUT,
        )
        result_parsed = parse_session_config(result)
        _acknowledge_applied_config(proc, "model", str(model_value), result, reply_seq=result_seq)
        with _GUARD:
            model_not_superseded = result_seq is None or result_seq >= proc.model_state_seq
            if (
                strict_effort
                and model_not_superseded
                and not result_parsed.has_model
                and prior_family
                and family
                and prior_family.casefold() != family.casefold()
            ):
                proc.reported_model_family = prior_family
                rollback_unconfirmed = True
            else:
                rollback_unconfirmed = False
        if rollback_unconfirmed:
            raise AgyAcpError("background review model change was not confirmed")
        if strict_effort:
            _verify_review_model_state(proc, expected_family=family, expected_effort=None)
        if target_effort and not _thought_already_current(proc, target_effort):
            thought, thought_seq = _request_with_seq(
                proc,
                "session/set_config_option",
                {
                    "sessionId": proc.acp_session_id,
                    "configId": "thought_level",
                    "value": target_effort,
                },
                SET_MODEL_TIMEOUT,
            )
            _acknowledge_applied_config(
                proc, "thought_level", target_effort, thought, reply_seq=thought_seq
            )
            proc.applied_thought_level = target_effort
        elif target_effort:
            proc.applied_thought_level = target_effort
        else:
            proc.applied_thought_level = None
        if strict_effort:
            _verify_review_model_state(
                proc, expected_family=family, expected_effort=target_effort
            )
        return
    if override is not None:
        if _thought_already_current(proc, override):
            proc.applied_thought_level = override
        elif override != proc.applied_thought_level or strict_effort:
            if _set_config_option(proc, "thought_level", override):
                proc.applied_thought_level = override
            elif strict_effort:
                raise AgyAcpError("background review reasoning effort was rejected")
        if strict_effort:
            _verify_review_model_state(proc, expected_family="", expected_effort=override)


def _apply_session_mode(agent: Any, proc: Proc) -> None:
    """Send the ACP mode when it changed; a fresh child has applied nothing yet."""
    if proc.client is None or not proc.acp_session_id:
        return
    mode = resolve_acp_mode(agent)
    if mode not in ACP_MODES:
        mode = "default"
    if proc.reported_mode not in ACP_MODES:
        proc.applied_mode = None
    if mode == proc.applied_mode and proc.reported_mode == mode:
        return
    if mode == proc.reported_mode and proc.reported_mode in ACP_MODES and proc.applied_mode == mode:
        return
    if _set_config_option(proc, "mode", mode):
        if proc.reported_mode not in ACP_MODES:
            proc.reported_mode = mode
        proc.applied_mode = mode


def _set_config_option(proc: Proc, config_id: str, value: str) -> bool:
    """Best-effort ``session/set_config_option``: death and auth still raise.

    Returns ``True`` only when the RPC succeeded, so callers record an applied
    value only when ``agy`` accepted it and retry a refused one next turn.
    """
    params = {"sessionId": proc.acp_session_id, "configId": config_id, "value": value}
    try:
        result, result_seq = _request_with_seq(
            proc, "session/set_config_option", params, SET_MODEL_TIMEOUT, terminal=False
        )
        _acknowledge_applied_config(proc, config_id, value, result, reply_seq=result_seq)
        parsed = parse_session_config(result)
        if config_id == "mode":
            if parsed.mode_unsafe or (parsed.mode_present and parsed.mode not in ACP_MODES):
                return False
            with _GUARD:
                mode_seq = proc.mode_state_seq
                reported_mode = proc.reported_mode
            if result_seq is not None and result_seq < mode_seq and reported_mode not in ACP_MODES:
                return False
        return True
    except AcpRpcError as exc:
        if not _alive(proc):
            _raise_dead(proc, where="session/set_config_option")
        message = exc.rpc_message or str(exc)
        if is_auth_failure_text(message) or is_auth_failure_text(_stderr_text(proc)):
            raise AuthRequiredError(login_id=getattr(proc, "login_id", "")) from exc
        logger.debug("set_config_option %s was refused", config_id, exc_info=True)
        return False
    except TimeoutError:
        if not _alive(proc):
            _raise_dead(proc, where="session/set_config_option")
        raise


def _request_with_seq(
    proc: Proc,
    method: str,
    params: dict,
    timeout: float,
    *,
    terminal: bool = True,
) -> tuple[dict, int | None]:
    _raise_if_startup_cancelled(proc)
    client = proc.client
    if client is None:
        _raise_dead(proc, where=method)
    req_seq = getattr(client, "request_with_seq", None)
    seq: int | None = None
    try:
        if callable(req_seq):
            result, raw_seq = req_seq(method, params, timeout)
            seq = raw_seq if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else None
        else:
            result = client.request(method, params, timeout)
    except AcpRpcError as exc:
        _raise_if_startup_cancelled(proc)
        if not _alive(proc):
            _raise_dead(proc, where=method)
        if terminal:
            _raise_rpc(proc, method, exc)
        raise
    except (EOFError, ConnectionError, BrokenPipeError):
        _raise_dead(proc, where=method)
    except TimeoutError:
        _raise_if_startup_cancelled(proc)
        if not _alive(proc):
            _raise_dead(proc, where=method)
        raise
    _raise_if_startup_cancelled(proc)
    if not isinstance(result, dict):
        return {}, seq
    return result, seq


def _request(
    proc: Proc,
    method: str,
    params: dict,
    timeout: float,
    *,
    terminal: bool = True,
) -> dict:
    result, _seq = _request_with_seq(proc, method, params, timeout, terminal=terminal)
    return result


def _raise_if_startup_cancelled(proc: Proc) -> None:
    if proc.startup_cancelled:
        raise _StartupCancelled()


def _raise_rpc(proc: Proc, method: str, exc: AcpRpcError) -> None:
    message = exc.rpc_message or str(exc)
    stderr_text = _stderr_text(proc)
    if is_auth_failure_text(message) or is_auth_failure_text(stderr_text):
        raise AuthRequiredError(login_id=getattr(proc, "login_id", "")) from exc
    reason, _eligible = classify_error_text(message)
    if reason in _RATE_REASONS:
        # Only the explicit RPC error body may name a native quota notice;
        # incidental or historical stderr never overrides an RPC result.
        native_kind, native_reset = _native_signal_kind(message)
        raise TransportSignal(
            reason,
            native_kind=native_kind,
            native_reset_seconds=native_reset,
            login_id=getattr(proc, "login_id", ""),
        ) from exc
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


_AGY_EXITED_STDERR_CHARS = 400
_AGY_EXITED_VERSION_CHARS = 64


def _agy_exited_stderr_tail(proc: Proc) -> str:
    """One bounded, single-line, secret-scrubbed stderr tail for a warning.

    Scrub first, bound afterwards: slicing or collapsing whitespace before
    redaction could cut a pattern credential in half or hide one that spans a
    newline, and the log line would then carry the rest of it verbatim.
    """
    try:
        raw = _stderr_text(proc)
    except Exception:
        return "<unavailable>"
    if not isinstance(raw, str) or not raw.strip():
        return "<empty>"
    try:
        secrets = _attachment_secret_tuple(proc, strict=True)
    except Exception:
        # An unknown secret list must never reach the log verbatim.
        return "<unavailable>"
    try:
        scrub = _scrub_log_text(raw, secrets)
    except Exception:
        return "<unavailable>"
    if not isinstance(scrub, str) or not scrub.strip():
        return "<unavailable>"
    return " ".join(scrub.split())[-_AGY_EXITED_STDERR_CHARS:] or "<empty>"


def _agy_exited(proc: Proc, *, where: str) -> AgyExitedError:
    """Build ``AgyExitedError`` for ``proc`` after one structured warning log.

    A bare exit code said nothing about why the child went away, so every
    dead-child path records the child's teardown state and a bounded
    secret-scrubbed stderr tail. Only child diagnostics are logged, never the
    prompt or a credential value. The child-supplied version string is
    collapsed to one bounded line so a newline in it cannot forge log rows,
    and the log itself can never mask the error it was meant to explain.
    """
    try:
        code = _exit_code(proc)
    except Exception:
        code = -1
    try:
        with _GUARD:
            version = getattr(proc, "agy_version", "")
            reaped = bool(getattr(proc, "reaped", False))
            retire_on_idle = bool(getattr(proc, "retire_on_idle", False))
            stale = bool(getattr(proc, "stale", False))
            starting = bool(getattr(proc, "starting", False))
            scope_unit = getattr(proc, "scope_unit", None)
        if scope_unit and starting and code != 0:
            try:
                invalidate_probe_if_bus_lost(systemd_user_bus_env())
            except Exception:
                logger.debug("checking user bus after scoped startup exit failed", exc_info=True)
        version_text = " ".join(str(version or "").split())[:_AGY_EXITED_VERSION_CHARS]
        logger.warning(
            "agy exited: code=%s where=%s agy_version=%s reaped=%s retire_on_idle=%s "
            "stale=%s stderr=%s",
            code,
            where,
            version_text or "<unknown>",
            reaped,
            retire_on_idle,
            stale,
            _agy_exited_stderr_tail(proc),
        )
    except Exception:
        try:
            logger.debug("agy exit warning failed", exc_info=True)
        except Exception:
            # A broken log handler must never mask the error being reported.
            pass
    return AgyExitedError(code)


def _raise_dead(proc: Proc, *, where: str = "prompt") -> None:
    # Stdout EOF can win the race against the stderr reader. Wait until that
    # reader finishes, or for the process exit that closes the pipe.
    _exit_code(proc)
    proc.stderr_done.wait(timeout=1.0)
    text = _stderr_text(proc)
    if is_auth_failure_text(text):
        raise AuthRequiredError(login_id=getattr(proc, "login_id", ""))
    reason, _eligible = classify_error_text(text)
    if reason in _RATE_REASONS:
        native_kind, native_reset = _native_signal_kind(text)
        raise TransportSignal(
            reason,
            native_kind=native_kind,
            native_reset_seconds=native_reset,
            login_id=getattr(proc, "login_id", ""),
        )
    raise _agy_exited(proc, where=where)


def _positive_ceiling(value: Any, idle: float) -> float | None:
    """Hard ceiling from one configured value, or ``None`` when disabled.

    Booleans, ``None``, non-numeric text, ``NaN``/``inf``, overflow, and values
    ``<= 0`` all mean "no ceiling". A usable ceiling is never shorter than one
    idle window.
    """
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return max(idle, parsed)


def _activity_bounds(
    timeout: float,
    max_timeout: float | None = None,
    *,
    allow_short_shortcut: bool = True,
) -> tuple[float, float | None]:
    """Return ``(idle, hard)`` deadlines for one prompt wait.

    ``hard`` is ``None`` when no hard ceiling applies: the prompt then ends only
    on inactivity, progress, cancel, or the child exiting. That is the default
    (``PROMPT_MAX_TIMEOUT = 0.0``, matching Hermes core).

    Ordering policy: ``hard = max(idle, ceiling)``, so a hard ceiling is never
    shorter than one idle window.

    When ``max_timeout`` is passed explicitly or ``PROMPT_MAX_TIMEOUT`` has been
    monkeypatched (including a boolean such as ``False``, which equals ``0.0``
    but must still beat plugin config), that ceiling is used directly
    (including when ``idle < 10s``); a non-positive or unusable value disables
    the ceiling. Direct short-timeout callers with ``allow_short_shortcut=True``
    and no explicit ceiling keep the legacy ``max(idle * 4.0, idle)`` ceiling so
    hang tests finish promptly without consulting plugin config. Production
    config callers set ``allow_short_shortcut=False`` or pass ``max_timeout`` so
    valid configured ``prompt_timeout < 10s`` honors ``prompt_max_timeout``.
    """
    idle = float(timeout)
    if max_timeout is not None:
        return idle, _positive_ceiling(max_timeout, idle)
    if (
        isinstance(PROMPT_MAX_TIMEOUT, bool)
        or PROMPT_MAX_TIMEOUT != _DEFAULT_PROMPT_MAX_TIMEOUT
    ):
        return idle, _positive_ceiling(PROMPT_MAX_TIMEOUT, idle)
    if allow_short_shortcut and idle < 10.0:
        return idle, max(idle * 4.0, idle)
    ceiling = resolve_prompt_max_timeout(default=PROMPT_MAX_TIMEOUT)
    return idle, _positive_ceiling(ceiling, idle)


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


def _scrub_log_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Pattern-redact then exact-replace before a debug log line.

    Generic redaction runs even when ``extra_secrets`` is empty, so a pattern
    credential in a child error string does not reach the log just because the
    ephemeral proc has no attachment.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if not text:
        return text
    return _scrub_outbound_text(text, extra_secrets)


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
    hard_deadline: float | None = started + hard if hard is not None else None
    idle_deadline = started + idle
    if hard_deadline is not None:
        idle_deadline = min(idle_deadline, hard_deadline)

    def _next_idle_deadline() -> float:
        """One fresh idle window, never past a configured hard ceiling."""
        deadline = time.monotonic() + idle
        if hard_deadline is None:
            return deadline
        return min(deadline, hard_deadline)

    attachment = proc.attachment if isinstance(proc.attachment, dict) else None
    extra_secrets = attachment_secrets(attachment) if attachment is not None else ()  # pyright: ignore[reportArgumentType] - TypedDict is a dict
    projector = AcpTurnProjector(
        agent,
        extra_secrets=extra_secrets,
        initial_plan_revision=proc.plan_revision,
    )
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
        accepted_stop = _accepted_stop_reason(stop_reason, _attachment_extra_secrets(proc))
        projected = projector.finish(interrupted=(stop_reason == "cancelled"))
        final_usage = usage_acc.build()
        leftover = _drain_leftover_steer_text(agent)
        if leftover:
            undelivered_steers.append((_alloc_steer_seq(), leftover))
        outcome: dict[str, Any] = {
            "final_response": projected.final_response,
            "projected_messages": projected.projected_messages,
            "tool_iterations": projected.tool_iterations,
            "stop_reason": accepted_stop,
            "usage": final_usage,
            "context_used": projected.context_used,
            "context_window": projected.context_window,
            "session_title": projected.session_title,
            "available_commands": projected.available_commands,
            "leading_steers": projected.leading_steers,
            "interrupted": stop_reason == "cancelled",
        }
        if projected.available_commands:
            proc.available_commands = _sanitize_commands(
                projected.available_commands,
                extra_secrets=_attachment_extra_secrets(proc),
            )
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
                _apply_live_update(proc, params)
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
        # A prompt may have opened, or opened and settled, since the caller
        # sampled the deadline. Refresh once before raising. Never extend past
        # ``hard_deadline`` when one is configured. Returning lets the caller
        # resample remaining time. A hard-ceiling hit must raise instead: if the
        # refreshed idle deadline is clamped to that ceiling, returning would
        # spin on ``continue``.
        _sync_viewer_idle()
        now = time.monotonic()
        hit_hard = hard_deadline is not None and now >= hard_deadline
        if not hit_hard and idle_deadline > now:
            return
        if _alive(proc):
            _abandon_live_prompt(proc)
            raise AgyPromptTimeoutError(
                idle_timeout=idle,
                hard_timeout=hard,
                hit_hard=hit_hard,
            )
        try:
            client.fail_unclaimed("cancelled")
        except Exception:
            logger.debug("fail_unclaimed after prompt exit failed", exc_info=True)
        _raise_dead(proc)

    session_id = _hermes_session_id(agent)
    if not session_id:
        proc_sid = getattr(proc, "hermes_session_id", None)
        if isinstance(proc_sid, str):
            session_id = proc_sid.strip()
    drain_gen = -1

    def _viewer_cancel_requested() -> bool:
        if state is None:
            return False
        if state.cancel_event.is_set():
            return True
        with state.lock:
            return bool(state.cancelled)

    def _sync_viewer_idle() -> bool:
        """Refresh idle while this session's viewer prompt is open.

        Also refreshes once when a prompt opened and settled between polls
        (the epoch moved while the prompt is already closed). The refresh
        never passes ``hard_deadline`` when one is configured. Cancel does not
        extend idle.
        Returns whether a viewer prompt is currently open.
        """
        nonlocal idle_deadline, last_viewer_epoch
        if not session_id:
            return False
        viewer_open, cur_epoch = viewer_prompt_state(session_id)
        if _viewer_cancel_requested():
            last_viewer_epoch = cur_epoch
            return viewer_open
        if viewer_open or cur_epoch != last_viewer_epoch:
            last_viewer_epoch = cur_epoch
            idle_deadline = _next_idle_deadline()
        return viewer_open

    def _finish_viewer_cancel() -> dict[str, Any]:
        """End the turn before the terminal ``session/prompt`` response arrives.

        The child is still running that prompt. Mark it stale and reap it
        before returning so ``ensure()`` cannot reuse it. Late
        ``session/update`` notifications are not correlated with the prompt id,
        and ``session/cancel`` may still be queued on the writer; retiring the
        child keeps both off the next turn. Reap also fails unclaimed
        permissions.
        """
        _raise_if_uncertain()
        proc.stale = True
        if state is not None:
            with state.lock:
                state.closing = True
        _await_active_writers(_compute_settle_deadline(idle_deadline))
        try:
            _reap_if_same(agent, proc)
        except Exception:
            logger.debug("reap after viewer cancel failed", exc_info=True)
        return _finish_turn({"stopReason": "cancelled"})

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
        drain_gen = _enter_active_drain(session_id)
        _, last_viewer_epoch = viewer_prompt_state(session_id)
        while True:
            viewer_open = _sync_viewer_idle()
            if viewer_open and _viewer_cancel_requested():
                return _finish_viewer_cancel()
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0:
                # A refresh inside _expired() leaves this remaining stale.
                # Resample before the steer poll or Queue.get.
                _expired()
                continue
            _poll_agent_steer(remaining)
            viewer_open = _sync_viewer_idle()
            if viewer_open and _viewer_cancel_requested():
                return _finish_viewer_cancel()
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0:
                _expired()
                continue
            drain_fn = getattr(agent, "_drain_pending_steer", None)
            max_wait = _STEER_POLL_WAIT if callable(drain_fn) else _MAX_QUEUE_WAIT
            # Short waits so an open or settle is noticed without blocking the
            # queue read. A prompt that opens and settles inside one wait is
            # still noticed via the viewer epoch before idle expiry. Production
            # turns already poll this fast when steering.
            if viewer_open or session_id:
                max_wait = min(max_wait, _STEER_POLL_WAIT)
            wait = min(remaining, max_wait)
            try:
                event = turn_queue.get(timeout=wait)
            except queue.Empty:
                if _sync_viewer_idle() and _viewer_cancel_requested():
                    return _finish_viewer_cancel()
                if idle_deadline - time.monotonic() <= 0:
                    _expired()
                    continue
                continue
            kind = event[0] if event else ""
            if kind in {"permission", "update", "steer", "steer_boundary"}:
                idle_deadline = _next_idle_deadline()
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
                _touch_activity(proc)
                _flush_pending_steer_projections()
                steer_id = event[1] if len(event) > 1 else None
                steer_text = event[2] if len(event) > 2 else ""
                if isinstance(steer_text, str) and steer_text:
                    projector.on_user_steer(steer_text, steer_id=steer_id)
                continue
            if kind == "permission":
                _touch_activity(proc)
                if state is not None:
                    with state.lock:
                        state.activity_epoch += 1
                _req_id, params = event[1], event[2]
                projector.on_permission_request(params)
                worker = propagate_context_to_thread(_handle_permission)
                perm_kwargs: dict[str, Any] = {
                    "agent": agent,
                    "cancel_event": state.cancel_event if state is not None else None,
                    "extra_secrets": extra_secrets,
                    "session_cwd": proc.cwd,
                    "hermes_tools_uds_active": _should_include_tool_guidance(
                        getattr(proc, "attachment", None)
                    ),
                }
                if proc.review_tools is not None:
                    perm_kwargs["review_tools"] = proc.review_tools
                threading.Thread(
                    target=worker,
                    args=(client, _req_id, params),
                    kwargs=perm_kwargs,
                    name="agy-acp-permission",
                    daemon=True,
                ).start()
                continue
            if kind == "update":
                _touch_activity(proc)
                if state is not None:
                    with state.lock:
                        state.activity_epoch += 1
                params = event[1] if len(event) > 1 else {}
                _note_update(proc, params)
                _apply_live_update(proc, params)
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
                    idle_deadline = _next_idle_deadline()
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
                        idle_deadline = _next_idle_deadline()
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
                    idle_deadline = _next_idle_deadline()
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
    finally:
        _leave_active_drain(session_id, drain_gen)
        proc.plan_revision = projector.plan_revision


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
    extra_secrets: tuple[str, ...] | list[str] = (),
    session_cwd: str | None = None,
    hermes_tools_uds_active: bool = False,
    review_tools: frozenset[str] | None = None,
) -> None:
    """Decide one permission on its own worker thread and answer exactly once."""
    decision = {"outcome": {"outcome": "cancelled"}}
    try:
        tool = params.get("toolCall") if isinstance(params, dict) else None
        if not isinstance(tool, dict):
            tool = {}
        options = params.get("options") if isinstance(params, dict) else None
        name = tool.get("name") if isinstance(tool.get("name"), str) else ""
        effective_review_tools = review_tools
        if agent is not None and is_background_review_attempt(agent):
            validated = delegated_review_tools(agent)
            if validated is None:
                effective_review_tools = frozenset()
            elif effective_review_tools is None:
                effective_review_tools = validated
            else:
                effective_review_tools = effective_review_tools & validated
        if effective_review_tools is not None:
            extra: dict[str, Any] = {"review_tools": effective_review_tools}
        else:
            callback = resolve_agent_approval_callback(agent) if agent is not None else None
            extra = {} if callback is None else {"approval_callback": callback}
        decision = decide(
            name,
            "",
            options,
            kind=tool.get("kind") if isinstance(tool.get("kind"), str) else None,
            raw_input=tool.get("rawInput"),
            args=tool.get("args"),
            content=tool.get("content"),
            extra_secrets=extra_secrets,
            session_cwd=session_cwd,
            hermes_tools_uds_active=hermes_tools_uds_active,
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


def _spawn(
    agy_bin: str | None,
    add_dirs_argv: list,
    *,
    cli_argv: list[str] | None = None,
    login_args: Sequence[str] = (),
) -> subprocess.Popen:
    if agy_bin:
        agy = agy_bin
    else:
        found = shutil.which("agy")
        if not found:
            raise AgyNotFoundError()
        agy = found
    flags = list(cli_argv) if cli_argv is not None else list(resolve_cli_spawn_options().argv())
    account_args = [str(part) for part in login_args]
    argv = [
        agy,
        "acp",
        *account_args,
        *[str(part) for part in flags],
        *[str(part) for part in add_dirs_argv],
    ]
    env = child_env()
    scope_enabled = resolve_scope_isolation()
    scope_unit: str | None = None
    if scope_enabled:
        if agy_bin:
            has_sep = os.path.sep in agy or (bool(os.path.altsep) and os.path.altsep in agy)
            if has_sep:
                if not os.path.exists(agy):
                    raise AgyNotFoundError()
            elif not os.path.exists(agy) and not shutil.which(agy):
                raise AgyNotFoundError()
        memory_max_mb = resolve_child_memory_max_mb()
        argv, env, scope_unit = wrap_spawn_if_enabled(
            argv,
            env,
            enabled=True,
            memory_max_mb=memory_max_mb,
        )
        if scope_unit is not None:
            sweep_dead_agy_scopes_once()
    try:
        popen = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
            bufsize=0,
        )
    except FileNotFoundError as exc:
        raise AgyNotFoundError() from exc
    if scope_unit is not None:
        try:
            setattr(popen, "_hermes_agy_scope_unit", scope_unit)
        except AttributeError:
            pass
    return popen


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
            params = event[1] if len(event) > 1 else {}
            _note_update(proc, params)
            _apply_live_update(proc, params)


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
    return _is_detached_fork(agent)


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
    login_pin = getattr(proc, "login_pin", None)
    if isinstance(login_pin, dict):
        binding.update({key: str(login_pin[key]) for key in _LOGIN_KEYS if key in login_pin})
    login_override = getattr(proc, "login_override", None)
    if isinstance(login_override, dict):
        override = _valid_override(login_override)
        if override is not None:
            binding[_OVERRIDE_KEY] = override
    if getattr(proc, "history_restricted", False) or _history_restricted(
        _read_binding(agent)
    ):
        binding[_HISTORY_CROSSED_KEY] = True
    return _write_binding_value(agent, binding)


def clear_binding(agent: Any) -> bool:
    """Drop the stored ACP thread binding; the effective login identity survives.

    Ordinary pins and restrictions survive as before; temporary override
    bindings keep their override identity and a history restriction so they can
    never degrade into clean same-account legacy default bindings.
    ``True`` when at least one store accepted the write.
    """
    if _binding_skipped(agent):
        return False
    stored = _read_binding(agent)
    value = _cleared_binding_value(stored)
    landed = _write_binding_value(agent, value)
    if _temporary_identity_present(stored) and not landed:
        after = _read_binding(agent)
        if not isinstance(after, dict) or not (
            _history_restricted(after) or _temporary_identity_present(after)
        ):
            _write_binding_value(agent, value)
    return landed


def _write_binding_value(agent: Any, value: dict | None) -> bool:
    """Patch every writable store, verifying the value it reads back."""
    if _binding_skipped(agent):
        return False
    previous = _read_binding(agent)
    if _history_restricted(previous) and not (
        isinstance(value, dict) and _history_restricted(value)
    ):
        logger.debug("refusing to rewrite a restricted binding without its restriction")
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
    if not all(stored.get(key) == binding.get(key) for key in _BINDING_IDENTITY_KEYS):
        return False
    if binding.get(_HISTORY_CROSSED_KEY) is True and stored.get(_HISTORY_CROSSED_KEY) is not True:
        return False
    if _history_restricted(binding) and not _history_restricted(stored):
        return False
    if _history_restricted(stored) and not _history_restricted(binding):
        return False
    if _OVERRIDE_KEY in binding:
        if stored.get(_OVERRIDE_KEY) != binding.get(_OVERRIDE_KEY):
            return False
    elif stored.get(_OVERRIDE_KEY) is not None:
        # The requested binding removed the temporary override; a stale stored
        # override means the write did not land as requested.
        return False
    return True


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
        stderr_stream = getattr(proc.popen, "stderr", None)
        stderr_close = getattr(stderr_stream, "close", None)
        if callable(stderr_close):
            try:
                stderr_close()
            except Exception:
                logger.debug("closing child stderr during reap failed", exc_info=True)
        scope_unit = proc.scope_unit
        if scope_unit:
            proc.scope_unit = None
            try:
                stop_scope_unit(scope_unit, no_block=True)
            except Exception:
                logger.debug("stopping agy systemd scope failed", exc_info=True)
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
        _pop_proc_locked(key, proc)
        _discard_detached_by_key_locked(key, proc)
        if not proc.reaped:
            proc.reaped = True
            _DETACHED_PROCS.add(proc)
            claimed_here = True
        if _is_ephemeral_key(key) and key not in _PROCS and _LOCK_REFS.get(key, 0) == 0:
            _LOCKS.pop(key, None)
    if claimed_here:
        _reap_proc(agent, proc, claimed=True)


def _proc_owned_by(proc: Proc, agent: Any) -> bool:
    """True when ``agent`` may close or cancel ``proc`` under its session key.

    A Hermes session id is not unique to one ``AIAgent``: ``/btw`` and the
    background self-review fork reuse the parent's ``session_id`` while the
    parent's turn is still running, so ``_PROCS[key]`` names a child that the
    fork does not own. ``agent_ref`` is ``None`` for a synthetic child or one
    already released, and those stay actionable; a child owned by a different
    live agent object belongs to that agent alone.
    """
    owner = proc.agent_ref
    return owner is None or owner is agent


def _pop_for_reap(key: tuple[str, str], *, owner: Any = None) -> Proc | None:
    """Pop this key's mapped child for reaping, honouring ``owner``.

    Must be called while the caller holds ``_hold_key(key)``. ``owner`` is
    re-checked atomically under ``_GUARD``, so a fork that finished while the
    real owner was inside ``ensure()`` cannot pop a child it does not own.
    """
    with _GUARD:
        current = _PROCS.get(key)
        if owner is not None and current is not None and not _proc_owned_by(current, owner):
            return None
        proc = _pop_proc_locked(key)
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


def _is_detached_fork(agent: Any) -> bool:
    """True when ``agent`` must never share the parent's process-map slot."""
    if is_background_review_attempt(agent):
        return True
    return bool(getattr(agent, "_persist_disabled", False))


def _map_key(agent: Any) -> tuple[str, str]:
    home = os.path.realpath(str(get_hermes_home()))
    session_id = _hermes_session_id(agent)
    if not session_id:
        return home, f"ephemeral:{id(agent)}"
    if _is_detached_fork(agent):
        return home, f"ephemeral:fork:{id(agent)}"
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
        return _pop_proc_locked(key)


def _procs_put(key: tuple[str, str], proc: Proc, *, start_epoch: int | None = None) -> None:
    with _GUARD:
        _PROCS[key] = proc
        if start_epoch is not None and _UNLOAD_EPOCH != start_epoch:
            proc.retire_on_idle = True


def _procs_discard(key: tuple[str, str], proc: Proc) -> None:
    with _GUARD:
        _pop_proc_locked(key, proc)


def _procs_keys() -> list[tuple[str, str]]:
    with _GUARD:
        return list(_PROCS)


def _touch_activity(proc: Proc) -> None:
    proc.last_activity_monotonic = time.monotonic()


def _configured_idle_reap_seconds() -> float:
    """Resolve effective idle reap threshold in seconds; ``0.0`` disables."""
    if isinstance(IDLE_REAP_SECONDS, bool):
        return 0.0
    if IDLE_REAP_SECONDS != _DEFAULT_IDLE_REAP_SECONDS:
        try:
            parsed = float(IDLE_REAP_SECONDS)
        except (TypeError, ValueError):
            return 0.0
        return parsed if math.isfinite(parsed) and parsed > 0.0 else 0.0
    return resolve_idle_reap_seconds(default=IDLE_REAP_SECONDS)


def _is_proc_idle_eligible_locked(
    key: tuple[str, str],
    proc: Proc,
    *,
    now: float,
    threshold: float,
) -> bool:
    if _PROCS.get(key) is not proc:
        return False
    if proc.reaped or proc.starting:
        return False
    if proc.active_turns > 0 or proc.active_prompt is not None:
        return False
    if _ACTIVE_KEYS.get(key, 0) > 0:
        return False
    sid = _viewer_session_key(proc.hermes_session_id)
    if sid and _viewer_session_open_locked(sid):
        return False
    return (now - proc.last_activity_monotonic) >= threshold


def reap_idle_procs(*, idle_seconds: float | None = None, now: float | None = None) -> int:
    """Reap truly idle ``_PROCS`` entries while preserving persisted ACP bindings.

    Never touches a child with an active turn, an open prompt, an active
    ``ensure()``/key-lock holder, or a startup in progress. Reaping unregisters
    the exact ``proc.agent_ref`` UDS bridge registration and leaves the
    persisted ``hermes_agy_acp`` thread binding intact so the next turn resumes
    the same Antigravity thread seamlessly via ``session/resume``.
    """
    if idle_seconds is None:
        threshold = _configured_idle_reap_seconds()
    else:
        try:
            threshold = float(idle_seconds)
        except (TypeError, ValueError):
            return 0
    if not math.isfinite(threshold) or threshold <= 0.0:
        return 0
    snapshot_now = time.monotonic() if now is None else float(now)
    candidates: list[tuple[tuple[str, str], Proc]] = []
    with _GUARD:
        for key, proc in list(_PROCS.items()):
            if _LOCK_REFS.get(key, 0) > 0:
                continue
            if _is_proc_idle_eligible_locked(key, proc, now=snapshot_now, threshold=threshold):
                candidates.append((key, proc))

    reaped = 0
    for key, proc in candidates:
        lock: threading.RLock | None = None
        with _GUARD:
            if _LOCK_REFS.get(key, 0) > 0:
                continue
            lock = _LOCKS.get(key)
            if lock is None:
                lock = threading.RLock()
                _LOCKS[key] = lock
            if not lock.acquire(blocking=False):
                continue
            _LOCK_REFS[key] = _LOCK_REFS.get(key, 0) + 1
        try:
            popped: Proc | None = None
            idle_age = 0.0
            check_now = time.monotonic() if now is None else float(now)
            with _GUARD:
                if _is_proc_idle_eligible_locked(key, proc, now=check_now, threshold=threshold):
                    _pop_proc_locked(key, proc)
                    _discard_detached_by_key_locked(key, proc)
                    _DETACHED_PROCS.add(proc)
                    proc.reaped = True
                    popped = proc
                    idle_age = check_now - proc.last_activity_monotonic
            if popped is not None:
                logger.info(
                    "reaping idle agy child after %.1fs of inactivity (ACP binding preserved)",
                    idle_age,
                )
                try:
                    _reap_proc(_AgentKey(key[1]), popped, claimed=True)
                except Exception:
                    logger.debug("idle reap of agy child failed", exc_info=True)
                reaped += 1
        finally:
            lock.release()
            _release_key_ref(key)
    return reaped


def _idle_reaper_loop(stop_event: threading.Event) -> None:
    global _IDLE_REAPER_THREAD, _IDLE_REAPER_STOP
    try:
        while not stop_event.is_set():
            threshold = _configured_idle_reap_seconds()
            if threshold <= 0.0:
                with _GUARD:
                    if _IDLE_REAPER_STOP is stop_event:
                        _IDLE_REAPER_STOP = None
                        _IDLE_REAPER_THREAD = None
                return
            with _GUARD:
                if not _PROCS:
                    if _IDLE_REAPER_STOP is stop_event:
                        _IDLE_REAPER_STOP = None
                        _IDLE_REAPER_THREAD = None
                    return
            poll = min(max(threshold / 2.0, 0.05), _IDLE_REAPER_MAX_POLL_SECONDS)
            if stop_event.wait(poll):
                return
            try:
                reap_idle_procs()
            except Exception:
                logger.debug("background idle reap sweep failed", exc_info=True)
    finally:
        with _GUARD:
            if _IDLE_REAPER_STOP is stop_event:
                _IDLE_REAPER_STOP = None
                _IDLE_REAPER_THREAD = None


def _start_idle_reaper_if_needed() -> None:
    global _IDLE_REAPER_THREAD, _IDLE_REAPER_STOP
    if _configured_idle_reap_seconds() <= 0.0:
        return
    with _GUARD:
        if _IDLE_REAPER_STOP is not None:
            return
        stop_event = threading.Event()
        thread = threading.Thread(
            target=_idle_reaper_loop,
            args=(stop_event,),
            name="hermes-agy-idle-reaper",
            daemon=True,
        )
        _IDLE_REAPER_STOP = stop_event
        _IDLE_REAPER_THREAD = thread
    try:
        thread.start()
    except Exception:
        with _GUARD:
            if _IDLE_REAPER_STOP is stop_event:
                _IDLE_REAPER_STOP = None
                _IDLE_REAPER_THREAD = None
        logger.debug("starting idle reaper thread failed", exc_info=True)


def _stop_idle_reaper() -> None:
    global _IDLE_REAPER_THREAD, _IDLE_REAPER_STOP
    with _GUARD:
        stop_event = _IDLE_REAPER_STOP
        _IDLE_REAPER_STOP = None
        _IDLE_REAPER_THREAD = None
    if stop_event is not None:
        stop_event.set()


atexit.register(close_all)
