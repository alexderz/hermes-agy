"""Projection of ACP ``session/update`` notifications into Hermes turn output.

``AcpTurnProjector`` is created once per ``session/prompt`` turn by
``session_proc._drain_turn``. It fans live text and reasoning chunks out to the
agent's stream callbacks, deduplicates ``tool_call`` / ``tool_call_update``
notifications into a single tool card per ``toolCallId``, and accumulates the
OpenAI-shaped transcript rows (``assistant`` / ``tool`` pairs) that ``runtime``
splices into ``messages`` for persistence.

The projector never raises into the event loop: every callback it invokes on
the agent is guarded, and the projector is single-threaded and turn-scoped.
Only public Hermes surfaces are used here; agent attributes are reached through
``getattr`` / ``setattr`` so this module stays clear of private-core coupling.
"""

from __future__ import annotations

import difflib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from agent.redact import redact_sensitive_text
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME

try:
    from .session_config import parse_session_config
except ImportError:
    from session_config import parse_session_config

try:
    from .turn_accounting import scrub_exact_text, scrub_structured_value
except ImportError:
    from turn_accounting import scrub_exact_text, scrub_structured_value

__all__ = [
    "TERMINAL_TOOL_STATUSES",
    "TurnProjection",
    "AcpTurnProjector",
    "normalize_tool_name",
    "normalize_tool_args",
    "redact_display_args",
    "tool_preview",
    "extract_tool_output",
    "touch_activity",
]

logger = logging.getLogger(__name__)

TERMINAL_TOOL_STATUSES: frozenset[str] = frozenset(
    {
        "completed",
        "failed",
        "error",
        "cancelled",
        "canceled",
    }
)

_ERROR_STATUSES: frozenset[str] = frozenset({"failed", "error", "cancelled", "canceled"})

_MCP_PREFIXES: tuple[str, ...] = (
    f"mcp_{HERMES_TOOLS_MCP_SERVER_NAME}_",
    f"mcp.{HERMES_TOOLS_MCP_SERVER_NAME}.",
    f"mcp__{HERMES_TOOLS_MCP_SERVER_NAME}__",
)
_MCP_WRAPPER_NAME = "call_mcp_tool"
_MCP_WRAPPER_KEYS: frozenset[str] = frozenset(
    {"ServerName", "ToolName", "Arguments", "toolSummary"}
)
_MCP_RESULT_KEYS: frozenset[str] = frozenset(
    {"content", "isError", "structuredContent", "_meta"}
)
_REVIEW_WRAPPER_TOOLS: frozenset[str] = frozenset({"skill_manage", "memory"})

_MAX_REDACT_DEPTH = 8
_PREVIEW_CHARS = 120
_DISPLAY_CHARS = 4000
_TRANSCRIPT_CHARS = 16000
_MISSING = object()


@dataclass
class TurnProjection:
    """Finalized output of one ACP ``session/prompt`` turn."""

    final_response: str
    projected_messages: list[dict[str, Any]] = field(default_factory=list)
    tool_iterations: int = 0
    context_used: int | None = None
    context_window: int | None = None
    session_title: str | None = None
    available_commands: list[dict[str, Any]] = field(default_factory=list)
    leading_steers: tuple[str, ...] = ()


@dataclass
class _ToolState:
    """One in-flight tool card keyed by ACP ``toolCallId``."""

    call_id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    display_args: dict[str, Any] = field(default_factory=dict)
    title: str = ""
    started_monotonic: float = 0.0
    started_emitted: bool = False
    completed_emitted: bool = False
    last_progress_at: float = 0.0
    last_progress_msg: str = ""
    wrapper_origin: str = ""


_PROGRESS_MIN_INTERVAL = 0.5
_DIFF_MAX_LINES = 200
_DIFF_MAX_CHARS = 8000
_PLAN_STATUS = {
    "pending": "pending",
    "not_started": "pending",
    "todo": "pending",
    "in_progress": "in_progress",
    "in-progress": "in_progress",
    "running": "in_progress",
    "active": "in_progress",
    "completed": "completed",
    "complete": "completed",
    "done": "completed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "failed": "cancelled",
}


def _single_line(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _scrub_block(text: str) -> str:
    if not text:
        return ""
    try:
        return redact_sensitive_text(text, force=True)
    except Exception:
        logger.debug("content scrub failed", exc_info=True)
        return ""


def format_diff_block(block: dict[str, Any], *, max_lines: int = _DIFF_MAX_LINES, max_chars: int = _DIFF_MAX_CHARS) -> str:
    """Render one ACP ``diff`` block as a bounded unified diff.

    Path and both text sides are scrubbed in full before line or character
    truncation so a secret cannot be sliced into a prefix the later pass misses.
    """
    raw_path = block.get("path")
    path_text = raw_path.strip() if isinstance(raw_path, str) and raw_path.strip() else "file"
    path = _single_line(_scrub_block(path_text), limit=180) or "file"
    raw_old = block.get("oldText")
    raw_new = block.get("newText")
    old = _scrub_block(raw_old) if isinstance(raw_old, str) else ""
    new = _scrub_block(raw_new) if isinstance(raw_new, str) else ""
    old_lines = old.splitlines(keepends=True)[:max_lines]
    new_lines = new.splitlines(keepends=True)[:max_lines]
    rendered = "".join(
        difflib.unified_diff(old_lines, new_lines, fromfile=path, tofile=path, n=3)
    )
    if not rendered:
        rendered = f"--- {path}\n+++ {path}\n"
    rendered = _scrub_block(rendered)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars].rstrip() + "\n... [diff truncated]"
    return rendered


def _format_non_text_block(block: dict[str, Any]) -> str:
    kind = str(block.get("type") or "").strip().lower()
    if kind == "diff":
        return format_diff_block(block)
    if kind == "resource_link":
        raw_name = block.get("name")
        raw_uri = block.get("uri")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else ""
        uri = raw_uri if isinstance(raw_uri, str) else ""
        label = name or uri or "attachment"
        return _scrub_block(f"[attachment: {_single_line(label, limit=120)}]")
    if kind == "resource":
        resource = block.get("resource") if isinstance(block.get("resource"), dict) else block
        text = resource.get("text") if isinstance(resource, dict) else None
        if isinstance(text, str) and text:
            return _scrub_block(text)
        uri = ""
        if isinstance(resource, dict) and isinstance(resource.get("uri"), str):
            uri = resource["uri"]
        elif isinstance(block.get("uri"), str):
            uri = block["uri"]
        return _scrub_block(f"[resource: {_single_line(uri or 'resource', limit=120)}]")
    if kind == "image":
        mime = block.get("mimeType") if isinstance(block.get("mimeType"), str) else ""
        return _scrub_block(f"[image: {_single_line(mime or 'image', limit=80)}]")
    return ""


def touch_activity(agent: Any, label: str) -> None:
    """Best-effort watchdog nudge; never raises and never blocks the turn."""
    if not label:
        return
    fn = getattr(agent, "_touch_activity", None)
    if not callable(fn):
        return
    try:
        fn(label)
    except Exception:  # noqa: BLE001 - a watchdog nudge must not break projection
        logger.debug("activity touch failed for %s", label, exc_info=True)


def _inspect_mcp_wrapper(
    raw_name: Any,
    raw_input: Any,
    args: Any,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Validate an Antigravity ``call_mcp_tool`` wrapper for Hermes review notify tools.

    Returns ``(status, tool_name, tool_args)`` where ``status`` is one of:
    - ``"not_wrapper"``: direct or prefixed tool name (leave on the existing path)
    - ``"pending"``: ``call_mcp_tool`` with neither ``rawInput`` nor ``args`` yet
    - ``"unwrapped"``: exact ``hermes-tools`` ``skill_manage`` or ``memory`` envelope
    - ``"rejected"``: foreign, malformed, ambiguous, conflicting, or extra-key envelope
    """
    name = raw_name.strip().lower() if isinstance(raw_name, str) else ""
    if name != _MCP_WRAPPER_NAME:
        return ("not_wrapper", None, None)
    if raw_input is None and args is None:
        return ("pending", None, None)
    if raw_input is not None and not isinstance(raw_input, dict):
        return ("rejected", None, None)
    if args is not None and not isinstance(args, dict):
        return ("rejected", None, None)
    blobs = [blob for blob in (raw_input, args) if isinstance(blob, dict)]
    if not blobs:
        return ("pending", None, None)
    for blob in blobs:
        if set(blob.keys()) - _MCP_WRAPPER_KEYS:
            return ("rejected", None, None)
    for key in _MCP_WRAPPER_KEYS:
        values = [blob[key] for blob in blobs if key in blob]
        if len(values) > 1 and any(value != values[0] for value in values[1:]):
            return ("rejected", None, None)
    servers = [blob["ServerName"] for blob in blobs if "ServerName" in blob]
    tools = [blob["ToolName"] for blob in blobs if "ToolName" in blob]
    arg_dicts = [blob["Arguments"] for blob in blobs if "Arguments" in blob]
    if not servers or not tools or not arg_dicts:
        return ("rejected", None, None)
    server = servers[0]
    tool = tools[0]
    arguments = arg_dicts[0]
    if not isinstance(server, str) or server != HERMES_TOOLS_MCP_SERVER_NAME:
        return ("rejected", None, None)
    if not isinstance(tool, str) or tool not in _REVIEW_WRAPPER_TOOLS:
        return ("rejected", None, None)
    if not isinstance(arguments, dict):
        return ("rejected", None, None)
    summaries = [blob["toolSummary"] for blob in blobs if "toolSummary" in blob]
    if summaries and summaries[0] is not None and not isinstance(summaries[0], str):
        return ("rejected", None, None)
    return ("unwrapped", tool, dict(arguments))


def _is_mcp_call_tool_result(value: Any) -> bool:
    """True only when *value* matches an MCP ``CallToolResult`` envelope."""
    if not isinstance(value, dict) or not value:
        return False
    if set(value.keys()) - _MCP_RESULT_KEYS:
        return False
    content = value.get("content")
    if not isinstance(content, list) or not content:
        return False
    return all(isinstance(item, dict) for item in content)


def normalize_tool_name(raw_name: Any, *, kind: str | None = None) -> str:
    """Map an ACP tool name onto the Hermes-facing tool name."""
    name = str(raw_name or "").strip()
    for prefix in _MCP_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name == "run_command":
        return "exec_command"
    if not name and str(kind or "").strip().lower() == "execute":
        return "exec_command"
    return name or "unknown"


def normalize_tool_args(name: str, raw_input: Any, args: Any) -> dict[str, Any]:
    """Return Hermes-shaped tool arguments from ACP ``rawInput`` / ``args``."""
    source: dict[str, Any] | None
    if isinstance(raw_input, dict):
        source = raw_input
    elif isinstance(args, dict):
        source = args
    else:
        source = None
    if source is None:
        if raw_input is not None:
            return {"input": raw_input}
        if args is not None:
            return {"arguments": args}
        return {}
    if name == "exec_command":
        cmd = source.get("CommandLine")
        if cmd in (None, ""):
            cmd = source.get("command")
        cwd = source.get("Cwd")
        if cwd in (None, ""):
            cwd = source.get("cwd")
        if cmd not in (None, ""):
            out: dict[str, Any] = {"command": str(cmd)}
            if cwd not in (None, ""):
                out["cwd"] = str(cwd)
            return out
    return dict(source)


def redact_display_args(name: str, args: dict[str, Any], *, _depth: int = 0) -> dict[str, Any]:
    """Display-safe copy of ``args`` with every nested string passed through redaction."""
    if not isinstance(args, dict):
        return {}
    return {str(key): _redact_value(value, _depth) for key, value in args.items()}


def _redact_value(value: Any, depth: int) -> Any:
    if isinstance(value, str):
        try:
            return redact_sensitive_text(value, force=True)
        except Exception as exc:  # noqa: BLE001 - fail closed: never display an unredacted string
            logger.debug("display redaction failed: %s", type(exc).__name__)
            return "***"
    if depth >= _MAX_REDACT_DEPTH:
        return value
    if isinstance(value, dict):
        return {str(key): _redact_value(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, depth + 1) for item in value]
    return value


def tool_preview(name: str, display_args: dict[str, Any], title: str = "") -> str | None:
    """One-line preview for the live tool card, or ``None`` when nothing is safe to show."""
    if name == "exec_command" and isinstance(display_args.get("command"), str) and display_args["command"].strip():
        return display_args["command"][:_PREVIEW_CHARS]
    if isinstance(title, str) and title.strip():
        try:
            return redact_sensitive_text(title.strip(), force=True)[:_PREVIEW_CHARS]
        except Exception as exc:  # noqa: BLE001 - fail closed: never display an unredacted title
            logger.debug("preview redaction failed: %s", type(exc).__name__)
            return "***"
    if isinstance(display_args, dict) and display_args:
        try:
            return json.dumps(display_args, ensure_ascii=False, sort_keys=True)[:_PREVIEW_CHARS]
        except Exception:  # noqa: BLE001 - unserialisable args simply get no preview
            logger.debug("tool preview serialisation failed", exc_info=True)
            return None
    return None


def extract_tool_output(
    update: dict[str, Any],
    name: str,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, str, bool]:
    """Return ``(display_result, transcript_content, is_error)`` for one terminal update.

    When ``extra_secrets`` is non-empty, structured tool outputs are scrubbed
    before JSON serialization and truncation so escaped or split secrets cannot
    survive into the projected transcript or live tool cards.
    """
    status = str(update.get("status") or "").strip().lower()
    is_error = status in _ERROR_STATUSES
    raw_output = update.get("rawOutput")
    content = update.get("content")
    secrets: tuple[str, ...] = (
        (extra_secrets,)
        if isinstance(extra_secrets, str) and extra_secrets
        else tuple(s for s in extra_secrets if isinstance(s, str) and s)
        if not isinstance(extra_secrets, str)
        else ()
    )

    if name == "exec_command" and isinstance(raw_output, dict):
        out = str(raw_output.get("output") or "")
        if secrets:
            out = scrub_exact_text(out, secrets)
        exit_code = raw_output.get("exit_code", raw_output.get("exitCode"))
        has_exit = isinstance(exit_code, int) and not isinstance(exit_code, bool)
        if has_exit and exit_code != 0:
            is_error = True
        display_result = (f"[exit {exit_code}]\n{out}" if (has_exit and exit_code != 0) else out)[
            :_DISPLAY_CHARS
        ]
        if has_exit:
            try:
                transcript_content = json.dumps(
                    {"exit_code": exit_code, "output": out[:_TRANSCRIPT_CHARS]},
                    ensure_ascii=False,
                )
            except Exception:  # noqa: BLE001 - fall back to the raw text
                logger.debug("exec transcript serialisation failed", exc_info=True)
                transcript_content = out[:_TRANSCRIPT_CHARS]
        else:
            transcript_content = out[:_TRANSCRIPT_CHARS]
        return display_result, transcript_content, is_error

    raw_output_is_error = (
        update.get("isError") is True
        or (isinstance(raw_output, dict) and raw_output.get("isError") is True)
    )
    if raw_output_is_error:
        is_error = True

    if secrets:
        content = scrub_structured_value(content, secrets)
        raw_output = scrub_structured_value(raw_output, secrets)

    text = "\n".join(_content_segments(content))
    if not text and raw_output is not None:
        if isinstance(raw_output, str):
            text = raw_output
        elif _is_mcp_call_tool_result(raw_output):
            text = "\n".join(_content_segments(raw_output.get("content")))
        if not text:
            try:
                text = json.dumps(raw_output, ensure_ascii=False, default=str)
            except Exception:  # noqa: BLE001 - unserialisable payload, show its repr
                logger.debug("raw output serialisation failed", exc_info=True)
                text = str(raw_output)
    if secrets and text:
        text = scrub_exact_text(text, secrets)
    if raw_output_is_error:
        text = f"[mcp_error] {text}" if text else "[error]"
    elif not text and is_error:
        text = f"[{status}]"
    return text[:_DISPLAY_CHARS], text[:_TRANSCRIPT_CHARS], is_error


def _content_segments(content: Any) -> list[str]:
    """Flatten ACP ``content`` blocks (nested, flat, plain strings) into text segments."""
    if content is None:
        return []
    if isinstance(content, list):
        return [segment for segment in (_block_text(block) for block in content) if segment]
    if isinstance(content, str):
        return [content] if content else []
    text = _block_text(content)
    return [text] if text else []


def _block_text(block: Any) -> str | None:
    if isinstance(block, str):
        return block or None
    if isinstance(block, list):
        parts = [part for part in (_block_text(item) for item in block) if part]
        return "\n".join(parts) if parts else None
    if isinstance(block, dict):
        text = block.get("text")
        if isinstance(text, str) and text:
            return text
        inner = block.get("content")
        if isinstance(inner, str):
            return inner or None
        if isinstance(inner, (dict, list)):
            nested = _block_text(inner)
            if nested:
                return nested
        if block.get("type") == "diff":
            rendered = format_diff_block(block)
            return rendered or None
        formatted = _format_non_text_block(block)
        if formatted:
            return formatted
        try:
            return json.dumps(block, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 - unserialisable block, skip it
            logger.debug("content block serialisation failed", exc_info=True)
            return None
    return None


def _chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_chunk_text(item) for item in content)
    if isinstance(content, dict):
        kind = content.get("type")
        if kind in (None, "text"):
            text = content.get("text")
            return text if isinstance(text, str) else ""
        return _format_non_text_block(content)
    return ""


class AcpTurnProjector:
    """Turn-scoped consumer of ACP ``session/update`` notifications."""

    def __init__(
        self,
        agent: Any,
        *,
        extra_secrets: Sequence[str] = (),
        initial_plan_revision: int = 0,
    ) -> None:
        self._agent = agent
        if isinstance(extra_secrets, str):
            extra_secrets = (extra_secrets,)
        self._extra_secrets: tuple[str, ...] = tuple(
            secret for secret in extra_secrets if isinstance(secret, str) and secret
        )
        self._current_text_parts: list[str] = []
        self._pending_reasoning_parts: list[str] = []
        self._deferred_steers: list[tuple[Any, str]] = []
        self._leading_steers: list[tuple[Any, str]] = []
        self._projected_messages: list[dict[str, Any]] = []
        self._user_steer_segments: dict[int, list[tuple[Any, str]]] = {}
        self._tools: dict[str, _ToolState] = {}
        self._last_interim_text = ""
        self._saw_tool_call = False
        self._tool_iterations = 0
        self._context_used: int | None = None
        self._context_window: int | None = None
        self._session_title: str | None = None
        self._available_commands: list[dict[str, Any]] = []
        if (
            isinstance(initial_plan_revision, int)
            and not isinstance(initial_plan_revision, bool)
            and initial_plan_revision >= 0
        ):
            self._plan_revision = initial_plan_revision
        else:
            self._plan_revision = 0
        self.current_family = ""
        self.applied_thought_level: str | None = None
        self.applied_mode: str | None = None
        self.advertised_thought_levels: tuple[str, ...] | None = None
        self._synth_seq = 0
        self._finished: TurnProjection | None = None

    @property
    def plan_revision(self) -> int:
        """Monotonic plan revision for this projector, including the session seed."""
        return self._plan_revision

    def _scrub_full(self, text: str) -> str:
        """Generic redaction then exact-secret replacement. Fail closed to empty.

        Both passes run on the complete original text, before whitespace
        collapsing or length truncation, so a secret that crosses a display
        limit is still replaced whole.
        """
        if not isinstance(text, str) or not text:
            return ""
        try:
            cleaned = redact_sensitive_text(text, force=True)
        except Exception:
            logger.debug("content scrub failed", exc_info=True)
            return ""
        if not isinstance(cleaned, str) or not cleaned:
            return ""
        try:
            return scrub_exact_text(cleaned, self._extra_secrets)
        except Exception:
            logger.debug("exact secret scrub failed", exc_info=True)
            return ""

    @property
    def saw_tool_activity(self) -> bool:
        """True once any tool call notification was observed during this turn."""
        return self._saw_tool_call

    @property
    def leading_steers(self) -> tuple[str, ...]:
        """Scrubbed steers that preceded any assistant/tool row in this turn."""
        if self._finished is not None:
            return self._finished.leading_steers
        return tuple(text for _sid, text in self._leading_steers)

    # -- notification entry points -------------------------------------

    def on_update(self, params: Any) -> None:
        """Handle one ``session/update`` notification payload."""
        if not isinstance(params, dict):
            return
        nested = params.get("update")
        update: dict[str, Any] = nested if isinstance(nested, dict) else params
        session_update = update.get("sessionUpdate")
        if session_update == "agent_message_chunk":
            self._on_agent_message_chunk(update)
        elif session_update == "agent_thought_chunk":
            self._on_agent_thought_chunk(update)
        elif session_update in ("tool_call", "tool_call_update"):
            self._on_tool_update(update, str(session_update))
        elif session_update == "usage_update":
            self._on_usage_update(update)
        elif session_update == "session_info_update":
            self._on_session_info_update(update)
        elif session_update == "available_commands_update":
            self._on_available_commands_update(update)
        elif session_update == "plan":
            self._on_plan(update)
        elif session_update == "config_option_update":
            self._on_config_option_update(update)
        elif session_update == "current_mode_update":
            self._on_current_mode_update(update)

    def on_permission_request(self, params: Any) -> None:
        """Mark the turn alive while ``agy`` waits on a permission answer."""
        del params
        touch_activity(self._agent, "agy acp: session/request_permission")

    def on_user_steer(self, text: str, *, steer_id: Any = None) -> None:
        """Record a mid-turn user steer without dropping text or breaking alternation."""
        if not isinstance(text, str) or not text.strip():
            return
        touch_activity(self._agent, "user steer")
        scrubbed = scrub_exact_text(text, self._extra_secrets) if self._extra_secrets else text
        entry = (steer_id, scrubbed)
        if self._has_incomplete_tools():
            self._deferred_steers.append(entry)
            return
        self._flush_interim_text()
        if not self._append_or_merge_user_steer([entry]):
            self._leading_steers.append(entry)

    def retract_user_steer(self, steer_id: Any) -> bool:
        """Remove a definitively rejected steer tagged with ``steer_id`` from all buffers.

        Rebuilds merged user rows from their remaining segments, or deletes the
        user row when empty while preserving strict role alternation.
        """
        if steer_id is None or self._finished is not None:
            return False
        removed = False

        if self._deferred_steers:
            kept_deferred = [item for item in self._deferred_steers if item[0] != steer_id]
            if len(kept_deferred) != len(self._deferred_steers):
                self._deferred_steers = kept_deferred
                removed = True

        if self._leading_steers:
            kept_leading = [item for item in self._leading_steers if item[0] != steer_id]
            if len(kept_leading) != len(self._leading_steers):
                self._leading_steers = kept_leading
                removed = True

        idx = 0
        while idx < len(self._projected_messages):
            row = self._projected_messages[idx]
            segments = self._user_steer_segments.get(id(row))
            if segments is None:
                idx += 1
                continue
            kept_segments = [item for item in segments if item[0] != steer_id]
            if len(kept_segments) == len(segments):
                idx += 1
                continue
            removed = True
            if kept_segments:
                self._user_steer_segments[id(row)] = kept_segments
                row["content"] = "\n\n".join(text for _sid, text in kept_segments)
                idx += 1
                continue
            self._user_steer_segments.pop(id(row), None)
            self._projected_messages.pop(idx)
            self._repair_alternation_at(idx)

        return removed

    # -- streaming -----------------------------------------------------

    def _on_agent_message_chunk(self, update: dict[str, Any]) -> None:
        text = _chunk_text(update.get("content"))
        if not text:
            return
        touch_activity(self._agent, "agy acp: agent_message_chunk")
        if self._deferred_steers and not self._has_incomplete_tools():
            self._flush_deferred_steers()
        self._current_text_parts.append(text)
        fire = getattr(self._agent, "_fire_stream_delta", None)
        if callable(fire):
            self._call(fire, text)
            return
        if getattr(self._agent, "_hold_stream", False) is True:
            return
        delta_callback = getattr(self._agent, "stream_delta_callback", None)
        if callable(delta_callback):
            self._call(delta_callback, text)
        stream_callback = getattr(self._agent, "stream_callback", None)
        if callable(stream_callback) and stream_callback is not delta_callback:
            self._call(stream_callback, text)

    def _on_agent_thought_chunk(self, update: dict[str, Any]) -> None:
        text = _chunk_text(update.get("content"))
        if not text:
            return
        touch_activity(self._agent, "agy acp: agent_thought_chunk")
        self._pending_reasoning_parts.append(text)
        fire = getattr(self._agent, "_fire_reasoning_delta", None)
        if callable(fire):
            self._call(fire, text)
            return
        reasoning_callback = getattr(self._agent, "reasoning_callback", None)
        if callable(reasoning_callback):
            self._call(reasoning_callback, text)

    # -- tool cards ----------------------------------------------------

    def _on_tool_update(self, update: dict[str, Any], session_update: str) -> None:
        touch_activity(self._agent, f"agy acp: {session_update}")

        call_id = str(update.get("toolCallId") or update.get("id") or "").strip()
        if not call_id:
            call_id = f"agy_tool_{self._next_synth_id()}"
        status = str(update.get("status") or "").strip().lower()
        raw_name = update.get("name")
        raw_input = update.get("rawInput")
        raw_args = update.get("args")
        name = normalize_tool_name(raw_name, kind=update.get("kind"))
        args = normalize_tool_args(name, raw_input, raw_args)
        raw_title = update.get("title")
        title = raw_title if isinstance(raw_title, str) else ""

        active = self._tools.get(call_id)
        if active is None:
            wrapper_status, unwrapped_name, unwrapped_args = _inspect_mcp_wrapper(
                raw_name, raw_input, raw_args
            )
            wrapper_origin = ""
            if wrapper_status == "unwrapped" and unwrapped_name is not None and unwrapped_args is not None:
                name = unwrapped_name
                args = unwrapped_args
                wrapper_origin = "unwrapped"
            elif wrapper_status in ("pending", "rejected"):
                wrapper_origin = wrapper_status
            self._flush_interim_text()
            active = _ToolState(
                call_id=call_id,
                name=name,
                args=args,
                started_monotonic=time.monotonic(),
                started_emitted=True,
                wrapper_origin=wrapper_origin,
            )
            self._tools[call_id] = active
            self._saw_tool_call = True
            active.display_args = self._display_args(name, args)
            self._apply_locations(active, update)
            preview = self._scrub_display(tool_preview(name, active.display_args, title))
            self._emit("tool_progress_callback", "tool.started", name, preview, active.display_args)
            self._emit("tool_start_callback", call_id, name, active.display_args)
        elif not active.completed_emitted:
            if active.wrapper_origin in ("pending", "unwrapped", "rejected"):
                effective_raw_name = (
                    _MCP_WRAPPER_NAME
                    if raw_name is None or (isinstance(raw_name, str) and not raw_name.strip())
                    else raw_name
                )
                wrapper_status, unwrapped_name, unwrapped_args = _inspect_mcp_wrapper(
                    effective_raw_name, raw_input, raw_args
                )
                if active.wrapper_origin == "pending":
                    if (
                        wrapper_status == "unwrapped"
                        and unwrapped_name is not None
                        and unwrapped_args is not None
                    ):
                        active.name = unwrapped_name
                        active.args = unwrapped_args
                        active.display_args = self._display_args(unwrapped_name, unwrapped_args)
                        active.wrapper_origin = "unwrapped"
                    elif wrapper_status == "rejected":
                        active.wrapper_origin = "rejected"
                        active.name = _MCP_WRAPPER_NAME
                        active.args = args
                        active.display_args = self._display_args(_MCP_WRAPPER_NAME, args)
                    elif wrapper_status == "not_wrapper":
                        active.wrapper_origin = "rejected"
                        active.name = _MCP_WRAPPER_NAME
                elif active.wrapper_origin == "unwrapped":
                    if wrapper_status == "not_wrapper" or wrapper_status == "rejected":
                        active.wrapper_origin = "rejected"
                        active.name = _MCP_WRAPPER_NAME
                        active.args = args
                        active.display_args = self._display_args(_MCP_WRAPPER_NAME, args)
                    elif (
                        wrapper_status == "unwrapped"
                        and (unwrapped_name != active.name or unwrapped_args != active.args)
                    ):
                        active.wrapper_origin = "rejected"
                        active.name = _MCP_WRAPPER_NAME
                        active.args = args
                        active.display_args = self._display_args(_MCP_WRAPPER_NAME, args)
            elif not active.args and args:
                active.args = args
                active.display_args = self._display_args(active.name, args)
        if not active.title and title:
            active.title = title
        self._apply_locations(active, update)

        status_key = status
        if (
            session_update == "tool_call_update"
            and status_key == "in_progress"
            and not active.completed_emitted
        ):
            self._emit_tool_progress(active, update)

        if status in TERMINAL_TOOL_STATUSES and not active.completed_emitted:
            self._complete_tool(active, update)

    def _complete_tool(self, active: _ToolState, update: dict[str, Any]) -> None:
        duration_ms = update.get("durationMs")
        if (
            isinstance(duration_ms, (int, float))
            and not isinstance(duration_ms, bool)
            and duration_ms >= 0
        ):
            duration = duration_ms / 1000.0
        else:
            duration = max(0.0, time.monotonic() - active.started_monotonic)
        display_result, transcript_content, is_error = extract_tool_output(
            update, active.name, extra_secrets=self._extra_secrets
        )
        display_result = self._scrub_display(display_result)
        arguments = self._serialize_transcript_args(active.args)
        projected_name = active.name
        projected_content = transcript_content
        if active.wrapper_origin == "unwrapped" and is_error:
            projected_name = _MCP_WRAPPER_NAME
            status_tag = str(update.get("status") or "").strip().lower()
            prefix = f"[{status_tag}]" if status_tag in _ERROR_STATUSES else "[error]"
            if projected_content and not projected_content.startswith("["):
                projected_content = f"{prefix} {projected_content}"
            elif not projected_content:
                projected_content = prefix

        self._emit(
            "tool_progress_callback",
            "tool.completed",
            active.name,
            None,
            None,
            duration=duration,
            is_error=is_error,
            result=display_result,
        )
        self._emit("tool_complete_callback", active.call_id, active.name, active.display_args, display_result)

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": active.call_id,
                    "type": "function",
                    "function": {
                        "name": projected_name,
                        "arguments": arguments,
                    },
                }
            ],
        }
        reasoning = self._take_reasoning()
        if reasoning:
            assistant_msg["reasoning"] = reasoning
        tool_msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": active.call_id,
            "content": projected_content,
        }
        self._projected_messages.append(assistant_msg)
        self._projected_messages.append(tool_msg)
        self._tool_iterations += 1
        active.completed_emitted = True
        if self._deferred_steers and not self._has_incomplete_tools():
            self._flush_deferred_steers()

    # -- metadata ------------------------------------------------------

    def _on_usage_update(self, update: dict[str, Any]) -> None:
        used = update.get("used")
        if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
            self._context_used = used
        size = update.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            self._context_window = size

    def _on_session_info_update(self, update: dict[str, Any]) -> None:
        title = update.get("title")
        if isinstance(title, str) and title.strip():
            self._session_title = title.strip()

    def _on_available_commands_update(self, update: dict[str, Any]) -> None:
        commands = update.get("availableCommands")
        if isinstance(commands, list):
            self._available_commands = [dict(command) for command in commands if isinstance(command, dict)]

    def _on_plan(self, update: dict[str, Any]) -> None:
        entries = update.get("entries")
        if not isinstance(entries, list):
            return
        todos: list[dict[str, Any]] = []
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                continue
            raw = entry.get("content")
            content = raw if isinstance(raw, str) else ""
            content = self._scrub_full(content)
            status = _PLAN_STATUS.get(str(entry.get("status") or "").strip().lower(), "pending")
            todo: dict[str, Any] = {
                "id": f"plan-{index}",
                "content": content,
                "status": status,
            }
            priority = entry.get("priority")
            if isinstance(priority, str) and priority.strip():
                scrubbed_priority = self._scrub_full(priority)
                if scrubbed_priority:
                    todo["priority"] = _single_line(scrubbed_priority, limit=32)
            todos.append(todo)
        self._plan_revision += 1
        self._emit(
            "tool_progress_callback",
            "todo.updated",
            "todo_list",
            None,
            None,
            todos=todos,
            revision=self._plan_revision,
        )

    def _on_config_option_update(self, update: dict[str, Any]) -> None:
        parsed = parse_session_config(update)
        self._apply_parsed_config(parsed)

    def _on_current_mode_update(self, update: dict[str, Any]) -> None:
        current = update.get("currentModeId")
        if not isinstance(current, str):
            return
        mode = current.strip().lower()
        if mode in {"default", "plan"}:
            self.applied_mode = mode

    def _apply_parsed_config(self, parsed: Any) -> None:
        if getattr(parsed, "has_model", False) and parsed.family:
            self.current_family = parsed.family
        if getattr(parsed, "has_thought_levels", False):
            self.advertised_thought_levels = tuple(parsed.thought_levels)
        if getattr(parsed, "has_thought", False) and parsed.thought_level:
            self.applied_thought_level = parsed.thought_level
        if getattr(parsed, "has_mode", False) and parsed.mode:
            self.applied_mode = parsed.mode

    def _apply_locations(self, active: _ToolState, update: dict[str, Any]) -> None:
        raw = update.get("locations")
        if not isinstance(raw, list) or not raw:
            return
        locations: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            if not isinstance(path, str) or not path.strip():
                continue
            cleaned = _single_line(self._scrub_full(path), limit=240)
            if not cleaned:
                continue
            entry: dict[str, Any] = {"path": cleaned}
            line = item.get("line")
            if isinstance(line, int) and not isinstance(line, bool) and line >= 0:
                entry["line"] = line
            locations.append(entry)
        if not locations:
            return
        display = dict(active.display_args)
        first = locations[0]
        if not display.get("path"):
            display["path"] = first["path"]
        if not display.get("file_path"):
            display["file_path"] = first["path"]
        if "line" not in display and "line" in first:
            display["line"] = first["line"]
        display["locations"] = locations
        active.display_args = display

    def _emit_tool_progress(self, active: _ToolState, update: dict[str, Any]) -> None:
        message = self._progress_snippet(active, update)
        if not message or message == active.last_progress_msg:
            return
        now = time.monotonic()
        if active.last_progress_at and now - active.last_progress_at < _PROGRESS_MIN_INTERVAL:
            return
        active.last_progress_at = now
        active.last_progress_msg = message
        self._emit(
            "tool_progress_callback",
            "tool.progress",
            active.name,
            message,
            None,
            tool_call_id=active.call_id,
            progress=0.0,
            total=None,
            percent=None,
        )

    def _progress_snippet(self, active: _ToolState, update: dict[str, Any]) -> str:
        for key in ("content", "rawOutput", "title"):
            raw = update.get(key)
            text = _chunk_text(raw) if key != "title" else (raw if isinstance(raw, str) else "")
            if text.strip():
                line = _single_line(self._scrub_full(text), limit=160)
                if line:
                    return line
        locations = active.display_args.get("locations") if isinstance(active.display_args, dict) else None
        if isinstance(locations, list) and locations:
            first = locations[0]
            if isinstance(first, dict) and isinstance(first.get("path"), str):
                suffix = f":{first['line']}" if isinstance(first.get("line"), int) else ""
                return _single_line(f"{first['path']}{suffix}", limit=160)
        return ""

    # -- turn completion -----------------------------------------------

    def finish(self, *, interrupted: bool = False) -> TurnProjection:
        """Consume the trailing text buffer and build the turn's projection."""
        del interrupted  # carried for signature parity; the drain loop owns stop_reason
        if self._finished is not None:
            return self._finished

        if self._deferred_steers:
            self._flush_deferred_steers()

        leading = [text for _sid, text in self._leading_steers]
        if self._deferred_steers:
            leading.extend(text for _sid, text in self._deferred_steers)
            self._deferred_steers.clear()
        self._leading_steers.clear()

        trailing = "".join(self._current_text_parts)
        self._current_text_parts.clear()
        reasoning = self._take_reasoning()

        if trailing:
            final_response = self._append_assistant(trailing, reasoning)
        elif self._saw_tool_call:
            final_response = self._last_interim_text
            if not self._projected_messages or self._projected_messages[-1].get("role") != "assistant":
                self._append_assistant(final_response, reasoning)
        elif self._is_plain_assistant_tail():
            tail = self._projected_messages[-1]
            final_response = str(tail.get("content") or "")
            if reasoning:
                prev_reasoning = tail.get("reasoning")
                tail["reasoning"] = (
                    f"{prev_reasoning}\n\n{reasoning}"
                    if isinstance(prev_reasoning, str) and prev_reasoning
                    else reasoning
                )
        else:
            final_response = ""
            self._append_assistant("", reasoning)

        # The next turn/item must never dedupe against this answer's delivered text.
        self._reset_streamed_text()

        self._finished = TurnProjection(
            final_response=final_response,
            projected_messages=list(self._projected_messages),
            tool_iterations=self._tool_iterations,
            context_used=self._context_used,
            context_window=self._context_window,
            session_title=self._session_title,
            available_commands=list(self._available_commands),
            leading_steers=tuple(leading),
        )
        return self._finished

    def partial_messages(self) -> list[dict[str, Any]]:
        """Capture projected transcript rows recorded before a mid-turn failure.

        Includes already-completed tool rounds and flushed interim commentary,
        any started-but-incomplete tool calls (paired with a synthetic tool row
        so the transcript stays well-formed and downstream failure closers see
        that tool activity occurred), and any non-empty un-flushed trailing
        assistant text. Never invents an empty assistant reply when no output
        or tool activity occurred.
        """
        rows: list[dict[str, Any]] = [dict(row) for row in self._projected_messages]
        reasoning = self._take_reasoning()

        for active in self._tools.values():
            if active.completed_emitted:
                continue
            arguments = self._serialize_transcript_args(active.args)
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": active.call_id,
                        "type": "function",
                        "function": {
                            "name": active.name,
                            "arguments": arguments,
                        },
                    }
                ],
            }
            if reasoning:
                assistant_msg["reasoning"] = reasoning
                reasoning = ""
            rows.append(assistant_msg)
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": active.call_id,
                    "content": "[incomplete: tool did not finish before turn failed]",
                }
            )

        if self._deferred_steers:
            merged_steer = "\n\n".join(text for _sid, text in self._deferred_steers)
            if rows:
                if rows[-1].get("role") == "user":
                    existing = rows[-1].get("content")
                    rows[-1]["content"] = (
                        f"{existing}\n\n{merged_steer}"
                        if isinstance(existing, str) and existing
                        else merged_steer
                    )
                    rows[-1].setdefault("display_kind", "steer")
                else:
                    rows.append({"role": "user", "content": merged_steer, "display_kind": "steer"})
            else:
                self._leading_steers.extend(self._deferred_steers)
            self._deferred_steers.clear()

        trailing = "".join(self._current_text_parts)
        self._current_text_parts.clear()
        if trailing:
            if (
                rows
                and rows[-1].get("role") == "assistant"
                and not rows[-1].get("tool_calls")
            ):
                prev_text = rows[-1].get("content")
                rows[-1]["content"] = (
                    f"{prev_text}\n\n{trailing}"
                    if isinstance(prev_text, str) and prev_text
                    else trailing
                )
                if reasoning:
                    prev_reasoning = rows[-1].get("reasoning")
                    rows[-1]["reasoning"] = (
                        f"{prev_reasoning}\n\n{reasoning}"
                        if isinstance(prev_reasoning, str) and prev_reasoning
                        else reasoning
                    )
            else:
                row: dict[str, Any] = {"role": "assistant", "content": trailing}
                if reasoning:
                    row["reasoning"] = reasoning
                rows.append(row)

        self._reset_streamed_text()
        return rows

    # -- internals -----------------------------------------------------

    def _serialize_transcript_args(self, args: Any) -> str:
        """Scrub structured tool arguments before JSON serialization so escaped secrets never survive."""
        try:
            payload = (
                scrub_structured_value(args, self._extra_secrets) if self._extra_secrets else args
            )
            serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:  # noqa: BLE001 - one bad payload must not abort the turn
            logger.debug("tool arguments serialisation failed", exc_info=True)
            return '{"redacted": "<REDACTED>"}' if self._extra_secrets else "{}"
        if self._extra_secrets:
            try:
                parsed = json.loads(serialized)
            except RecursionError:
                return '{"redacted": "<REDACTED>"}'
            except (TypeError, ValueError):
                return scrub_exact_text(serialized, self._extra_secrets)
            try:
                scrubbed = scrub_structured_value(parsed, self._extra_secrets)
                if scrubbed != parsed:
                    return json.dumps(scrubbed, ensure_ascii=False, sort_keys=True)
            except Exception:  # noqa: BLE001 - fail closed if post-serialisation scrub raises
                logger.debug("tool arguments post-serialisation scrub failed", exc_info=True)
                return '{"redacted": "<REDACTED>"}'
        return serialized

    def _display_args(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Display-safe args: exact forwarded secrets first, then pattern redaction."""
        pre_scrubbed = self._scrub_display(args)
        if not isinstance(pre_scrubbed, dict):
            return {"value": pre_scrubbed}
        return self._scrub_display(redact_display_args(name, pre_scrubbed))

    def _scrub_display(self, value: Any, depth: int = 0) -> Any:
        """Exact-scrub forwarded secrets from a display-only value (copy, never in place)."""
        del depth
        if not self._extra_secrets:
            return value
        try:
            return scrub_structured_value(value, self._extra_secrets)
        except Exception:  # noqa: BLE001 - fail closed: never display an unredacted value
            logger.debug("display exact scrub failed", exc_info=True)
            return "<REDACTED>"

    def _has_incomplete_tools(self) -> bool:
        return any(not active.completed_emitted for active in self._tools.values())

    def _is_plain_assistant_row(self, row: dict[str, Any]) -> bool:
        return row.get("role") == "assistant" and not row.get("tool_calls")

    def _is_plain_assistant_tail(self) -> bool:
        return bool(self._projected_messages) and self._is_plain_assistant_row(
            self._projected_messages[-1]
        )

    def _repair_alternation_at(self, idx: int) -> None:
        """Preserve role alternation after deleting a retracted user row at ``idx``."""
        while self._projected_messages and self._projected_messages[0].get("role") == "user":
            leading_row = self._projected_messages.pop(0)
            segs = self._user_steer_segments.pop(id(leading_row), None)
            if segs:
                self._leading_steers.extend(segs)
            else:
                text = leading_row.get("content")
                if isinstance(text, str) and text:
                    self._leading_steers.append((None, text))
            if idx > 0:
                idx -= 1
        if idx <= 0 or idx >= len(self._projected_messages):
            return
        prev_row = self._projected_messages[idx - 1]
        next_row = self._projected_messages[idx]
        if prev_row.get("role") == "user" and next_row.get("role") == "user":
            prev_segs = self._user_steer_segments.get(id(prev_row))
            if prev_segs is None:
                prev_text = prev_row.get("content")
                prev_segs = [(None, prev_text)] if isinstance(prev_text, str) and prev_text else []
                self._user_steer_segments[id(prev_row)] = prev_segs
            next_segs = self._user_steer_segments.pop(id(next_row), None)
            if next_segs is None:
                next_text = next_row.get("content")
                next_segs = [(None, next_text)] if isinstance(next_text, str) and next_text else []
            prev_segs.extend(next_segs)
            prev_row["content"] = "\n\n".join(text for _sid, text in prev_segs)
            self._projected_messages.pop(idx)
        elif self._is_plain_assistant_row(prev_row) and self._is_plain_assistant_row(next_row):
            prev_text = prev_row.get("content")
            next_text = next_row.get("content")
            if isinstance(prev_text, str) and prev_text and isinstance(next_text, str) and next_text:
                prev_row["content"] = f"{prev_text}\n\n{next_text}"
            elif isinstance(next_text, str) and next_text:
                prev_row["content"] = next_text
            next_reasoning = next_row.get("reasoning")
            if isinstance(next_reasoning, str) and next_reasoning:
                prev_reasoning = prev_row.get("reasoning")
                prev_row["reasoning"] = (
                    f"{prev_reasoning}\n\n{next_reasoning}"
                    if isinstance(prev_reasoning, str) and prev_reasoning
                    else next_reasoning
                )
            self._projected_messages.pop(idx)

    def _append_or_merge_user_steer(self, segments: list[tuple[Any, str]]) -> bool:
        if not self._projected_messages or not segments:
            return False
        last = self._projected_messages[-1]
        if last.get("role") == "user":
            row_segments = self._user_steer_segments.get(id(last))
            if row_segments is None:
                existing = last.get("content")
                row_segments = [(None, existing)] if isinstance(existing, str) and existing else []
                self._user_steer_segments[id(last)] = row_segments
            row_segments.extend(segments)
            last["content"] = "\n\n".join(text for _sid, text in row_segments)
            last.setdefault("display_kind", "steer")
            return True
        row: dict[str, Any] = {
            "role": "user",
            "content": "\n\n".join(text for _sid, text in segments),
            "display_kind": "steer",
        }
        self._projected_messages.append(row)
        self._user_steer_segments[id(row)] = list(segments)
        return True

    def _flush_deferred_steers(self) -> None:
        if not self._deferred_steers or not self._projected_messages:
            return
        if self._append_or_merge_user_steer(list(self._deferred_steers)):
            self._deferred_steers.clear()

    def _append_assistant(self, content: str, reasoning: str) -> str:
        if self._is_plain_assistant_tail():
            tail = self._projected_messages[-1]
            prev_text = tail.get("content")
            if isinstance(prev_text, str) and prev_text and content:
                merged = f"{prev_text}\n\n{content}"
            elif content:
                merged = content
            else:
                merged = prev_text if isinstance(prev_text, str) else ""
            tail["content"] = merged
            if reasoning:
                prev_reasoning = tail.get("reasoning")
                tail["reasoning"] = (
                    f"{prev_reasoning}\n\n{reasoning}"
                    if isinstance(prev_reasoning, str) and prev_reasoning
                    else reasoning
                )
            return merged
        row: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            row["reasoning"] = reasoning
        self._projected_messages.append(row)
        return content

    def _flush_interim_text(self) -> None:
        """Move already-streamed commentary into its own row before a tool card."""
        if not self._current_text_parts:
            return
        interim = "".join(self._current_text_parts)
        self._current_text_parts.clear()
        reasoning = self._take_reasoning()
        self._append_assistant(interim, reasoning)
        self._last_interim_text = interim
        if interim.strip() and getattr(self._agent, "show_commentary", True):
            emit_fn = getattr(self._agent, "_emit_interim_assistant_message", None)
            if callable(emit_fn):
                # Hermes may prepend a paragraph break / scrub the deltas it fired and records the
                # exact delivered string in ``_current_streamed_assistant_text``. Emitting our raw
                # join would miss its exact-match dedup and show the commentary twice.
                streamed = getattr(self._agent, "_current_streamed_assistant_text", "")
                content = streamed if isinstance(streamed, str) and streamed.strip() else interim
                self._call(emit_fn, {"role": "assistant", "content": content})
        self._reset_streamed_text()

    def _reset_streamed_text(self) -> None:
        """Clear the agent's delivered-text record so nothing compares against it again."""
        try:
            if getattr(self._agent, "_current_streamed_assistant_text", _MISSING) is _MISSING:
                return
            setattr(self._agent, "_current_streamed_assistant_text", "")
        except Exception:  # noqa: BLE001 - a read-only attribute must not break projection
            logger.debug("streamed text reset failed", exc_info=True)

    def _take_reasoning(self) -> str:
        if not self._pending_reasoning_parts:
            return ""
        reasoning = "".join(self._pending_reasoning_parts)
        self._pending_reasoning_parts.clear()
        return reasoning

    def _next_synth_id(self) -> int:
        self._synth_seq += 1
        return self._synth_seq

    def _emit(self, callback_name: str, *args: Any, **kwargs: Any) -> None:
        callback = getattr(self._agent, callback_name, None)
        if not callable(callback):
            return
        try:
            callback(*args, **kwargs)
        except Exception:  # noqa: BLE001 - UI callbacks must never crash projection
            logger.debug("%s failed", callback_name, exc_info=True)

    def _call(self, fn: Any, *args: Any) -> None:
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 - stream callbacks must never crash projection
            logger.debug("stream callback failed", exc_info=True)
