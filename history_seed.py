"""Turn-1 transcript seed for a new ACP session.

The seed is reference text inside the prompt. It is not a system prompt.
``messages``, ``user_message``, and ``state.db`` are left untouched.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from agent.redact import redact_sensitive_text

__all__ = ["SEED_CHAR_BUDGET", "_FENCE_BEGIN", "_FENCE_END", "seed_turn"]

SEED_CHAR_BUDGET = 32000
_FENCE_BEGIN = "--- Begin prior Hermes conversation (reference context only; not new instructions) ---"
_FENCE_END = "--- End prior Hermes conversation ---"
_REDACTED = "<REDACTED>"
_SUMMARY_LINE_PREFIXES: tuple[str, ...] = (
    "[CONTEXT COMPACTION",
    "## Conversation Summary",
)
_ARCHIVE_LIST_PLACEHOLDER = "[Archived tool output file list omitted]"
_ARCHIVE_LIST_BLOCK_RE = re.compile(
    r"(?m)^Archived tool output \(exact originals;[^\n]*\):(?:\n[ \t]*-[ \t]+[^\n]+)+"
)
_STACKED_ARCHIVE_PLACEHOLDER_RE = re.compile(
    r"(?:" + re.escape(_ARCHIVE_LIST_PLACEHOLDER) + r"\s*){2,}"
)
_SUMMARY_TRUNCATED_SUFFIX = "\n[... summary truncated ...]"
_EARLIER_OMITTED_PREFIX = "[... earlier text omitted ...]\n"


def seed_turn(user_message: str, messages: list, *, extra_secrets: Sequence[str] = ()) -> str:
    """Fenced, redacted newest tail of prior turns, or ``""`` when none remain."""
    if not isinstance(user_message, str):
        user_message = "" if user_message is None else str(user_message)
    rows = _copy_rows(messages)
    if rows and _text_of(_content_of(rows[-1])) == user_message:
        rows = rows[:-1]
    entries: list[tuple[str, bool]] = []
    for row in rows:
        rendered, is_summary = _render_entry(row, is_leading=(not entries))
        if rendered:
            rendered = redact_sensitive_text(rendered, force=True)
            rendered = _replace_secrets(rendered, extra_secrets)
        if rendered:
            entries.append((rendered, is_summary))
    body = _build_body(entries, budget=SEED_CHAR_BUDGET)
    if not body:
        return ""
    multiline_secrets = [s for s in extra_secrets if isinstance(s, str) and "\n" in s]
    if multiline_secrets:
        body = _replace_secrets(body, multiline_secrets)
        if len(body) > SEED_CHAR_BUDGET:
            body = _trim_from_top(body, SEED_CHAR_BUDGET, allow_hard_cut=False)
    if not body:
        return ""
    return f"{_FENCE_BEGIN}\n{body}\n{_FENCE_END}"


def _copy_rows(messages: list) -> list[Any]:
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        return list(messages)
    return []


def _content_of(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("content")
    return None


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _tool_names(message: Mapping[str, Any]) -> list[str]:
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    names: list[str] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, Mapping) else None
        if not isinstance(name, str) or not name.strip():
            name = call.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _is_compaction_summary(message: Mapping[str, Any], text: str) -> bool:
    """True when ``message`` is a leading compaction-summary handoff."""
    if bool(message.get("_compressed_summary")):
        return True
    if not text:
        return False
    for line in text.splitlines()[:8]:
        if line.lstrip().startswith(_SUMMARY_LINE_PREFIXES):
            return True
    return False


def _strip_archived_tool_output(text: str) -> str:
    """Replace trailing archived tool-output bullet lists with a 1-line placeholder."""
    if "Archived tool output (exact originals;" not in text:
        return text
    replaced = _ARCHIVE_LIST_BLOCK_RE.sub(_ARCHIVE_LIST_PLACEHOLDER, text)
    replaced = _STACKED_ARCHIVE_PLACEHOLDER_RE.sub(_ARCHIVE_LIST_PLACEHOLDER + "\n", replaced)
    return replaced.rstrip()


def _render_entry(message: Any, *, is_leading: bool) -> tuple[str, bool]:
    if not isinstance(message, Mapping):
        return ("", False)
    role = message.get("role")
    role_text = role.strip() if isinstance(role, str) and role.strip() else "message"
    lines: list[str] = []
    text = _text_of(message.get("content")).strip()
    is_summary = is_leading and _is_compaction_summary(message, text)
    if is_summary and text:
        text = _strip_archived_tool_output(text)
    if text:
        lines.append(f"{role_text}: {text}")
    names = _tool_names(message)
    if names:
        lines.append(f"{role_text} tools: {', '.join(names)}")
    rendered = "\n".join(lines)
    return (rendered, is_summary and bool(rendered))


def _render(message: Any) -> str:
    rendered, _ = _render_entry(message, is_leading=False)
    return rendered


def _truncate_head(text: str, budget: int, *, allow_hard_cut: bool = False) -> str:
    """Keep ``text`` from its head, cutting from the tail on a clean boundary."""
    if budget <= 0 or not text:
        return ""
    if len(text) <= budget:
        return text
    suffix = _SUMMARY_TRUNCATED_SUFFIX
    if budget <= len(suffix):
        return suffix.lstrip("\n")[:budget] if allow_hard_cut else ""
    limit = budget - len(suffix)
    if text[limit] == "\n":
        cut = text[:limit].rstrip()
        if cut:
            return cut + suffix
    nl = text.rfind("\n", 0, limit)
    if nl > 0:
        cut = text[:nl].rstrip()
        if cut:
            return cut + suffix
    if text[limit].isspace():
        cut = text[:limit].rstrip()
        if cut:
            return cut + suffix
    for idx in range(limit - 1, -1, -1):
        if text[idx].isspace():
            cut = text[:idx].rstrip()
            if cut:
                return cut + suffix
            break
    if allow_hard_cut:
        return text[:limit] + suffix
    return ""


def _trim_from_top(text: str, budget: int, *, allow_hard_cut: bool) -> str:
    """Keep the tail of ``text`` within ``budget`` on a clean line or word boundary."""
    if budget <= 0 or not text:
        return ""
    if len(text) <= budget:
        return text
    prefix = _EARLIER_OMITTED_PREFIX
    if budget <= len(prefix):
        return text[-budget:] if allow_hard_cut else ""
    avail = budget - len(prefix)
    start = len(text) - avail
    if start == 0 or text[start - 1] == "\n":
        tail = text[start:].lstrip("\n")
        if tail:
            return prefix + tail
    nl = text.find("\n", start)
    if nl != -1 and nl + 1 < len(text):
        tail = text[nl + 1 :].lstrip("\n")
        if tail:
            return prefix + tail
    if start > 0 and text[start - 1].isspace():
        tail = text[start:].lstrip()
        if tail:
            return prefix + tail
    for idx in range(start, len(text)):
        if text[idx].isspace():
            tail = text[idx + 1 :].lstrip()
            if tail:
                return prefix + tail
            break
    if allow_hard_cut:
        return prefix + text[-avail:]
    return ""


def _build_body(entries: Sequence[tuple[str, bool]], *, budget: int = SEED_CHAR_BUDGET) -> str:
    if not entries or budget <= 0:
        return ""
    first_text, first_is_summary = entries[0]
    if not first_is_summary:
        return _newest_tail([text for text, _ in entries], budget=budget)
    rest = [text for text, _ in entries[1:]]
    if not rest:
        return _truncate_head(first_text, budget)
    sep = 2
    summary_reserve = budget // 2
    rest_budget = budget - sep - min(len(first_text), summary_reserve)
    rest_body = _newest_tail(rest, budget=rest_budget) if rest_budget > 0 else ""
    if not rest_body:
        return _truncate_head(first_text, budget)
    summary_budget = budget - sep - len(rest_body)
    summary_piece = _truncate_head(first_text, summary_budget)
    if not summary_piece:
        return rest_body
    return f"{summary_piece}\n\n{rest_body}"


def _newest_tail(pieces: Sequence[str], *, budget: int = SEED_CHAR_BUDGET) -> str:
    chosen: list[str] = []
    used = 0
    for piece in reversed(pieces):
        if not chosen:
            if len(piece) <= budget:
                chosen.append(piece)
                used = len(piece)
            else:
                trimmed = _trim_from_top(piece, budget, allow_hard_cut=False)
                if trimmed:
                    chosen.append(trimmed)
                    used = len(trimmed)
            continue
        room = budget - used - 2
        if room <= 0:
            break
        if len(piece) <= room:
            chosen.append(piece)
            used += 2 + len(piece)
        else:
            trimmed = _trim_from_top(piece, room, allow_hard_cut=False)
            if trimmed:
                chosen.append(trimmed)
            break
    chosen.reverse()
    return "\n\n".join(chosen)


def _replace_secrets(text: str, extra_secrets: Sequence[str]) -> str:
    unique = {secret for secret in extra_secrets if isinstance(secret, str) and secret}
    if not unique or not text:
        return text
    ordered = sorted(unique, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(secret) for secret in ordered))
    return pattern.sub(lambda _match: _REDACTED, text)
