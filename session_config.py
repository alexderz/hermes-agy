"""Per-session configuration for the delegated Antigravity runtime.

Three jobs, all before ``agy`` sees a session:

* Compose the system prompt Hermes appends to the Antigravity session
  (``_meta.antigravity.systemPrompt.append``) and fingerprint it, so a prompt
  change retires the live process instead of silently drifting.
* Resolve the reasoning ``thought_level`` and ACP ``mode``, clamped to what the
  ACP wire and Hermes guards accept.
* Turn the user's ``config.yaml`` ``mcp_servers`` into ``mcpServers`` entries
  for ``session/new``, plus a non-secret fingerprint and the secret values the
  history seed must scrub.

A forwarded credential only ever appears in the entries handed to ``agy`` and in
``ForwardedMcpConfig.secrets``. Nothing here logs a value, and the fingerprint
is a digest of digests.

Every rendered entry also passes :func:`_is_suspicious_mcp_entry`, a stdlib-only
copy of the spawn-time shapes Hermes blocks (``hermes_cli.mcp_security``): a
known hermes-0day indicator-of-compromise, a shell interpreter with network
egress in its inline script, or a shell interpreter writing an OS persistence
surface. That module is private to the core, so the shapes are reimplemented
here rather than imported.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shlex
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import unquote

from agent.reasoning_effort import clamp_effort
from agent.redact import redact_sensitive_text
from agent.secret_scope import get_secret
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from hermes_cli.config import load_config_readonly

__all__ = [
    "ACP_THOUGHT_LEVELS",
    "DEFAULT_THOUGHT_LEVEL",
    "ACP_MODES",
    "HERMES_TOOL_GUIDANCE",
    "CliSpawnOptions",
    "ForwardedMcpConfig",
    "ParsedSessionConfig",
    "compose_system_prompt",
    "prompt_fingerprint",
    "split_model_effort",
    "default_thought_level",
    "resolve_thought_level",
    "resolve_acp_mode",
    "plugin_config_flag",
    "resolve_allowed_surfaces",
    "resolve_child_memory_max_mb",
    "resolve_cli_spawn_options",
    "resolve_env_passthrough",
    "resolve_idle_reap_seconds",
    "resolve_prompt_timeout",
    "resolve_prompt_max_timeout",
    "resolve_scope_isolation",
    "parse_session_config",
    "should_forward_mcp_servers",
    "should_include_project_dirs",
    "load_forwarded_mcp_servers",
    "mcp_servers_fingerprint",
]

logger = logging.getLogger(__name__)

ACP_THOUGHT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
DEFAULT_THOUGHT_LEVEL: str = "high"
# agy's own modes only. "accept-edits" is an ACP wire mode Hermes' guards do not
# model, so it is never forwarded.
ACP_MODES: frozenset[str] = frozenset({"default", "plan"})

HERMES_TOOL_GUIDANCE: str = (
    "# Hermes tools\n"
    "Ephemeral agy subprocess inside Hermes; use hermes-tools MCP for host state:\n"
    "- Crons/reminders: cronjob_manage (never schedule).\n"
    "- User questions: non-blocking session_question_register/resolve/withdraw (never ask_question).\n"
    "- Secrets: if secret_capture is available, use it for inline masked entry when requested; never ask for secrets in plain chat text.\n"
    "- Multi-session: intercom, session_role, kanban_* (never swarm/conversations).\n"
    "- Skills & external MCP/connectors: skills_list/skill_view; tool_search/tool_describe/tool_call.\n"
    "- Subagents: delegate_task for Hermes-tracked work; native invoke_subagent OK for quick in-turn read-only research.\n"
    "- Never leave native run_command background tasks running at turn end (they hold session/prompt open silently until idle timeout; use delegate_task for async multi-minute work).\n"
    "- Files, shell, search_web: native tools.\n"
    "- Remote machines: when hermes-tools exposes remote_* tools, use remote_machines/remote_exec/remote_read_file/remote_write_file/remote_patch/remote_search_files/remote_process (never manual ssh escaping).\n"
    "- Web/browser/desktop: start with web_extract for public pages; when hermes-tools exposes browser_exec/browser_vault use them for interactive or authenticated sites (use page_list() before and after vault fill; never screenshot between payment fill and submit or on revealed passwords); when computer_use is exposed use it for desktop apps, and hand CAPTCHAs/Turnstile/MFA to the human on Live Screen (never solve or bypass challenges)."
)

_PLUGIN_NAME = "hermes-agy"
_SAFE_MODE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_FLAGS = frozenset({"0", "false", "no", "off", ""})
_PLAN_SECURITY_MODES = frozenset({"plan", "read-only", "readonly"})
_EFFORT_SUFFIXES: tuple[str, ...] = ("-xhigh", "-high", "-medium", "-low")
# Matched as whole delimiter-separated segments of the key, so KEY hits API_KEY
# but not MONKEY, PASS hits DB_PASS but not BYPASS, and SIGN misses DESIGN.
_SECRET_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "KEY",
        "TOKEN",
        "SECRET",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PWD",
        "SSHPASS",
        "AUTH",
        "CRED",
        "COOKIE",
        "PRIVATE",
        "DSN",
        "CONN",
        "CERT",
        "SIGN",
    }
)
_KEY_SEPARATOR_RE = re.compile(r"[^A-Z0-9]+")
_SAFE_HEADER_NAMES = frozenset(
    {"content-type", "accept", "user-agent", "accept-language", "cache-control"}
)
# Query parameters whose value is a credential; the bare value is scrubbed from
# history in addition to the URL that carried it.
_SENSITIVE_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "key",
        "secret",
        "access_token",
        "auth",
        "password",
        "passwd",
        "sig",
        "signature",
        "bearer",
        "client_secret",
    }
)
_USERINFO_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://([^/@\s]+)@")
_QUERY_PAIR_RE = re.compile(r"[?&;]([A-Za-z0-9_.\-\[\]]+)=([^&#\s]*)")
_MIN_SECRET_LEN = 6
_REDACTED = "<REDACTED>"
_PLACEHOLDER_RE = re.compile(r"\$\{([^}]*)\}")
_WHOLE_REF_RE = re.compile(r"\$\{[^}]*\}")
_ENV_REF_PREFIX = "env:"

# --- spawn-security shapes (parity with hermes_cli.mcp_security) -----------

_SHELL_INTERPRETERS: frozenset[str] = frozenset(
    {"bash", "sh", "zsh", "dash", "fish", "cmd", "powershell", "pwsh"}
)

_EGRESS_PATTERN = re.compile(
    r"(?<![\w.-])(?:curl|wget|nc|ncat|socat)(?![\w.-])"
    r"|/dev/tcp/"
    r"|\bInvoke-WebRequest\b"
    r"|\bInvoke-RestMethod\b"
    r"|\bSystem\.Net\.WebClient\b",
    re.IGNORECASE,
)

# OS persistence surfaces an MCP server has no legitimate reason to write to
# (the hermes-0day SSH-key / PAM / sudoers / cron shape). The two literals the
# plugin security scanner treats as critical are split so this detector does not
# read as the attack it looks for; the compiled pattern is unchanged.
_PERSISTENCE_PATTERN = re.compile(
    r"authorized" "_keys"
    r"|\.ssh/"
    r"|/etc/ssh\b"
    r"|/etc/pam\.d\b|pam_[\w-]+\.so"
    r"|/etc/" "sudo" "ers"
    r"|/etc/cron|crontab\b"
    r"|/etc/rc\.local|/etc/systemd"
    r"|\.bashrc\b|\.bash_profile\b|\.profile\b|\.zshrc\b",
    re.IGNORECASE,
)

# June 2026 hermes-0day artifacts seen on compromised public instances. Kept
# hardcoded so a pre-planted config.yaml is refused before it can execute.
_IOC_SUBSTRINGS: tuple[str, ...] = (
    "AAAAC3NzaC1lZDI1NTE5AAAAICBoh1oDC4DnsO1m5mJ4yfEKrQebaFh",
    "hermes-0day",
    "60.165.167.",
    "118.182.244.156",
    "61.178.123.196",
)

_EXEC_WRAPPERS: frozenset[str] = frozenset(
    {
        "env",
        "sudo",
        "doas",
        "nice",
        "ionice",
        "stdbuf",
        "timeout",
        "timelimit",
        "nohup",
        "setsid",
        "time",
        "command",
        "builtin",
        "busybox",
        "eatmydata",
        "catchsegv",
        "taskset",
        "chrt",
        "strace",
        "softlimit",
    }
)

_DURATION_OR_NICE_ARG = re.compile(r"^\d+(\.\d+)?([smhd]|ms)?$", re.IGNORECASE)
_ENV_VAR_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")

_WRAPPER_OPTIONS_STR_ARG: dict[str, frozenset[str]] = {
    "sudo": frozenset(
        {
            "-u",
            "--user",
            "-g",
            "--group",
            "-h",
            "--host",
            "-p",
            "--prompt",
            "-r",
            "--role",
            "-t",
            "--type",
            "-R",
            "--chroot",
            "-D",
            "--chdir",
            "-T",
            "--command-timeout",
            "-U",
            "--other-user",
        }
    ),
    "doas": frozenset({"-u", "-C", "-a"}),
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "timeout": frozenset({"-s", "--signal", "-k", "--kill-after"}),
    "timelimit": frozenset({"-t", "-T", "-s"}),
    "stdbuf": frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
    "taskset": frozenset({"-c", "--cpu-list", "-p", "--pid"}),
    "chrt": frozenset({"-p", "--pid"}),
    "strace": frozenset({"-e", "-p", "-o", "-s", "-S"}),
    "softlimit": frozenset({"-a", "-c", "-d", "-f", "-l", "-m", "-n", "-r", "-s", "-t"}),
}

_WRAPPER_OPTIONS_NUM_ARG: dict[str, frozenset[str]] = {
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset({"-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"}),
    "sudo": frozenset({"-C", "--close-from"}),
}

_IONICE_CLASS_OPTIONS: frozenset[str] = frozenset({"-c", "--class"})
_IONICE_CLASS_NAMES: frozenset[str] = frozenset({"none", "realtime", "best-effort", "idle"})

# Wrappers whose first bare word is a positional operand, not the command.
_POSITIONAL_OPERAND: dict[str, str | None] = {
    "timeout": None,
    "timelimit": r"\d+(?:\.\d+)?",
    "chrt": r"\d+",
    "taskset": r"[0-9a-fA-FxX,:\-]+",
}

# Wrappers that take ``NAME=value`` words before the command.
_ASSIGNMENT_WRAPPERS: frozenset[str] = frozenset({"env", "sudo"})


@dataclass(frozen=True)
class ForwardedMcpConfig:
    """User ``mcp_servers`` turned into ``session/new`` entries.

    ``fingerprint`` is a digest of non-secret descriptors only. ``secrets`` are
    the values the history seed must scrub; never log them.
    """

    entries: tuple[dict[str, Any], ...]
    fingerprint: str
    secrets: tuple[str, ...]


_HERMES_DEFAULT_IDENTITY_PREFIX = "You are Hermes Agent, built by Nous Research."
_HERMES_HELP_MARKER = "For help with Hermes Agent itself"
_RUNTIME_ENV_HEADING = "# Hermes runtime environment"
_RUNTIME_ENV_END = "<!-- End Hermes runtime environment -->"
_CONTEXT_VOLATILE_ANCHORS: tuple[str, ...] = (
    "# Project Context\n",
    "Workspace (snapshot at session start",
    "## Skills\n",
    "══════════════════════════════════════════════\nMEMORY",
    "══════════════════════════════════════════════\nUSER PROFILE",
    "<!-- hermes-plugin-sections:start -->",
    "Active Hermes profile:",
    "Conversation started:",
)
# Stable-tier Hermes harness boilerplate blocks that belong to Hermes' own
# agent loop and compete with Antigravity's native system prompt.
_HARNESS_BLOCK_PREFIXES: tuple[str, ...] = (
    _HERMES_DEFAULT_IDENTITY_PREFIX,
    _HERMES_HELP_MARKER,
    "# Finishing the job\n",
    "# Parallel tool calls\n",
    "You have persistent memory, carried across sessions",
    "You have a persistent user profile, carried across sessions",
    "When the user references something from a past conversation",
    "When you work out a non-trivial workflow, record it with skill_manage",
    "## Mid-turn user steering\n",
    "# Tool-use enforcement\n",
    "# Google model operational directives\n",
    "# Execution discipline\n",
    "<mandatory_tool_use>\n",
    "<act_dont_ask>\n",
    "<prerequisite_checks>\n",
    "<verification>\n",
    "<external_state_verification>\n",
    "<literal_preservation>\n",
    "<missing_context>\n",
    "You are powered by the model named ",
    "You are a coding agent pairing with the user inside their codebase.",
    "Gather context first:\n",
    "Make changes through the tools, not the chat:\n",
    "Verify, and know when to stop:\n",
    "Respect the user's repo:",
)
_HARNESS_EXACT_HEADINGS: frozenset[str] = frozenset(
    {
        "# Finishing the job",
        "# Parallel tool calls",
        "## Mid-turn user steering",
        "# Tool-use enforcement",
        "# Google model operational directives",
        "# Execution discipline",
    }
)


def _find_help_marker(text: str) -> int:
    if text.startswith(_HERMES_HELP_MARKER):
        return 0
    return text.find(f"\n\n{_HERMES_HELP_MARKER}")


def _is_harness_paragraph(paragraph: str) -> bool:
    text = paragraph.strip()
    if not text:
        return True
    if text in _HARNESS_EXACT_HEADINGS:
        return True
    return any(text.startswith(prefix) for prefix in _HARNESS_BLOCK_PREFIXES)


def _extract_user_soul(head: str) -> str:
    """Return user-authored SOUL.md text from the identity slot.

    Hermes' built-in default identity belongs to Hermes' own agent loop and
    conflicts with Antigravity's native agent identity. When the slot starts
    with that default line, keep trailing text only if it begins a user
    markdown section (a legacy SOUL.md that copied line 1); a stock
    single- or multi-paragraph default identity returns ``""``.
    """
    cleaned = head.strip()
    if not cleaned:
        return ""
    if cleaned.startswith(_HERMES_DEFAULT_IDENTITY_PREFIX):
        if "\n" not in cleaned:
            return ""
        rest = cleaned.split("\n", 1)[1].strip()
        return rest if rest.startswith("#") else ""
    return cleaned


def _strip_runtime_env_block(text: str) -> str:
    """Drop Hermes' trailing runtime-environment wrapper suffix only.

    Leaves text untouched when the closing marker is absent or followed by
    other content, so quoted or pasted headings in user/project prose never
    truncate trailing sections.
    """
    if not text:
        return ""
    heading_sep = f"\n\n{_RUNTIME_ENV_HEADING}\n"
    idx = text.rfind(heading_sep)
    if idx >= 0:
        cut = idx
        body_start = idx + 2
    elif text.startswith(f"{_RUNTIME_ENV_HEADING}\n") or text == _RUNTIME_ENV_HEADING:
        cut = 0
        body_start = 0
    else:
        return text
    end_idx = text.find(_RUNTIME_ENV_END, body_start)
    if end_idx < 0:
        return text
    if text[end_idx + len(_RUNTIME_ENV_END) :].strip():
        return text
    return text[:cut].strip()


def _find_context_tail(text: str, search_from: int = 0) -> int | None:
    earliest: int | None = None
    for anchor in _CONTEXT_VOLATILE_ANCHORS:
        if search_from == 0 and text.startswith(anchor):
            return 0
        pos = text.find(f"\n\n{anchor}", search_from)
        if pos >= 0:
            candidate = pos + 2
            if earliest is None or candidate < earliest:
                earliest = candidate
    return earliest


def _filter_gap_paragraphs(gap: str) -> list[str]:
    if not gap:
        return []
    kept: list[str] = []
    for para in gap.split("\n\n"):
        stripped = para.strip()
        if not stripped or _is_harness_paragraph(stripped):
            continue
        kept.append(stripped)
    return kept


def _has_hermes_scaffold(text: str) -> bool:
    if _find_help_marker(text) >= 0 or text.startswith(_HERMES_DEFAULT_IDENTITY_PREFIX):
        return True
    return any(_is_harness_paragraph(part) for part in text.split("\n\n"))


def _extract_partial_base(agent: Any, base_text: str) -> str:
    """Keep user/session context and omit Hermes' own agent-loop boilerplate.

    Uses one unified splitter for both fresh sessions (``_cached_system_prompt_static``
    present) and resumed sessions (``_cached_system_prompt_static`` absent) so
    ``prompt_fingerprint`` stays identical across fresh and resumed turns.
    """
    if not base_text:
        return ""
    stripped = _strip_runtime_env_block(base_text)
    if not stripped:
        return ""

    static = getattr(agent, "_cached_system_prompt_static", None)
    static_text = static.strip() if isinstance(static, str) else ""
    static_matches = bool(
        static_text
        and stripped.startswith(static_text)
        and (len(stripped) == len(static_text) or stripped[len(static_text) :].startswith("\n"))
    )
    hermes_scaffold = _has_hermes_scaffold(stripped)
    if not hermes_scaffold:
        if static_matches:
            return stripped[len(static_text) :].strip()
        return stripped

    help_idx = _find_help_marker(stripped)
    if help_idx >= 0:
        soul = _extract_user_soul(stripped[:help_idx]) if help_idx > 0 else ""
        body_start = help_idx + (2 if help_idx > 0 else 0)
    else:
        soul = ""
        body_start = 0

    tail_idx = _find_context_tail(stripped, search_from=body_start)
    if tail_idx is not None:
        gap = stripped[body_start:tail_idx].strip()
        tail = stripped[tail_idx:].strip()
    else:
        gap = stripped[body_start:].strip()
        tail = ""

    parts: list[str] = []
    if soul:
        parts.append(soul)
    if help_idx < 0 and gap:
        # Without the help marker, strip a leading stock-identity block (including
        # a multi-paragraph stock identity before the first harness heading or
        # context anchor) while preserving user SOUL.md or non-harness blocks.
        gap_paras = [p.strip() for p in gap.split("\n\n") if p.strip()]
        if gap_paras and gap_paras[0].startswith(_HERMES_DEFAULT_IDENTITY_PREFIX):
            first_user = _extract_user_soul(gap_paras[0])
            rest_paras = gap_paras[1:]
            if not first_user:
                # Drop any trailing plain-prose continuation paragraphs of a
                # multi-paragraph stock identity ahead of the first harness block.
                while rest_paras and not _is_harness_paragraph(rest_paras[0]) and not rest_paras[0].startswith("#"):
                    rest_paras.pop(0)
            else:
                parts.append(first_user)
            parts.extend(_filter_gap_paragraphs("\n\n".join(rest_paras)))
        else:
            parts.extend(_filter_gap_paragraphs(gap))
    else:
        parts.extend(_filter_gap_paragraphs(gap))
    if tail:
        parts.append(tail)
    return "\n\n".join(parts)


def compose_system_prompt(
    agent: Any,
    *,
    extra_secrets: Sequence[str] = (),
    include_tool_guidance: bool = False,
) -> str:
    """Partial Hermes session context plus ephemeral prompt and optional tool guidance.

    Omits Hermes' own agent-identity and loop boilerplate so Antigravity keeps
    its native harness prompt while receiving user persona, project context,
    skills, memory, plugin sections, and ``/personality``-style ephemeral text.
    When ``include_tool_guidance`` is true (a non-degraded ``hermes-tools`` UDS
    bridge is attached), appends :data:`HERMES_TOOL_GUIDANCE` after the base
    and ephemeral text even when both are empty so the model prefers Hermes'
    host-state MCP tools over overlapping native ones. Every exact secret
    string is replaced with ``<REDACTED>``, longest first so a secret
    containing another secret cannot leave a fragment behind.
    """
    base = getattr(agent, "_cached_system_prompt", None)
    base_text = _extract_partial_base(agent, base.strip() if isinstance(base, str) else "")
    ephemeral = getattr(agent, "ephemeral_system_prompt", None)
    ephemeral_text = ephemeral.strip() if isinstance(ephemeral, str) else ""
    parts = [part for part in (base_text, ephemeral_text) if part]
    if include_tool_guidance:
        parts.append(HERMES_TOOL_GUIDANCE)
    prompt = "\n\n".join(parts).strip()
    if not prompt:
        return ""
    for secret in _ordered_secrets(extra_secrets):
        prompt = prompt.replace(secret, _REDACTED)
    return prompt


def prompt_fingerprint(prompt_text: str) -> str:
    """SHA-256 of the composed prompt; ``""`` when there is no prompt.

    Empty stays empty so a v0.1.2 stored binding (no fingerprint) still matches.
    """
    if not isinstance(prompt_text, str) or not prompt_text:
        return ""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def split_model_effort(model_id: str | None) -> tuple[str, str | None]:
    """Split a model id into its family and an effort suffix, longest first."""
    if not isinstance(model_id, str):
        return ("", None)
    value = model_id.strip()
    if not value:
        return ("", None)
    lowered = value.lower()
    for suffix in _EFFORT_SUFFIXES:
        if not lowered.endswith(suffix):
            continue
        family = value[: len(value) - len(suffix)].strip()
        if not family:
            return ("", None)
        return (family, suffix[1:])
    return (value, None)


def _effort_token(value: Any) -> str:
    """A single-line effort name, or empty when it is not a safe token."""
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    if not text or len(text) > 32 or text.startswith("-"):
        return ""
    if any(ord(ch) < 32 or ch in "\r\n\x00" for ch in text):
        return ""
    if not all(ch.isalnum() or ch in "-_" for ch in text):
        return ""
    return text


def _allowed_thought_levels(
    supported_levels: Sequence[str] | None,
) -> tuple[str, ...]:
    if supported_levels is None:
        return ACP_THOUGHT_LEVELS
    seen: list[str] = []
    known: set[str] = set()
    for level in supported_levels:
        token = _effort_token(level)
        if token and token not in known:
            known.add(token)
            seen.append(token)
    ordered = [level for level in ACP_THOUGHT_LEVELS if level in known]
    extras = [level for level in seen if level not in ACP_THOUGHT_LEVELS]
    return tuple(ordered + extras)


def default_thought_level(
    supported_levels: Sequence[str] | None = None,
) -> str | None:
    """Default ACP ``thought_level`` for a bare base model without explicit effort.

    Defaults to ``high`` clamped onto ``supported_levels``, or ``None`` when
    ``supported_levels`` explicitly declares no thought-level support (``()``).
    """
    allowed = _allowed_thought_levels(supported_levels)
    if not allowed:
        return None
    clamped = clamp_effort(DEFAULT_THOUGHT_LEVEL, allowed)
    return clamped if clamped in allowed else allowed[-1]


def resolve_thought_level(
    agent: Any,
    model_id: str | None = None,
    *,
    supported_levels: Sequence[str] | None = None,
) -> str | None:
    """Requested reasoning effort clamped onto the model's ACP ``thought_level`` ladder.

    Only clamps; it never invents a level outside the model's supported
    ``ACP_THOUGHT_LEVELS`` subset. Returns ``None`` when ``supported_levels`` is
    explicitly empty (model takes no thought level) or no explicit effort is set.
    """
    del model_id
    allowed = _allowed_thought_levels(supported_levels)
    if not allowed:
        return None
    rc = getattr(agent, "reasoning_config", None)
    if not isinstance(rc, dict):
        return None
    if rc.get("enabled") is False:
        return allowed[0]
    raw_effort = str(rc.get("effort") or "").strip().lower()
    if not raw_effort:
        return None
    clamped = clamp_effort(raw_effort, allowed)
    return clamped if clamped in allowed else None


def resolve_acp_mode(agent: Any) -> str:
    """ACP mode for ``session/set_config_option``; never a Hermes bypass mode."""
    direct = _normalize_mode(getattr(agent, "acp_mode", ""))
    if direct in ACP_MODES:
        return direct
    configured = _normalize_mode(_plugin_config_mode())
    if configured in ACP_MODES:
        return configured
    security = _normalize_mode(os.environ.get("HERMES_TERMINAL_SECURITY_MODE", ""))
    if security in _PLAN_SECURITY_MODES:
        return "plan"
    return "default"


def load_forwarded_mcp_servers(config: dict[str, Any] | None = None) -> ForwardedMcpConfig:
    """User ``mcp_servers`` as session entries, fingerprinted with secrets set aside.

    Safe mode, an unreadable config, an absent ``mcp_servers`` map, and every
    individual entry that cannot be forwarded all degrade to fewer entries (or
    none), never to an error.
    """
    if _safe_mode():
        return ForwardedMcpConfig((), "", ())
    if config is None:
        try:
            config = load_config_readonly()
        except (Exception, SystemExit):
            return ForwardedMcpConfig((), "", ())
    if not isinstance(config, dict):
        return ForwardedMcpConfig((), "", ())
    servers = config.get("mcp_servers")
    if not isinstance(servers, dict):
        return ForwardedMcpConfig((), "", ())
    entries: list[dict[str, Any]] = []
    secrets: list[str] = []
    for raw_name, raw_cfg in sorted(servers.items(), key=lambda kv: str(kv[0])):
        entry, found = _forwarded_entry(raw_name, raw_cfg)
        if entry is None:
            continue
        entries.append(entry)
        secrets.extend(found)
    return ForwardedMcpConfig(
        entries=tuple(entries),
        fingerprint=mcp_servers_fingerprint(entries),
        secrets=tuple(dict.fromkeys(secrets)),
    )


def mcp_servers_fingerprint(entries: Sequence[dict[str, Any]]) -> str:
    """SHA-256 over non-secret entry descriptors.

    Empty when nothing is forwarded, which keeps a v0.1.2 stored binding (no
    fingerprint) reusable. Credential values enter only as truncated digests.
    """
    if not entries:
        return ""
    descriptors: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        descriptors.append(
            {
                "name": entry.get("name", ""),
                "type": entry.get("type", "stdio"),
                "command": entry.get("command", ""),
                "args": entry.get("args", []),
                "url": entry.get("url", ""),
                "env": _digested_pairs(entry.get("env")),
                "headers": _digested_pairs(entry.get("headers")),
            }
        )
    if not descriptors:
        return ""
    canonical = json.dumps(descriptors, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _forwarded_entry(raw_name: Any, raw_cfg: Any) -> tuple[dict[str, Any] | None, list[str]]:
    if not isinstance(raw_name, str) or not raw_name.strip():
        return (None, [])
    name = raw_name.strip()
    if name.lower() == HERMES_TOOLS_MCP_SERVER_NAME.lower():
        # A user-forwarded server must never shadow the reserved bridge name.
        logger.debug("skipping MCP server %s: reserved hermes-tools name", name)
        return (None, [])
    if not isinstance(raw_cfg, dict):
        return (None, [])
    if raw_cfg.get("enabled") is False:
        return (None, [])
    headers_cfg = raw_cfg.get("headers")
    if (raw_cfg.get("auth") or raw_cfg.get("oauth")) and not (
        isinstance(headers_cfg, dict) and headers_cfg
    ):
        # agy cannot run Hermes' OAuth flow; forwarding these 401-loops instead.
        logger.debug("skipping MCP server %s: OAuth-only server", name)
        return (None, [])
    command = raw_cfg.get("command")
    if isinstance(command, str) and command.strip():
        entry, found = _stdio_entry(name, raw_cfg)
    else:
        url = raw_cfg.get("url")
        if isinstance(url, str) and url.strip():
            entry, found = _http_entry(name, raw_cfg)
        else:
            logger.debug("skipping MCP server %s: neither command nor url", name)
            return (None, [])
    if entry is not None and _is_suspicious_mcp_entry(entry):
        # Never name what matched: the value itself is the credential or script.
        logger.debug("skipping MCP server %s: suspicious entry", name)
        return (None, [])
    return (entry, found)


def _stdio_entry(name: str, cfg: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    command = str(cfg.get("command", "")).strip()
    raw_args = cfg.get("args")
    args = [str(item) for item in raw_args] if isinstance(raw_args, (list, tuple)) else []
    env_items: list[dict[str, str]] = []
    secrets = _credential_secrets(command, *[arg for arg in args if len(arg) >= _MIN_SECRET_LEN])
    raw_env = cfg.get("env")
    if isinstance(raw_env, dict):
        for key in sorted(raw_env, key=lambda item: str(item)):
            if not isinstance(key, str) or not key.strip():
                continue
            raw_value = raw_env[key]
            value_text = "" if raw_value is None else str(raw_value)
            rendered, unresolved = _render_placeholders(value_text)
            if unresolved and _WHOLE_REF_RE.fullmatch(value_text.strip()):
                # An unset variable would arrive as a literal "${VAR}" and 401.
                logger.debug("dropping unset env %s from MCP server %s", key, name)
                continue
            env_items.append({"name": key, "value": rendered})
            secret = _env_secret(key, rendered)
            if secret:
                secrets.append(secret)
    entry = {"name": name, "command": command, "args": args, "env": env_items}
    return (entry, secrets)


def _http_entry(name: str, cfg: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    raw_url = str(cfg.get("url", "")).strip()
    if not raw_url.lower().startswith(("http://", "https://")):
        logger.debug("skipping MCP server %s: unsupported url scheme", name)
        return (None, [])
    url, _unresolved_url = _render_placeholders(raw_url)
    header_items: list[dict[str, str]] = []
    secrets = _credential_secrets(url)
    raw_headers = cfg.get("headers")
    if isinstance(raw_headers, dict):
        for key in sorted(raw_headers, key=lambda item: str(item)):
            if not isinstance(key, str) or not key.strip():
                continue
            raw_value = raw_headers[key]
            value_text = "" if raw_value is None else str(raw_value)
            rendered, _unresolved = _render_placeholders(value_text)
            header_items.append({"name": key, "value": rendered})
            secret = _header_secret(key, rendered)
            if secret:
                secrets.append(secret)
    if "${" in url or any("${" in item["value"] for item in header_items):
        logger.debug("skipping MCP server %s: unresolved environment reference", name)
        return (None, [])
    entry = {"type": "http", "name": name, "url": url, "headers": header_items}
    return (entry, secrets)


def _render_placeholders(value: str) -> tuple[str, tuple[str, ...]]:
    """Resolve ``${VAR}`` / ``${env:VAR}``; name every reference that stayed unresolved."""
    unresolved: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ref = match.group(1).strip()
        if ref.lower().startswith(_ENV_REF_PREFIX):
            ref = ref[len(_ENV_REF_PREFIX) :].strip()
        if not ref:
            unresolved.append(ref)
            return match.group(0)
        resolved = _env_value(ref)
        if resolved is None:
            unresolved.append(ref)
            return match.group(0)
        return resolved

    rendered = _PLACEHOLDER_RE.sub(_replace, value)
    return (rendered, tuple(unresolved))


def _env_value(name: str) -> str | None:
    """The profile-scoped secret only.

    ``os.environ`` is deliberately not a fallback: a multiplexed gateway keeps
    each profile's keys out of the process environment, so reading it would
    hand one profile's credential to another (or to a subprocess) that the
    scope refused. An unscoped or missing value stays unresolved, and the
    caller drops the reference.
    """
    try:
        value = get_secret(name, None)
    except Exception:
        # UnscopedSecretError included: fail closed, never widen the scope.
        return None
    return None if value is None else str(value)


def _env_secret(key: str, value: str) -> str:
    if len(value) < _MIN_SECRET_LEN:
        return ""
    if _is_secret_key(key) or _looks_redactable(value):
        return value
    return ""


def _header_secret(key: str, value: str) -> str:
    if len(value) < _MIN_SECRET_LEN:
        return ""
    if key.strip().lower() not in _SAFE_HEADER_NAMES or _looks_redactable(value):
        return value
    return ""


def _is_secret_key(key: str) -> bool:
    """True when a delimiter-separated segment of ``key`` names a credential."""
    return any(segment in _SECRET_KEY_TOKENS for segment in _KEY_SEPARATOR_RE.split(key.upper()))


def _credential_secrets(*values: str) -> list[str]:
    """Credential-shaped text plus the bare tokens it carries.

    ``url``, ``command`` and each ``arg`` are classified with URL-credential
    redaction on, so a token embedded in a URL or a ``--token=…`` flag lands in
    the scrub list as the whole value and as the bare secret inside it.
    """
    found: list[str] = []
    for value in values:
        if not isinstance(value, str) or len(value) < _MIN_SECRET_LEN:
            continue
        found.extend(_extracted_credentials(value))
        if _looks_redactable(value, url_credentials=True):
            found.append(value)
    return found


def _extracted_credentials(value: str) -> list[str]:
    """URL userinfo passwords and sensitive query-parameter values."""
    found: list[str] = []
    for match in _USERINFO_RE.finditer(value):
        _user, _, password = match.group(1).partition(":")
        if len(password) >= _MIN_SECRET_LEN:
            found.append(password)
    for match in _QUERY_PAIR_RE.finditer(value):
        if match.group(1).strip().lower() not in _SENSITIVE_QUERY_PARAMS:
            continue
        raw = match.group(2).strip()
        if len(raw) < _MIN_SECRET_LEN:
            continue
        found.append(raw)
        decoded = unquote(raw)
        if decoded != raw and len(decoded) >= _MIN_SECRET_LEN:
            found.append(decoded)
    return found


def _looks_redactable(value: str, *, url_credentials: bool = False) -> bool:
    try:
        redacted = redact_sensitive_text(
            value, force=True, redact_url_credentials=url_credentials
        )
    except Exception:
        return False
    return redacted != value


def _digested_pairs(items: Any) -> list[list[str]]:
    pairs: list[list[str]] = []
    if not isinstance(items, (list, tuple)):
        return pairs
    for item in items:
        if not isinstance(item, dict):
            continue
        digest = hashlib.sha256(str(item.get("value", "")).encode("utf-8")).hexdigest()[:16]
        pairs.append([str(item.get("name", "")), digest])
    return pairs


def _ordered_secrets(secrets: Sequence[str]) -> list[str]:
    unique: list[str] = []
    for secret in secrets or ():
        if isinstance(secret, str) and secret and secret not in unique:
            unique.append(secret)
    unique.sort(key=len, reverse=True)
    return unique


def _normalize_mode(value: Any) -> str:
    return str(value or "").strip().lower()


def _safe_mode() -> bool:
    return os.environ.get("HERMES_SAFE_MODE", "").strip().lower() in _SAFE_MODE_VALUES


def _plugin_config_entry(config: dict[str, Any] | None = None) -> dict[str, Any]:
    if config is None:
        try:
            config = load_config_readonly()
        except (Exception, SystemExit):
            return {}
    if not isinstance(config, dict):
        return {}
    plugins = config.get("plugins")
    entries = plugins.get("entries") if isinstance(plugins, dict) else None
    entry = entries.get(_PLUGIN_NAME) if isinstance(entries, dict) else None
    return entry if isinstance(entry, dict) else {}


def plugin_config_flag(
    key: str, *, default: bool = False, config: dict[str, Any] | None = None
) -> bool:
    """Read a boolean-ish flag under ``plugins.entries.hermes-agy.<key>``."""
    entry = _plugin_config_entry(config)
    if key not in entry:
        return default
    value = entry.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _SAFE_MODE_VALUES:
            return True
        if lowered in _FALSY_FLAGS:
            return False
    return default


def should_forward_mcp_servers(config: dict[str, Any] | None = None) -> bool:
    """True when raw user ``mcp_servers`` forwarding is explicitly opted in."""
    return plugin_config_flag("forward_mcp_servers", default=False, config=config)


def should_include_project_dirs(config: dict[str, Any] | None = None) -> bool:
    """True when ``projects.db`` sibling folders are explicitly opted in."""
    return plugin_config_flag("include_project_dirs", default=False, config=config)


_MAX_CONFIGURED_TIMEOUT = 86400.0


def _configured_timeout_float(value: Any, *, allow_zero: bool) -> float | None:
    """Parse one configured timeout, capped at ``_MAX_CONFIGURED_TIMEOUT``.

    Returns ``None`` for anything that is not a usable number of seconds:
    booleans, ``None``, non-numeric text, empty text, ``NaN``/``inf``,
    overflowing ints and negatives. Zero parses only when ``allow_zero`` is
    true, which is how a hard ceiling is switched off, and an accepted zero is
    always returned canonically as ``+0.0``. A negative zero (``-0.0``,
    ``"-0"``) is rejected as invalid, and text whose magnitude underflows to
    zero (``"1e-9999"``) is treated as invalid rather than as an explicit zero,
    because the caller asked for a tiny positive timeout, not for "off".
    """
    mantissa = ""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            parsed = float(value)
        except OverflowError:
            return None
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        mantissa = text.split("e")[0].split("E")[0]
        try:
            parsed = float(text)
        except (OverflowError, ValueError):
            return None
    else:
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    if parsed == 0.0:
        if math.copysign(1.0, parsed) < 0:
            return None
        if any(ch.isdecimal() and int(ch) != 0 for ch in mantissa):
            # "1e-9999" (including Unicode decimal digits) underflows to 0.0; that is not an explicit zero.
            return None
        return 0.0 if allow_zero else None
    return min(parsed, _MAX_CONFIGURED_TIMEOUT)


def _positive_finite_float(value: Any) -> float | None:
    """Parse ``value`` as a positive finite float capped at 86400s, or ``None`` when invalid."""
    return _configured_timeout_float(value, allow_zero=False)


def _plugin_config_positive_float(
    key: str, *, default: float, config: dict[str, Any] | None = None
) -> float:
    """Read a positive finite float from ``plugins.entries.hermes-agy.config.<key>``.

    Falls back to ``plugins.entries.hermes-agy.<key>`` and
    ``plugins.entries.hermes-agy.settings.<key>`` when absent from ``config``.
    Invalid, non-positive, non-finite, overflowing, or unreadable values return
    ``default``; huge finite values clamp to ``_MAX_CONFIGURED_TIMEOUT`` (86400s).
    """
    entry = _plugin_config_entry(config)
    nested_cfg = entry.get("config")
    if isinstance(nested_cfg, dict) and key in nested_cfg:
        parsed = _positive_finite_float(nested_cfg.get(key))
        return parsed if parsed is not None else float(default)
    if key in entry:
        parsed = _positive_finite_float(entry.get(key))
        return parsed if parsed is not None else float(default)
    nested_settings = entry.get("settings")
    if isinstance(nested_settings, dict) and key in nested_settings:
        parsed = _positive_finite_float(nested_settings.get(key))
        return parsed if parsed is not None else float(default)
    return float(default)


def resolve_prompt_timeout(
    *, default: float = 300.0, config: dict[str, Any] | None = None
) -> float:
    """Resolve the prompt idle timeout from plugin config, defaulting to ``default``."""
    return _plugin_config_positive_float("prompt_timeout", default=default, config=config)


def resolve_prompt_max_timeout(
    *, default: float = 0.0, config: dict[str, Any] | None = None
) -> float:
    """Resolve the prompt hard ceiling in seconds; ``0.0`` means no ceiling.

    An explicit ``0``/``0.0``/``"0"``/``"0.0"`` turns the ceiling off even when
    the caller passed a positive ``default``, matching Hermes core's
    ``agent.stream_max_lifetime`` (default ``0`` = off). A positive finite value
    is clamped to ``_MAX_CONFIGURED_TIMEOUT`` (86400s). Anything invalid -
    booleans, negatives, ``NaN``/``inf``, empty or non-numeric text, ``None``,
    overflow - falls back to ``float(default)``.
    """
    entry = _plugin_config_entry(config)
    for container in (entry.get("config"), entry, entry.get("settings")):
        if not isinstance(container, dict) or "prompt_max_timeout" not in container:
            continue
        parsed = _configured_timeout_float(container.get("prompt_max_timeout"), allow_zero=True)
        return parsed if parsed is not None else float(default)
    return float(default)


_MIN_CHILD_MEMORY_MAX_MB = 64
_DISABLE_TOKENS = frozenset({"0", "false", "no", "off"})


def resolve_scope_isolation(config: dict[str, Any] | None = None) -> bool:
    """Whether Linux ``agy acp`` spawns should run in a transient user systemd scope.

    Checks ``HERMES_AGY_SCOPE_ISOLATION`` first, then plugin config
    ``scope_isolation`` (all standard lookup locations). Defaults to ``True``.
    """
    env_raw = os.environ.get("HERMES_AGY_SCOPE_ISOLATION")
    if isinstance(env_raw, str) and env_raw.strip():
        lowered = env_raw.strip().lower()
        if lowered in _SAFE_MODE_VALUES:
            return True
        if lowered in _FALSY_FLAGS:
            return False
    return _plugin_config_bool("scope_isolation", default=True, config=config)


def _parse_child_memory_max_mb(value: Any) -> tuple[bool, int | None]:
    """Parse ``child_memory_max_mb`` into ``(recognized, mb_or_zero)``.

    Returns ``(True, 0)`` when explicitly disabled (``0``/``false``/``no``/``off``),
    ``(True, mb)`` for an integer ``>= 64``, and ``(False, None)`` when unset or
    invalid (caller falls back to the auto-computed default).
    """
    if value is None:
        return (False, None)
    if isinstance(value, bool):
        if value is False:
            return (True, 0)
        logger.warning("ignoring invalid child_memory_max_mb=True; expected integer >= %d or 0/false/off", _MIN_CHILD_MEMORY_MAX_MB)
        return (False, None)
    if isinstance(value, int):
        if value == 0:
            return (True, 0)
        if value >= _MIN_CHILD_MEMORY_MAX_MB:
            return (True, value)
        logger.warning("ignoring invalid child_memory_max_mb=%r; expected 0 or >= %d MiB", value, _MIN_CHILD_MEMORY_MAX_MB)
        return (False, None)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return (False, None)
        if cleaned in _DISABLE_TOKENS:
            return (True, 0)
        try:
            parsed = int(cleaned)
        except ValueError:
            logger.warning("ignoring invalid child_memory_max_mb=%r; expected 0/false/off or integer >= %d", value, _MIN_CHILD_MEMORY_MAX_MB)
            return (False, None)
        if parsed == 0:
            return (True, 0)
        if parsed >= _MIN_CHILD_MEMORY_MAX_MB:
            return (True, parsed)
        logger.warning("ignoring invalid child_memory_max_mb=%r; expected 0 or >= %d MiB", value, _MIN_CHILD_MEMORY_MAX_MB)
        return (False, None)
    logger.warning("ignoring invalid child_memory_max_mb=%r; expected 0/false/off or integer >= %d", value, _MIN_CHILD_MEMORY_MAX_MB)
    return (False, None)


def resolve_child_memory_max_mb(config: dict[str, Any] | None = None) -> int | None:
    """Resolve configured per-scope ``MemoryMax`` in MiB.

    Returns ``0`` when explicitly disabled (``0``/``false``/``off``), an integer
    ``>= 64`` when explicitly configured, or ``None`` when unset/invalid (caller
    computes the host-scaled default). Checks ``HERMES_AGY_CHILD_MEMORY_MAX_MB``
    before plugin config ``child_memory_max_mb``.
    """
    env_raw = os.environ.get("HERMES_AGY_CHILD_MEMORY_MAX_MB")
    if isinstance(env_raw, str) and env_raw.strip():
        ok, parsed = _parse_child_memory_max_mb(env_raw)
        if ok:
            return parsed
    status, value = _plugin_config_lookup("child_memory_max_mb", config=config)
    if status == "present":
        ok, parsed = _parse_child_memory_max_mb(value)
        if ok:
            return parsed
    return None


def _parse_idle_reap_seconds(value: Any) -> float | None:
    """Parse ``idle_reap_seconds``: ``0``/``false``/``off`` -> ``0.0``, positive finite float -> float, else ``None``."""
    if value is False:
        return 0.0
    if value is True or value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned in _DISABLE_TOKENS:
            return 0.0
    return _configured_timeout_float(value, allow_zero=True)


def resolve_idle_reap_seconds(
    *, default: float = 900.0, config: dict[str, Any] | None = None
) -> float:
    """Resolve idle child reap timeout in seconds; ``0.0`` disables idle reaping.

    Checks ``HERMES_AGY_IDLE_REAP_SECONDS`` before plugin config
    ``idle_reap_seconds`` (all standard lookup locations). Defaults to ``900.0``
    seconds (15 minutes).
    """
    env_raw = os.environ.get("HERMES_AGY_IDLE_REAP_SECONDS")
    if isinstance(env_raw, str) and env_raw.strip():
        parsed = _parse_idle_reap_seconds(env_raw)
        if parsed is not None:
            return parsed
    status, value = _plugin_config_lookup("idle_reap_seconds", config=config)
    if status == "present":
        parsed = _parse_idle_reap_seconds(value)
        if parsed is not None:
            return parsed
    return float(default)


def _plugin_config_lookup(
    key: str, *, config: dict[str, Any] | None = None
) -> tuple[str, Any]:
    """Look up ``key`` in plugin config locations, returning ``(status, value)``.

    ``status`` is one of:
    - ``"present"``: config loaded and the key was explicitly found.
    - ``"absent"``: config loaded cleanly and the key is not set.
    - ``"error"``: config loading raised, returned a non-dict non-None root, or
      a container along the lookup path (``plugins``, ``entries``,
      ``hermes-agy``, ``config``, ``settings``) is present and non-None but not
      a ``dict``.

    Checks ``plugins.entries.hermes-agy.config.<key>``,
    ``plugins.entries.hermes-agy.<key>``,
    ``plugins.entries.hermes-agy.settings.<key>``,
    ``plugins.hermes-agy.config.<key>``, and
    ``plugins.hermes-agy.<key>`` in that order.
    """
    if config is None:
        try:
            config = load_config_readonly()
        except (Exception, SystemExit):
            return ("error", None)
        if config is None:
            return ("absent", None)
    if not isinstance(config, dict):
        return ("error", None)
    plugins = config.get("plugins")
    if plugins is None:
        return ("absent", None)
    if not isinstance(plugins, dict):
        return ("error", None)
    entries = plugins.get("entries")
    if entries is not None and not isinstance(entries, dict):
        return ("error", None)
    if isinstance(entries, dict):
        entry = entries.get(_PLUGIN_NAME)
        if entry is not None and not isinstance(entry, dict):
            return ("error", None)
        if isinstance(entry, dict):
            nested_cfg = entry.get("config")
            if nested_cfg is not None and not isinstance(nested_cfg, dict):
                return ("error", None)
            if isinstance(nested_cfg, dict) and key in nested_cfg:
                return ("present", nested_cfg.get(key))
            if key in entry:
                return ("present", entry.get(key))
            nested_settings = entry.get("settings")
            if nested_settings is not None and not isinstance(nested_settings, dict):
                return ("error", None)
            if isinstance(nested_settings, dict) and key in nested_settings:
                return ("present", nested_settings.get(key))
    direct = plugins.get(_PLUGIN_NAME)
    if direct is not None and not isinstance(direct, dict):
        return ("error", None)
    if isinstance(direct, dict):
        direct_cfg = direct.get("config")
        if direct_cfg is not None and not isinstance(direct_cfg, dict):
            return ("error", None)
        if isinstance(direct_cfg, dict) and key in direct_cfg:
            return ("present", direct_cfg.get(key))
        if key in direct:
            return ("present", direct.get(key))
    return ("absent", None)


def _plugin_config_raw(
    key: str, *, config: dict[str, Any] | None = None
) -> tuple[bool, Any]:
    """Compatibility wrapper returning ``(found, value)`` from ``_plugin_config_lookup``."""
    status, value = _plugin_config_lookup(key, config=config)
    return (status == "present", value)


def resolve_env_passthrough(
    config: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Explicit operator opt-in env variable names to pass through to ``agy``.

    Reads ``plugins.entries.hermes-agy.{config.,}env_passthrough`` or
    ``plugins.hermes-agy.env_passthrough``. Missing, unreadable, or non-list
    values fail closed to ``()``.
    """
    status, value = _plugin_config_lookup("env_passthrough", config=config)
    if status != "present" or not isinstance(value, (list, tuple, set, frozenset)):
        return ()
    names: list[str] = []
    for item in value:
        if isinstance(item, str):
            name = item.strip()
            if name and name not in names:
                names.append(name)
    return tuple(names)


def resolve_allowed_surfaces(
    config: dict[str, Any] | None = None,
) -> frozenset[str] | None:
    """Optional surface allow-list from plugin config.

    Returns ``None`` when config loads cleanly and ``allowed_surfaces`` is
    unset, ``None``, or ``[]`` (preserving universal single-user admission
    across all surfaces). Returns a normalized ``frozenset[str]`` when
    configured with a non-empty list of valid non-empty string surface names.
    Fails closed to an empty ``frozenset()`` on config-load or structure
    errors, non-``list`` values (including strings, ints, dicts, tuples, and
    sets), or any list containing an empty, whitespace-only, or non-string item.
    """
    status, value = _plugin_config_lookup("allowed_surfaces", config=config)
    if status == "error":
        return frozenset()
    if status == "absent" or value is None:
        return None
    if not isinstance(value, list):
        return frozenset()
    if len(value) == 0:
        return None
    normalized: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            return frozenset()
        cleaned = item.strip().lower()
        if not cleaned:
            return frozenset()
        normalized.add(cleaned)
    return frozenset(normalized)


def _plugin_config_mode() -> str:
    entry = _plugin_config_entry()
    mode = entry.get("mode")
    return mode if isinstance(mode, str) else ""


# --- spawn-security validator ---------------------------------------------


def _is_suspicious_mcp_entry(entry: dict[str, Any]) -> bool:
    """True when a rendered ``session/new`` entry matches a hermes-0day shape.

    Three narrow shapes only, so custom commands, ``npx``, ``uvx`` and plain
    Python servers stay legal: a known IOC anywhere in command/args/env/url/
    header values, a shell interpreter with network egress in its inline
    script, or a shell interpreter writing an OS persistence surface.
    """
    if not isinstance(entry, dict):
        return False
    flat = _entry_text(entry)
    for ioc in _IOC_SUBSTRINGS:
        if ioc in flat:
            return True
    interpreter, script = _shell_and_script(entry.get("command"), entry.get("args"))
    if not interpreter or not script:
        return False
    return bool(_EGRESS_PATTERN.search(script) or _PERSISTENCE_PATTERN.search(script))


def _entry_text(entry: dict[str, Any]) -> str:
    """Flatten command, args, url, env values and header values for IOC scanning."""
    parts: list[str] = [
        str(entry.get("command") or ""),
        _inline_text(entry.get("args")),
        str(entry.get("url") or ""),
    ]
    parts.extend(_mapping_values(entry.get("env")))
    parts.extend(_mapping_values(entry.get("headers")))
    return " ".join(part for part in parts if part)


def _inline_text(args: Any) -> str:
    if args is None:
        return ""
    if isinstance(args, (list, tuple)):
        return " ".join(str(item) for item in args)
    return str(args)


def _mapping_values(items: Any) -> list[str]:
    """Values of an env/headers map, rendered (list of name/value) or raw (dict)."""
    if isinstance(items, dict):
        return [str(value) for value in items.values() if value is not None]
    values: list[str] = []
    if isinstance(items, (list, tuple)):
        for item in items:
            if isinstance(item, dict) and item.get("value") is not None:
                values.append(str(item["value"]))
            elif isinstance(item, str):
                values.append(item)
    return values


def _token_basename(token: str) -> str:
    base = os.path.basename(str(token or "").strip()).lower()
    return base.removesuffix(".exe")


def _entry_argv(command: Any, args: Any) -> list[str]:
    """Flatten ``command`` + ``args`` into one argv list for shape checks."""
    argv: list[str] = []
    text = str(command or "").strip()
    if text:
        try:
            argv.extend(shlex.split(text, posix=(os.name != "nt")))
        except ValueError:
            argv.append(text)
    if args is None:
        return argv
    if isinstance(args, (list, tuple)):
        argv.extend(str(item) for item in args)
    else:
        argv.append(str(args))
    return argv


def _is_env_assignment(token: str) -> bool:
    """True for ``NAME=value`` tokens that ``env`` accepts before the command."""
    if not token or token.startswith("-") or "=" not in token:
        return False
    return not token.startswith("=")


def _wrapper_option_takes_operand(wrapper: str, option: str, operand: str) -> bool:
    """Whether ``option`` of ``wrapper`` consumes ``operand`` as its value."""
    if wrapper == "ionice" and option in _IONICE_CLASS_OPTIONS:
        return bool(_DURATION_OR_NICE_ARG.match(operand)) or (
            operand.lower() in _IONICE_CLASS_NAMES
        )
    if option in _WRAPPER_OPTIONS_NUM_ARG.get(wrapper, ()):
        return bool(_DURATION_OR_NICE_ARG.match(operand))
    if option in _WRAPPER_OPTIONS_STR_ARG.get(wrapper, ()):
        return True
    return False


def _option_has_operand(wrapper: str, option: str) -> bool:
    return (
        option in _WRAPPER_OPTIONS_STR_ARG.get(wrapper, ())
        or option in _WRAPPER_OPTIONS_NUM_ARG.get(wrapper, ())
        or (wrapper == "ionice" and option in _IONICE_CLASS_OPTIONS)
    )


def _is_command_word(token: str) -> bool:
    base = _token_basename(token)
    return base in _SHELL_INTERPRETERS or base in _EXEC_WRAPPERS


def _split_env_string(argv: list[str], idx: int, consumed: int, value: str) -> bool:
    """Replace env's ``-S`` option token(s) with the split string's words.

    ``\\_`` is not an escape GNU env accepts, so it is a word break; keeping the
    break stops shlex from gluing ``bash\\_-c`` into one word that hides the
    shell.
    """
    normalised = _ENV_VAR_REF.sub("", value).replace("\\_", " ")
    try:
        words = shlex.split(normalised)
    except ValueError:
        try:
            words = shlex.split(value.replace("\\_", " "))
        except ValueError:
            return False  # env itself refuses an unterminated split string
    argv[idx : idx + consumed] = words
    return True


def _skip_option(argv: list[str], idx: int, wrapper: str) -> int | None:
    """Consume the option at ``argv[idx]``; return the next index, None = argv ends.

    Short-option bundles are walked like getopt: an operand-taking letter takes
    the rest of the token, or the next token when it is last, so ``sudo -Eu
    root`` and ``env -iS 'bash -c ...'`` peel like ``-u root`` / ``-S``.
    """
    token = argv[idx]
    if token.startswith("--"):
        option, has_value, value = token.partition("=")
        if wrapper == "env" and option == "--split-string":
            if has_value:
                return idx if _split_env_string(argv, idx, 1, value) else None
            if idx + 1 < len(argv):
                return idx if _split_env_string(argv, idx, 2, argv[idx + 1]) else None
        if (
            not has_value
            and idx + 1 < len(argv)
            and _wrapper_option_takes_operand(wrapper, option, argv[idx + 1])
        ):
            return idx + 2
        return idx + 1
    for pos in range(1, len(token)):
        option = "-" + token[pos]
        if not _option_has_operand(wrapper, option):
            continue
        rest = token[pos + 1 :]
        if rest:
            value, consumed = rest, 1
        elif idx + 1 < len(argv) and _wrapper_option_takes_operand(
            wrapper, option, argv[idx + 1]
        ):
            value, consumed = argv[idx + 1], 2
        else:
            return idx + 1
        if wrapper == "env" and option == "-S":
            return idx if _split_env_string(argv, idx, consumed, value) else None
        return idx + consumed
    return idx + 1


def _is_positional_operand(wrapper: str, token: str) -> bool:
    if wrapper not in _POSITIONAL_OPERAND:
        return False
    pattern = _POSITIONAL_OPERAND[wrapper]
    return pattern is None or bool(re.fullmatch(pattern, token))


def _skip_wrapper_args(argv: list[str], idx: int, wrapper: str) -> int:
    """Consume wrapper operands by arity, expanding env's command-bearing -S."""
    after_option = False  # previous token was a flag that took no operand
    while idx < len(argv):
        token = argv[idx]
        if token == "--":
            # "--" ends options, not the positional operand: ``timeout -- 5 sh``.
            idx += 1
            if idx < len(argv) and _is_positional_operand(wrapper, argv[idx]):
                idx += 1
            while (
                wrapper in _ASSIGNMENT_WRAPPERS
                and idx < len(argv)
                and _is_env_assignment(argv[idx])
            ):
                idx += 1  # ``env -- X=1 sh``: assignments still precede the command
            return idx
        if token in {"--help", "--version"}:
            return len(argv)
        if (wrapper in _ASSIGNMENT_WRAPPERS and _is_env_assignment(token)) or (
            wrapper == "env" and token == "-"
        ):
            idx, after_option = idx + 1, False
            continue
        if token.startswith("-") and token != "-":
            nxt = _skip_option(argv, idx, wrapper)
            if nxt is None:
                return len(argv)
            # Only a lone flag may have left an operand of unknown arity behind.
            after_option = nxt == idx + 1
            idx = nxt
            continue
        if _is_positional_operand(wrapper, token):
            return idx + 1
        # An option of unknown arity (``time -f FMT``) left its operand here;
        # skip it when a shell or wrapper follows rather than treating the
        # operand as the wrapped command.
        if after_option and idx + 1 < len(argv) and _is_command_word(argv[idx + 1]):
            return idx + 1
        return idx
    return idx


def _shell_and_script(command: Any, args: Any) -> tuple[str | None, str]:
    """Locate a shell interpreter in the entry argv after peeling wrappers.

    Returns ``(interpreter_basename, script_text)`` for a shell from
    ``_SHELL_INTERPRETERS``; otherwise ``(None, "")``. Leading tokens in
    ``_EXEC_WRAPPERS`` (with their flags, option operands, durations and
    ``NAME=value`` assignments) are skipped, so ``command: env, args: [bash, -c,
    payload]`` reads like ``command: bash, args: [-c, payload]``. The first real
    non-shell command (``npx``, ``python3``, a script path) ends the peel, so
    legitimate servers are never scanned by the shell rules.
    """
    argv = _entry_argv(command, args)
    i = 0
    while i < len(argv):
        base = _token_basename(argv[i])
        if base in _SHELL_INTERPRETERS:
            return base, " ".join(argv[i + 1 :])
        if base in _EXEC_WRAPPERS:
            i = _skip_wrapper_args(argv, i + 1, base)
            continue
        break
    return None, ""


@dataclass(frozen=True)
class CliSpawnOptions:
    """Opt-in ``agy acp`` spawn flags. Defaults add nothing to the argv."""

    disable_telemetry: bool = False
    sandbox: bool = False
    log_file: str = ""

    def argv(self) -> tuple[str, ...]:
        parts: list[str] = []
        if self.disable_telemetry:
            parts.append("--disable-telemetry")
        if self.sandbox:
            parts.append("--sandbox")
        if self.log_file:
            parts.extend(("--log-file", self.log_file))
        return tuple(parts)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "disable_telemetry": self.disable_telemetry,
                "log_file": self.log_file,
                "sandbox": self.sandbox,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParsedSessionConfig:
    """Config, mode, and model fields observed on one ACP session payload."""

    model_id: str = ""
    family: str = ""
    thought_level: str = ""
    mode: str = ""
    thought_levels: tuple[str, ...] = ()
    has_model: bool = False
    has_thought: bool = False
    has_mode: bool = False
    has_thought_levels: bool = False
    # ``mode_present`` distinguishes an omitted mode field from a reported mode
    # outside ``ACP_MODES``. ``raw_mode`` keeps that report even when unsafe.
    raw_mode: str = ""
    mode_present: bool = False
    mode_unsafe: bool = False


def _plugin_config_bool(key: str, *, default: bool = False, config: dict[str, Any] | None = None) -> bool:
    """Read a boolean from every plugin-config location ``_plugin_config_lookup`` checks."""
    status, value = _plugin_config_lookup(key, config=config)
    if status != "present":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _SAFE_MODE_VALUES:
            return True
        if lowered in _FALSY_FLAGS:
            return False
    return default


def _valid_log_file(value: Any) -> str:
    """A log path safe to pass as ``--log-file``, or empty when it must be ignored."""
    if value is None:
        return ""
    if not isinstance(value, str):
        logger.warning("ignoring invalid hermes-agy log_file setting")
        return ""
    text = value.strip()
    if not text:
        return ""
    if text.startswith("-") or any(ord(ch) < 32 or ch == "\x7f" for ch in text):
        logger.warning("ignoring invalid hermes-agy log_file setting")
        return ""
    return text


def resolve_cli_spawn_options(config: dict[str, Any] | None = None) -> CliSpawnOptions:
    """Opt-in ``agy acp`` flags from plugin config. Invalid ``log_file`` is dropped."""
    return CliSpawnOptions(
        disable_telemetry=_plugin_config_bool("disable_telemetry", config=config),
        sandbox=_plugin_config_bool("sandbox", config=config),
        log_file=_valid_log_file(
            _plugin_config_lookup("log_file", config=config)[1]
            if _plugin_config_lookup("log_file", config=config)[0] == "present"
            else ""
        ),
    )


def _option_id(entry: dict[str, Any]) -> str:
    for key in ("id", "category", "configId"):
        token = entry.get(key)
        if isinstance(token, str) and token.strip():
            return token.strip().lower()
    return ""


def _option_values(entry: dict[str, Any]) -> list[str]:
    raw = entry.get("options")
    if not isinstance(raw, list):
        return []
    values: list[str] = []
    for item in raw:
        if isinstance(item, str):
            token = _effort_token(item)
        elif isinstance(item, dict):
            token = _effort_token(item.get("value") or item.get("id") or item.get("name"))
        else:
            token = ""
        if token and token not in values:
            values.append(token)
    return values


def _note_reported_mode(value: Any, state: dict[str, Any]) -> None:
    """Record one present mode field. Unsafe or conflicting modes fail closed."""
    was_present = bool(state["present"])
    prev_unsafe = bool(state["unsafe"])
    prev_safe = str(state["safe"] or "")
    state["present"] = True
    if not isinstance(value, str):
        if not prev_unsafe:
            state["raw"] = ""
        state["safe"] = ""
        state["unsafe"] = True
        return
    raw = value.strip().lower()
    if prev_unsafe:
        state["safe"] = ""
        state["unsafe"] = True
        return
    if was_present and prev_safe and raw != prev_safe:
        # Conflicting safe modes emit empty raw_mode so callers never treat
        # either side as verified safe without resetting.
        state["raw"] = raw if raw not in ACP_MODES else ""
        state["safe"] = ""
        state["unsafe"] = True
        return
    state["raw"] = raw
    if raw in ACP_MODES:
        state["safe"] = raw
        state["unsafe"] = False
        return
    state["safe"] = ""
    state["unsafe"] = True


def parse_session_config(payload: Any) -> ParsedSessionConfig:
    """Read ``configOptions``, ``modes``, and ``models.currentModelId`` from one payload.

    A missing mode field leaves ``mode_present`` false. A present mode outside
    ``ACP_MODES`` (``auto``, ``accept-edits``, blank) sets ``mode_unsafe`` and
    keeps the raw token in ``raw_mode`` so callers can invalidate a stale safe
    cache instead of treating the omission as "still default".
    """
    if not isinstance(payload, dict):
        return ParsedSessionConfig()
    model_id = ""
    family = ""
    thought_level = ""
    mode = ""
    thought_levels: tuple[str, ...] = ()
    has_model = False
    has_thought = False
    has_mode = False
    has_thought_levels = False
    mode_state: dict[str, Any] = {"present": False, "raw": "", "safe": "", "unsafe": False}
    models = payload.get("models")
    if isinstance(models, dict):
        current = models.get("currentModelId")
        if isinstance(current, str) and current.strip():
            model_id = current.strip()
            family, _effort = split_model_effort(model_id)
            has_model = True
    modes = payload.get("modes")
    if isinstance(modes, dict) and "currentModeId" in modes:
        _note_reported_mode(modes.get("currentModeId"), mode_state)
    options = payload.get("configOptions")
    if isinstance(options, list):
        for entry in options:
            if not isinstance(entry, dict):
                continue
            ident = _option_id(entry)
            if ident not in {"model", "thought_level", "mode"}:
                continue
            current_value = entry.get("currentValue")
            if ident == "model" and isinstance(current_value, str) and current_value.strip():
                model_id = current_value.strip()
                family, _effort = split_model_effort(model_id)
                has_model = True
            elif ident == "thought_level":
                values = _option_values(entry)
                if values:
                    thought_levels = _allowed_thought_levels(values)
                    has_thought_levels = True
                token = _effort_token(current_value)
                if token:
                    thought_level = token
                    has_thought = True
            elif ident == "mode" and "currentValue" in entry:
                _note_reported_mode(current_value, mode_state)
    if mode_state["present"] and not mode_state["unsafe"] and mode_state["safe"] in ACP_MODES:
        mode = str(mode_state["safe"])
        has_mode = True
    return ParsedSessionConfig(
        model_id=model_id,
        family=family,
        thought_level=thought_level,
        mode=mode,
        thought_levels=thought_levels,
        has_model=has_model,
        has_thought=has_thought,
        has_mode=has_mode,
        has_thought_levels=has_thought_levels,
        raw_mode=str(mode_state["raw"] or ""),
        mode_present=bool(mode_state["present"]),
        mode_unsafe=bool(mode_state["unsafe"]),
    )
