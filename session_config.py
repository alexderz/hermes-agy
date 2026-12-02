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
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

from agent.reasoning_effort import clamp_effort
from agent.redact import redact_sensitive_text
from agent.secret_scope import get_secret
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from hermes_cli.config import load_config_readonly

__all__ = [
    "ACP_THOUGHT_LEVELS",
    "ACP_MODES",
    "ForwardedMcpConfig",
    "compose_system_prompt",
    "prompt_fingerprint",
    "split_model_effort",
    "resolve_thought_level",
    "resolve_acp_mode",
    "load_forwarded_mcp_servers",
    "mcp_servers_fingerprint",
]

logger = logging.getLogger(__name__)

ACP_THOUGHT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
ACP_MODES: frozenset[str] = frozenset({"default", "plan", "accept-edits"})

_PLUGIN_NAME = "hermes-agy"
_SAFE_MODE_VALUES = frozenset({"1", "true", "yes"})
_PLAN_SECURITY_MODES = frozenset({"plan", "read-only", "readonly"})
_EFFORT_SUFFIXES: tuple[str, ...] = ("-xhigh", "-high", "-medium", "-low")
_SECRET_KEY_TOKENS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASS",
    "AUTH",
    "CRED",
    "COOKIE",
    "PRIVATE",
    "DSN",
    "CONN",
    "CERT",
    "SIGN",
)
_SAFE_HEADER_NAMES = frozenset(
    {"content-type", "accept", "user-agent", "accept-language", "cache-control"}
)
_MIN_SECRET_LEN = 6
_REDACTED = "<REDACTED>"
_PLACEHOLDER_RE = re.compile(r"\$\{([^}]*)\}")
_WHOLE_REF_RE = re.compile(r"\$\{[^}]*\}")
_ENV_REF_PREFIX = "env:"


@dataclass(frozen=True)
class ForwardedMcpConfig:
    """User ``mcp_servers`` turned into ``session/new`` entries.

    ``fingerprint`` is a digest of non-secret descriptors only. ``secrets`` are
    the values the history seed must scrub; never log them.
    """

    entries: tuple[dict[str, Any], ...]
    fingerprint: str
    secrets: tuple[str, ...]


def compose_system_prompt(agent: Any, *, extra_secrets: Sequence[str] = ()) -> str:
    """Hermes' cached prompt plus the ephemeral prompt, with secrets removed.

    The cached prompt leads so ``/personality``-style ephemeral text reads as an
    addendum. Every exact secret string is replaced with ``<REDACTED>``, longest
    first so a secret containing another secret cannot leave a fragment behind.
    """
    base = getattr(agent, "_cached_system_prompt", None)
    base_text = base.strip() if isinstance(base, str) else ""
    ephemeral = getattr(agent, "ephemeral_system_prompt", None)
    ephemeral_text = ephemeral.strip() if isinstance(ephemeral, str) else ""
    if ephemeral_text:
        prompt = f"{base_text}\n\n{ephemeral_text}" if base_text else ephemeral_text
    else:
        prompt = base_text
    prompt = prompt.strip()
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


def resolve_thought_level(agent: Any, model_id: str | None = None) -> str | None:
    """Requested reasoning effort clamped onto the ACP ``thought_level`` ladder.

    ``model_id`` is accepted so a caller can compare against
    ``split_model_effort(model_id)[1]``; an override that equals the model's own
    suffix is not re-sent.
    """
    rc = getattr(agent, "reasoning_config", None)
    if not isinstance(rc, dict):
        return None
    if rc.get("enabled") is False:
        return "low"
    raw_effort = str(rc.get("effort") or "").strip().lower()
    if not raw_effort:
        return None
    clamped = clamp_effort(raw_effort, ACP_THOUGHT_LEVELS)
    return clamped if clamped in ACP_THOUGHT_LEVELS else None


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
    if name == HERMES_TOOLS_MCP_SERVER_NAME:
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
        return _stdio_entry(name, raw_cfg)
    url = raw_cfg.get("url")
    if isinstance(url, str) and url.strip():
        return _http_entry(name, raw_cfg)
    logger.debug("skipping MCP server %s: neither command nor url", name)
    return (None, [])


def _stdio_entry(name: str, cfg: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    command = str(cfg.get("command", "")).strip()
    raw_args = cfg.get("args")
    args = [str(item) for item in raw_args] if isinstance(raw_args, (list, tuple)) else []
    env_items: list[dict[str, str]] = []
    secrets: list[str] = []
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
    secrets: list[str] = []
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
    try:
        value = get_secret(name, None)
    except Exception:
        value = None
    if value is None:
        value = os.environ.get(name)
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
    upper = key.upper()
    return any(token in upper for token in _SECRET_KEY_TOKENS)


def _looks_redactable(value: str) -> bool:
    try:
        return redact_sensitive_text(value, force=True) != value
    except Exception:
        return False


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


def _plugin_config_mode() -> str:
    try:
        cfg = load_config_readonly()
    except (Exception, SystemExit):
        return ""
    if not isinstance(cfg, dict):
        return ""
    plugins = cfg.get("plugins")
    entries = plugins.get("entries") if isinstance(plugins, dict) else None
    entry = entries.get(_PLUGIN_NAME) if isinstance(entries, dict) else None
    mode = entry.get("mode") if isinstance(entry, dict) else None
    return mode if isinstance(mode, str) else ""
