"""Session config: prompt composition, effort/mode resolution, forwarded MCP servers."""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace

import pytest

import session_config
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from session_config import (
    ACP_MODES,
    ACP_THOUGHT_LEVELS,
    ForwardedMcpConfig,
    compose_system_prompt,
    load_forwarded_mcp_servers,
    mcp_servers_fingerprint,
    prompt_fingerprint,
    resolve_acp_mode,
    resolve_thought_level,
    split_model_effort,
)

_UNSET = "${NOT_SET_IN_THIS_TEST}"


def _empty_config() -> dict:
    return {"mcp_servers": {}}


# --- compose_system_prompt -------------------------------------------------


def test_compose_orders_base_then_ephemeral() -> None:
    agent = SimpleNamespace(
        _cached_system_prompt="  Base prompt.  ",
        ephemeral_system_prompt="Ephemeral addendum.",
    )
    assert compose_system_prompt(agent) == "Base prompt.\n\nEphemeral addendum."


def test_compose_handles_missing_and_non_string_sources() -> None:
    assert compose_system_prompt(SimpleNamespace()) == ""
    assert compose_system_prompt(None) == ""
    assert compose_system_prompt(SimpleNamespace(_cached_system_prompt=123)) == ""
    assert compose_system_prompt(SimpleNamespace(_cached_system_prompt="Only base.")) == "Only base."
    assert (
        compose_system_prompt(
            SimpleNamespace(_cached_system_prompt="   ", ephemeral_system_prompt="Eph")
        )
        == "Eph"
    )
    assert (
        compose_system_prompt(
            SimpleNamespace(_cached_system_prompt=["a"], ephemeral_system_prompt=None)
        )
        == ""
    )


def test_compose_scrubs_longest_secret_first() -> None:
    agent = SimpleNamespace(_cached_system_prompt="auth abcdef1234 plus abcdef")
    out = compose_system_prompt(
        agent, extra_secrets=["abcdef", "abcdef1234", "", None, "abcdef"]
    )
    assert out == "auth <REDACTED> plus <REDACTED>"
    assert "1234" not in out


# --- prompt_fingerprint ----------------------------------------------------


def test_prompt_fingerprint_empty_is_empty() -> None:
    assert prompt_fingerprint("") == ""
    assert prompt_fingerprint(None) == ""


def test_prompt_fingerprint_is_deterministic_sha256() -> None:
    first = prompt_fingerprint("prompt A")
    assert first == prompt_fingerprint("prompt A")
    assert len(first) == 64
    assert first != prompt_fingerprint("prompt B")


# --- split_model_effort ----------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-3-pro-xhigh", ("gemini-3-pro", "xhigh")),
        ("gemini-3-pro-high", ("gemini-3-pro", "high")),
        ("gemini-3-pro-medium", ("gemini-3-pro", "medium")),
        ("claude-low", ("claude", "low")),
        ("  gemini-3-pro-high  ", ("gemini-3-pro", "high")),
        ("HIGH-CASE-HIGH", ("HIGH-CASE", "high")),
        ("plain-model", ("plain-model", None)),
        ("", ("", None)),
        ("   ", ("", None)),
        (None, ("", None)),
        ("-high", ("", None)),
    ],
)
def test_split_model_effort(model_id, expected) -> None:
    assert split_model_effort(model_id) == expected


# --- resolve_thought_level -------------------------------------------------


@pytest.mark.parametrize(
    ("rc", "expected"),
    [
        (None, None),
        ("high", None),
        ([], None),
        ({}, None),
        ({"enabled": False, "effort": "high"}, "low"),
        ({"enabled": False}, "low"),
        ({"effort": "minimal"}, "low"),
        ({"effort": "low"}, "low"),
        ({"effort": "medium"}, "medium"),
        ({"effort": "high"}, "high"),
        ({"effort": "HIGH"}, "high"),
        ({"effort": "xhigh"}, "xhigh"),
        ({"effort": "max"}, "xhigh"),
        ({"effort": "ultra"}, "xhigh"),
        ({"effort": "unrecognized"}, None),
        ({"effort": ""}, None),
        ({"effort": None}, None),
    ],
)
def test_resolve_thought_level(rc, expected) -> None:
    assert resolve_thought_level(SimpleNamespace(reasoning_config=rc)) == expected
    assert resolve_thought_level(SimpleNamespace()) is None


def test_thought_level_ladder_is_the_acp_wire() -> None:
    assert ACP_THOUGHT_LEVELS == ("low", "medium", "high", "xhigh")


# --- resolve_acp_mode ------------------------------------------------------


def _patch_plugin_mode(monkeypatch, mode) -> None:
    monkeypatch.setattr(
        session_config,
        "load_config_readonly",
        lambda: {"plugins": {"entries": {"hermes-agy": {"mode": mode}}}},
    )


def test_acp_mode_agent_wins_over_config(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_TERMINAL_SECURITY_MODE", raising=False)
    _patch_plugin_mode(monkeypatch, "plan")
    assert resolve_acp_mode(SimpleNamespace(acp_mode="accept-edits")) == "accept-edits"
    assert resolve_acp_mode(SimpleNamespace(acp_mode="  PLAN  ")) == "plan"
    assert resolve_acp_mode(SimpleNamespace()) == "plan"


def test_acp_mode_invalid_agent_value_falls_through(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_TERMINAL_SECURITY_MODE", raising=False)
    _patch_plugin_mode(monkeypatch, "")
    assert resolve_acp_mode(SimpleNamespace(acp_mode="yolo")) == "default"
    assert resolve_acp_mode(SimpleNamespace(acp_mode="unrestricted")) == "default"
    assert resolve_acp_mode(SimpleNamespace(acp_mode="auto")) == "default"


@pytest.mark.parametrize("security", ["plan", "read-only", "READONLY"])
def test_acp_mode_security_mode_maps_to_plan(monkeypatch, security) -> None:
    _patch_plugin_mode(monkeypatch, "")
    monkeypatch.setenv("HERMES_TERMINAL_SECURITY_MODE", security)
    assert resolve_acp_mode(SimpleNamespace()) == "plan"


@pytest.mark.parametrize("security", ["yolo", "unrestricted", "auto", "full"])
def test_acp_mode_never_bypasses_guards(monkeypatch, security) -> None:
    _patch_plugin_mode(monkeypatch, "")
    monkeypatch.setenv("HERMES_TERMINAL_SECURITY_MODE", security)
    assert resolve_acp_mode(SimpleNamespace()) == "default"


def test_acp_mode_survives_unreadable_config(monkeypatch) -> None:
    def _unavailable():
        raise SystemExit("config backend unavailable")

    monkeypatch.setattr(session_config, "load_config_readonly", _unavailable)
    monkeypatch.delenv("HERMES_TERMINAL_SECURITY_MODE", raising=False)
    assert resolve_acp_mode(SimpleNamespace()) == "default"


def test_acp_modes_never_include_bypass_values() -> None:
    assert ACP_MODES == frozenset({"default", "plan", "accept-edits"})


# --- load_forwarded_mcp_servers -------------------------------------------


def test_stdio_server_entry_and_secrets(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            "github": {
                "command": "npx",
                "args": ["-y", "server-github"],
                "env": {"GITHUB_TOKEN": "gh-token-value-123", "DEBUG": "1"},
            }
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert isinstance(out, ForwardedMcpConfig)
    assert len(out.entries) == 1
    entry = out.entries[0]
    assert entry == {
        "name": "github",
        "command": "npx",
        "args": ["-y", "server-github"],
        "env": [
            {"name": "DEBUG", "value": "1"},
            {"name": "GITHUB_TOKEN", "value": "gh-token-value-123"},
        ],
    }
    assert "type" not in entry
    assert out.secrets == ("gh-token-value-123",)
    assert out.fingerprint == mcp_servers_fingerprint(out.entries)
    assert len(out.fingerprint) == 64
    assert "gh-token-value-123" not in out.fingerprint


def test_http_server_entry_and_header_secrets(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            "api": {
                "url": "https://mcp.example.com/mcp",
                "headers": {
                    "Authorization": "Bearer abcdef123456",
                    "Accept": "application/json",
                },
            }
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert out.entries == (
        {
            "type": "http",
            "name": "api",
            "url": "https://mcp.example.com/mcp",
            "headers": [
                {"name": "Accept", "value": "application/json"},
                {"name": "Authorization", "value": "Bearer abcdef123456"},
            ],
        },
    )
    assert out.secrets == ("Bearer abcdef123456",)


def test_short_values_are_never_treated_as_secrets() -> None:
    config = {
        "mcp_servers": {
            "local": {"command": "run", "env": {"DEBUG": "1", "MODE": "true"}},
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert out.secrets == ()
    assert [item["value"] for item in out.entries[0]["env"]] == ["1", "true"]


def test_credential_shaped_value_under_benign_key_is_a_secret() -> None:
    config = {
        "mcp_servers": {
            "local": {"command": "run", "env": {"VALUE": "password=hunter2hunter2"}},
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert out.secrets == ("password=hunter2hunter2",)


def test_env_references_resolve_through_get_secret_and_environ(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    monkeypatch.delenv(_UNSET[2:-1], raising=False)
    secrets = {"MCP_TOKEN": "tok-value-abcdef", "ODOO_DB": "dbname"}
    monkeypatch.setattr(
        session_config, "get_secret", lambda name, default=None: secrets.get(name, default)
    )
    config = {
        "mcp_servers": {
            "web": {
                "command": "run",
                "env": {
                    "DB": "${ODOO_DB}",
                    "TOKEN": "${env:MCP_TOKEN}",
                    "MISSING": _UNSET,
                    "WRAPPED": "prefix-" + _UNSET,
                },
            }
        }
    }
    out = load_forwarded_mcp_servers(config)
    env = {item["name"]: item["value"] for item in out.entries[0]["env"]}
    assert env["DB"] == "dbname"
    assert env["TOKEN"] == "tok-value-abcdef"
    assert "MISSING" not in env
    assert env["WRAPPED"] == "prefix-" + _UNSET
    assert out.secrets == ("tok-value-abcdef",)


def test_env_reference_falls_back_to_environ_when_scope_raises(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    monkeypatch.setenv("MCP_TOKEN", "from-environ-123")

    def _unscoped(name, default=None):
        raise RuntimeError("no profile scope")

    monkeypatch.setattr(session_config, "get_secret", _unscoped)
    config = {"mcp_servers": {"web": {"command": "run", "env": {"TOKEN": "${MCP_TOKEN}"}}}}
    out = load_forwarded_mcp_servers(config)
    assert out.entries[0]["env"] == [{"name": "TOKEN", "value": "from-environ-123"}]


def test_unresolved_remote_reference_skips_http_server(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    monkeypatch.delenv(_UNSET[2:-1], raising=False)
    monkeypatch.setattr(session_config, "get_secret", lambda name, default=None: default)
    config = {
        "mcp_servers": {
            "bad-url": {"url": "https://" + _UNSET + "/mcp"},
            "bad-header": {
                "url": "https://mcp.example.com/mcp",
                "headers": {"Authorization": "Bearer " + _UNSET},
            },
            "good": {"url": "https://mcp.example.com/sse"},
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert [entry["name"] for entry in out.entries] == ["good"]


def os_environ_miss(name, default=None):
    return default


def test_oauth_server_without_static_headers_is_skipped(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            "oauth": {"url": "https://oauth.example.com/mcp", "oauth": {"client_id": "abc"}},
            "oauth-static": {
                "url": "https://static.example.com/mcp",
                "oauth": {"client_id": "abc"},
                "headers": {"Authorization": "Bearer abcdef123456"},
            },
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert [entry["name"] for entry in out.entries] == ["oauth-static"]


def test_invalid_and_duplicate_entries_are_skipped(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            HERMES_TOOLS_MCP_SERVER_NAME: {"command": "hermes-tools-dup"},
            "disabled": {"command": "run", "enabled": False},
            "not-a-map": "nope",
            "nothing-usable": {"foo": 1},
            "ftp": {"url": "ftp://example.com/x"},
            "  ": {"command": "run"},
            "": {"command": "run"},
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert out.entries == ()
    assert out.fingerprint == ""
    assert out.secrets == ()


def test_entries_are_sorted_by_server_name(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            "zeta": {"command": "z"},
            "alpha": {"command": "a"},
            "mike": {"command": "m"},
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert [entry["name"] for entry in out.entries] == ["alpha", "mike", "zeta"]


def test_safe_mode_disables_forwarding(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    config = {"mcp_servers": {"docs": {"command": "run"}}}
    assert load_forwarded_mcp_servers(config) == ForwardedMcpConfig((), "", ())


def test_unreadable_config_degrades_to_empty(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)

    def _unavailable():
        raise SystemExit("config backend unavailable")

    monkeypatch.setattr(session_config, "load_config_readonly", _unavailable)
    assert load_forwarded_mcp_servers() == ForwardedMcpConfig((), "", ())

    monkeypatch.setattr(
        session_config, "load_config_readonly", lambda: {"no_servers": True}
    )
    assert load_forwarded_mcp_servers() == ForwardedMcpConfig((), "", ())

    monkeypatch.setattr(session_config, "load_config_readonly", lambda: _empty_config())
    assert load_forwarded_mcp_servers() == ForwardedMcpConfig((), "", ())


def test_loads_config_when_none_passed(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    monkeypatch.setattr(
        session_config,
        "load_config_readonly",
        lambda: {"mcp_servers": {"docs": {"command": "run-docs"}}},
    )
    out = load_forwarded_mcp_servers()
    assert [entry["name"] for entry in out.entries] == ["docs"]


def test_fingerprint_is_deterministic_and_value_sensitive(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    config = {
        "mcp_servers": {
            "github": {"command": "npx", "env": {"GITHUB_TOKEN": "gh-token-value-123"}}
        }
    }
    first = load_forwarded_mcp_servers(config)
    second = load_forwarded_mcp_servers(copy.deepcopy(config))
    assert first.fingerprint == second.fingerprint
    rotated = copy.deepcopy(config)
    rotated["mcp_servers"]["github"]["env"]["GITHUB_TOKEN"] = "gh-token-value-456"
    third = load_forwarded_mcp_servers(rotated)
    assert third.fingerprint != first.fingerprint
    assert third.secrets == ("gh-token-value-456",)


def test_fingerprint_never_contains_a_secret_value(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    secret = "super-secret-token-value"
    config = {
        "mcp_servers": {
            "github": {"command": "npx", "env": {"GITHUB_TOKEN": secret}},
            "api": {
                "url": "https://mcp.example.com/mcp",
                "headers": {"Authorization": "Bearer " + secret},
            },
        }
    }
    out = load_forwarded_mcp_servers(config)
    assert secret not in out.fingerprint
    assert out.secrets == ("Bearer " + secret, secret)


def test_skip_logs_do_not_leak_values(monkeypatch, caplog) -> None:
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    secret = "super-secret-token-value"
    config = {
        "mcp_servers": {
            "oauth": {"url": "https://oauth.example.com/mcp", "oauth": {"client_id": secret}},
            "unresolved": {"url": "https://" + _UNSET + "/mcp"},
        }
    }
    with caplog.at_level(logging.DEBUG):
        load_forwarded_mcp_servers(config)
    assert secret not in caplog.text


# --- mcp_servers_fingerprint ----------------------------------------------


def test_mcp_servers_fingerprint_empty_when_no_entries() -> None:
    assert mcp_servers_fingerprint([]) == ""
    assert mcp_servers_fingerprint(()) == ""


def test_mcp_servers_fingerprint_is_stable_and_order_sensitive() -> None:
    first = {"name": "a", "command": "x", "env": [{"name": "K", "value": "v1"}]}
    second = {"name": "b", "command": "y"}
    left = mcp_servers_fingerprint([first, second])
    assert left == mcp_servers_fingerprint([dict(first), dict(second)])
    assert left != mcp_servers_fingerprint([second, first])


def test_session_config_exports_its_contract() -> None:
    assert set(session_config.__all__) == {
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
    }
