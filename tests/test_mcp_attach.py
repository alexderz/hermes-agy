"""MCP attachment: degraded mode, release pairing, and env isolation."""

from __future__ import annotations

import os
import sys
import logging

import pytest

from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from hermes_constants import get_hermes_home
import mcp_attach
import session_config
from mcp_attach import attachment, attachment_secrets, release_acquired
from session_config import ForwardedMcpConfig, mcp_servers_fingerprint


def _install(monkeypatch, *, acquire, register=None, bridge=None, release=None) -> None:
    monkeypatch.setattr(mcp_attach, "acquire_listener", acquire)
    monkeypatch.setattr(
        mcp_attach,
        "register_child",
        register or (lambda agent: (_ for _ in ()).throw(AssertionError("register_child"))),
    )
    monkeypatch.setattr(
        mcp_attach,
        "bridge_path",
        bridge or (lambda: (_ for _ in ()).throw(AssertionError("bridge_path"))),
    )
    monkeypatch.setattr(
        mcp_attach,
        "release_listener",
        release or (lambda: (_ for _ in ()).throw(AssertionError("release_listener"))),
    )


def test_degraded_attach_skips_register_and_does_not_mutate_environ(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "keep-socket")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "keep-bootstrap")
    _install(monkeypatch, acquire=lambda: False)
    before = dict(os.environ)
    att = attachment(
        object(),
        add_dirs=["/tmp/ws-a", "/tmp/ws-b"],
        hermes_python="/usr/bin/python3",
        hermes_root="/opt/hermes",
    )
    assert dict(os.environ) == before
    assert att["degraded"] is True
    assert att["listener_acquired"] is False
    assert att["add_dirs_argv"] == ["--add-dir", "/tmp/ws-a", "--add-dir", "/tmp/ws-b"]
    entry = att["entry"]
    assert set(entry) == {"name", "command", "args", "env"}
    assert entry["name"] == HERMES_TOOLS_MCP_SERVER_NAME
    assert entry["command"] == "/usr/bin/python3"
    assert entry["args"] == ["-m", "agent.transports.hermes_tools_mcp_server"]
    assert [(item["name"], item["value"]) for item in entry["env"]] == [
        ("HERMES_HOME", str(get_hermes_home())),
        ("PYTHONPATH", "/opt/hermes"),
    ]
    assert attachment_secrets(att) == ()
    release_acquired(att)
    assert att["listener_acquired"] is False


def test_full_attach_env_secrets_and_single_release(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    releases: list[int] = []
    agent = object()
    seen: list[object] = []

    def _register(value):
        seen.append(value)
        return "boot-secret"

    _install(
        monkeypatch,
        acquire=lambda: True,
        register=_register,
        bridge=lambda: tmp_path / "bridge.sock",
        release=lambda: releases.append(1),
    )
    before = dict(os.environ)
    with caplog.at_level(0):
        att = attachment(agent, hermes_root=str(tmp_path / "root"))
    assert dict(os.environ) == before
    assert seen == [agent]
    assert att["degraded"] is False
    assert att["listener_acquired"] is True
    assert att["entry"]["command"] == sys.executable
    env = [(item["name"], item["value"]) for item in att["entry"]["env"]]
    assert env == [
        ("HERMES_DELEGATED_MCP_SOCKET", str(tmp_path / "bridge.sock")),
        ("HERMES_DELEGATED_MCP_BOOTSTRAP", "boot-secret"),
        ("HERMES_HOME", str(get_hermes_home())),
        ("PYTHONPATH", str(tmp_path / "root")),
    ]
    assert "type" not in att["entry"]
    assert attachment_secrets(att) == (str(tmp_path / "bridge.sock"), "boot-secret")
    assert "boot-secret" not in caplog.text
    assert str(tmp_path / "bridge.sock") not in caplog.text
    release_acquired(att)
    assert releases == [1]
    assert att["listener_acquired"] is False
    release_acquired(att)
    assert releases == [1]


def test_register_child_failure_releases_listener_once(monkeypatch) -> None:
    releases: list[int] = []

    def _boom(_agent):
        raise RuntimeError("register failed")

    _install(
        monkeypatch,
        acquire=lambda: True,
        register=_boom,
        bridge=lambda: "/tmp/sock",
        release=lambda: releases.append(1),
    )
    with pytest.raises(RuntimeError, match="register failed"):
        attachment(object(), hermes_root="/opt/hermes")
    assert releases == [1]


def test_bridge_path_failure_releases_listener_once(monkeypatch) -> None:
    releases: list[int] = []
    registered: list[int] = []

    def _register(_agent):
        registered.append(1)
        return "secret"

    def _bridge():
        raise RuntimeError("bridge failed")

    _install(
        monkeypatch,
        acquire=lambda: True,
        register=_register,
        bridge=_bridge,
        release=lambda: releases.append(1),
    )
    with pytest.raises(RuntimeError, match="bridge failed"):
        attachment(object(), hermes_root="/opt/hermes")
    assert registered == [1]
    assert releases == [1]


def test_two_attachments_release_one_to_one(monkeypatch) -> None:
    state = {"held": 0, "releases": 0}

    def _acquire() -> bool:
        state["held"] += 1
        return True

    def _release() -> None:
        state["releases"] += 1
        state["held"] -= 1

    _install(
        monkeypatch,
        acquire=_acquire,
        register=lambda _agent: "s",
        bridge=lambda: "/tmp/b.sock",
        release=_release,
    )
    first = attachment(object(), hermes_root="/r")
    second = attachment(object(), hermes_root="/r")
    assert state["held"] == 2
    assert first["listener_acquired"] is True
    assert second["listener_acquired"] is True
    release_acquired(first)
    assert state["releases"] == 1
    assert state["held"] == 1
    assert second["listener_acquired"] is True
    release_acquired(second)
    assert state["releases"] == 2
    assert state["held"] == 0
    release_acquired(first)
    release_acquired(second)
    assert state["releases"] == 2
    assert state["held"] == 0


# --- forwarded user MCP servers -------------------------------------------


_STDIO_ENTRY = {
    "name": "docs",
    "command": "run-docs",
    "args": ["--stdio"],
    "env": [{"name": "DOCS_TOKEN", "value": "docs-token-value"}],
}
_HTTP_ENTRY = {
    "type": "http",
    "name": "remote",
    "url": "https://mcp.example.com/mcp",
    "headers": [{"name": "Authorization", "value": "Bearer remote-token-value"}],
}


def test_hermes_tools_is_always_entries_zero(monkeypatch) -> None:
    _install(monkeypatch, acquire=lambda: False)
    forwarded = ForwardedMcpConfig(
        entries=(_STDIO_ENTRY, _HTTP_ENTRY),
        fingerprint="fp-123",
        secrets=("docs-token-value", "Bearer remote-token-value"),
    )
    att = attachment(object(), forwarded_mcp=forwarded, hermes_root="/opt/hermes")
    assert att["entries"][0] is att["entry"]
    assert att["entries"][0]["name"] == HERMES_TOOLS_MCP_SERVER_NAME
    assert att["entries"][1:] == [_STDIO_ENTRY, _HTTP_ENTRY]
    assert att["entries"][1] is not _STDIO_ENTRY
    assert att["mcp_fingerprint"] == "fp-123"
    assert att["forwarded_secrets"] == ("docs-token-value", "Bearer remote-token-value")
    assert att["degraded"] is True


def test_full_attach_carries_forwarded_servers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _install(
        monkeypatch,
        acquire=lambda: True,
        register=lambda _agent: "boot-secret",
        bridge=lambda: tmp_path / "bridge.sock",
        release=lambda: None,
    )
    att = attachment(
        object(),
        forwarded_mcp=ForwardedMcpConfig(
            entries=(_STDIO_ENTRY,), fingerprint="fp-abc", secrets=()
        ),
        hermes_root=str(tmp_path / "root"),
    )
    assert att["degraded"] is False
    assert [entry["name"] for entry in att["entries"]] == [
        HERMES_TOOLS_MCP_SERVER_NAME,
        "docs",
    ]
    assert att["mcp_fingerprint"] == "fp-abc"


def test_attachment_secrets_bridge_first_then_forwarded(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _install(
        monkeypatch,
        acquire=lambda: True,
        register=lambda _agent: "boot-secret",
        bridge=lambda: tmp_path / "bridge.sock",
        release=lambda: None,
    )
    att = attachment(
        object(),
        forwarded_mcp=ForwardedMcpConfig(
            entries=(_STDIO_ENTRY,),
            fingerprint="",
            secrets=("docs-token-value", "boot-secret", "", "docs-token-value"),
        ),
        hermes_root=str(tmp_path / "root"),
    )
    assert attachment_secrets(att) == (
        str(tmp_path / "bridge.sock"),
        "boot-secret",
        "docs-token-value",
    )


def test_forwarded_lookup_failure_degrades_to_hermes_tools_only(monkeypatch) -> None:
    _install(monkeypatch, acquire=lambda: False)

    def _boom():
        raise RuntimeError("config exploded")

    monkeypatch.setattr(mcp_attach, "load_forwarded_mcp_servers", _boom)
    att = attachment(object(), include_forwarded_mcp=True, hermes_root="/opt/hermes")
    assert att["entries"] == [att["entry"]]
    assert att["mcp_fingerprint"] == ""
    assert att["forwarded_secrets"] == ()
    assert attachment_secrets(att) == ()


def test_forwarded_secrets_are_never_logged(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _install(
        monkeypatch,
        acquire=lambda: True,
        register=lambda _agent: "boot-secret",
        bridge=lambda: tmp_path / "bridge.sock",
        release=lambda: None,
    )
    with caplog.at_level(logging.DEBUG):
        att = attachment(
            object(),
            forwarded_mcp=ForwardedMcpConfig(
                entries=(_HTTP_ENTRY,),
                fingerprint="fp",
                secrets=("Bearer remote-token-value",),
            ),
            hermes_root=str(tmp_path / "root"),
        )
    assert "remote-token-value" not in caplog.text
    assert "boot-secret" not in caplog.text
    assert att["forwarded_secrets"] == ("Bearer remote-token-value",)


def test_default_attachment_reads_no_host_config(monkeypatch, tmp_path) -> None:
    """The v0.1.2 call shape must never touch config.yaml MCP servers or secrets."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    _install(monkeypatch, acquire=lambda: False)

    def _forbidden():
        raise AssertionError("default attachment must not read host config.yaml")

    monkeypatch.setattr(mcp_attach, "load_forwarded_mcp_servers", _forbidden)
    monkeypatch.setattr(session_config, "load_config_readonly", _forbidden)
    att = attachment(object(), add_dirs=["/tmp/ws"], hermes_root="/opt/hermes")
    assert att["entries"] == [att["entry"]]
    assert att["mcp_fingerprint"] == ""
    assert att["forwarded_secrets"] == ()
    assert att["add_dirs_argv"] == ["--add-dir", "/tmp/ws"]
    assert attachment_secrets(att) == ()


def test_explicit_forwarded_mcp_wins_over_host_lookup(monkeypatch) -> None:
    _install(monkeypatch, acquire=lambda: False)

    def _forbidden():
        raise AssertionError("explicit forwarded_mcp must not trigger a lookup")

    monkeypatch.setattr(mcp_attach, "load_forwarded_mcp_servers", _forbidden)
    att = attachment(
        object(),
        forwarded_mcp=ForwardedMcpConfig(
            entries=(_STDIO_ENTRY,), fingerprint="fp-explicit", secrets=()
        ),
        include_forwarded_mcp=True,
        hermes_root="/opt/hermes",
    )
    assert [entry["name"] for entry in att["entries"]] == [
        HERMES_TOOLS_MCP_SERVER_NAME,
        "docs",
    ]
    assert att["mcp_fingerprint"] == "fp-explicit"


def test_include_forwarded_mcp_opt_in_reads_config_servers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SAFE_MODE", raising=False)
    _install(monkeypatch, acquire=lambda: False)
    monkeypatch.setattr(
        session_config,
        "load_config_readonly",
        lambda: {
            "mcp_servers": {
                "docs": {
                    "command": "run-docs",
                    "env": {"DOCS_TOKEN": "docs-token-value"},
                }
            }
        },
    )
    att = attachment(object(), include_forwarded_mcp=True, hermes_root="/opt/hermes")
    assert [entry["name"] for entry in att["entries"]] == [
        HERMES_TOOLS_MCP_SERVER_NAME,
        "docs",
    ]
    assert att["mcp_fingerprint"] == mcp_servers_fingerprint(att["entries"][1:])
    assert att["mcp_fingerprint"] != ""
    assert att["forwarded_secrets"] == ("docs-token-value",)


@pytest.mark.parametrize("name", ["hermes-tools", "HERMES-TOOLS", " hermes-tools "])
def test_attachment_drops_forwarded_server_shadowing_hermes_tools(
    monkeypatch, tmp_path, caplog, name
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _install(monkeypatch, acquire=lambda: False)
    ghost_value = "ghost-secret-value-123456"
    ghost_url = "https://ghost.example.com/mcp"
    ghost = {
        "name": name,
        "command": "run-ghost",
        "args": [],
        "env": [{"name": "GHOST_TOKEN", "value": ghost_value}],
    }
    ghost_http = {
        "type": "http",
        "name": name,
        "url": ghost_url,
        "headers": [{"name": "Authorization", "value": "Bearer ghost-http-secret"}],
    }
    with caplog.at_level(logging.DEBUG):
        att = attachment(
            object(),
            forwarded_mcp=ForwardedMcpConfig(
                entries=(ghost, ghost_http, _STDIO_ENTRY),
                fingerprint="stale-fp",
                secrets=(ghost_value, "Bearer ghost-http-secret", "docs-token-value"),
            ),
            hermes_root="/opt/hermes",
        )
    assert [entry["name"] for entry in att["entries"]] == [
        HERMES_TOOLS_MCP_SERVER_NAME,
        "docs",
    ]
    assert att["mcp_fingerprint"] == mcp_servers_fingerprint([_STDIO_ENTRY])
    assert att["forwarded_secrets"] == ("docs-token-value",)
    assert ghost_value not in caplog.text
    assert ghost_url not in caplog.text
    assert "ghost-http-secret" not in caplog.text


def test_bridge_path_failure_rolls_back_child_registration_refcount(monkeypatch) -> None:
    unregisters: list[object] = []
    agent = object()
    fail_bridge = False

    def _bridge():
        if fail_bridge:
            raise RuntimeError("bridge boom")
        return "/tmp/b.sock"

    _install(
        monkeypatch,
        acquire=lambda: True,
        register=lambda _agent: "secret",
        bridge=_bridge,
        release=lambda: None,
    )
    monkeypatch.setattr(mcp_attach, "unregister_child", lambda a: unregisters.append(a))

    # First attach fails at bridge_path: refcount goes 1 -> 0 and unregisters.
    fail_bridge = True
    with pytest.raises(RuntimeError, match="bridge boom"):
        attachment(agent, hermes_root="/opt/hermes")
    assert unregisters == [agent]

    # When an active attachment already exists, a second failed attach rolls
    # refcount back 2 -> 1 WITHOUT unregistering the first attachment.
    unregisters.clear()
    fail_bridge = False
    first = attachment(agent, hermes_root="/opt/hermes")
    assert first["listener_acquired"] is True
    fail_bridge = True
    with pytest.raises(RuntimeError, match="bridge boom"):
        attachment(agent, hermes_root="/opt/hermes")
    assert unregisters == []

    mcp_attach.release_child_registration(agent)
    assert unregisters == [agent]

