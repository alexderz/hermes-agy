"""Error types, text classification, and the real delegated-runtime fallback."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from agent.turn_recovery import activate_delegated_runtime_fallback
from errors import (
    AcpRejectedError,
    AgyExitedError,
    AgyNotFoundError,
    AgyPromptTimeoutError,
    AuthRequiredError,
    CallerKindRefusedError,
    classify_error_text,
    is_auth_failure_text,
    is_cold_mcp_preload_warning,
)
from fakes import FallbackAgent

_ROOT = Path(__file__).resolve().parents[1]
_MODULES = (
    "acp_client.py",
    "errors.py",
    "mcp_attach.py",
    "project_dirs.py",
    "history_seed.py",
    "model_catalog.py",
)
_BANNED = ("429", "rate", "quota", "billing", "overloaded")
_FORBIDDEN_MODULES = {
    "agent.error_classifier",
    "plugins.t3_provider",
    "t3_provider",
    "hermes_cli.providers",
    "tools.approval_context",
    "hermes_home_key",
    "docs.poc",
}
_CREDENTIAL_NAMES = (
    "antigravity-oauth-token",
    "jetski-standalone-oauth-token",
    "Keychains",
)


def _assert_clean(text: str) -> None:
    lowered = text.lower()
    for word in _BANNED:
        assert word not in lowered


def test_attribution_and_no_private_or_credential_references() -> None:
    errors_src = (_ROOT / "errors.py").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 soyelmismo" in errors_src
    assert "Copyright (c) 2026 Alex Derzhi" in errors_src
    assert "Derived from antigravity-subscription-directsdk (MIT)" in errors_src
    for name in _MODULES:
        source = (_ROOT / name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                assert module not in _FORBIDDEN_MODULES
                assert not module.startswith("plugins.t3")
                assert not module.startswith("docs.poc")
                assert "error_classifier" not in module
        for banned in _CREDENTIAL_NAMES:
            assert banned not in source


def test_refusal_and_auth_messages_omit_fallback_words() -> None:
    refusal = CallerKindRefusedError("oneshot")
    assert refusal.code == "caller_kind_refused:oneshot"
    assert "oneshot" in str(refusal)
    _assert_clean(str(refusal))
    _assert_clean(str(CallerKindRefusedError("subagent")))
    auth = AuthRequiredError()
    assert auth.code == "auth_required"
    _assert_clean(str(auth))
    assert AgyNotFoundError().code == "agy_not_found"
    assert AgyPromptTimeoutError().code == "agy_prompt_timeout"
    assert AgyExitedError(3).code == "agy_exited:3"
    rejected = AcpRejectedError("session/load", rpc_code=-32601)
    assert rejected.code == "acp_rejected:session/load"


@pytest.mark.parametrize(
    ("text", "reason", "eligible"),
    [
        ("billing hard limit", "billing", True),
        ("insufficient credits", "billing", True),
        ("payment required", "billing", True),
        ("quota exceeded", "billing", True),
        ("quota exceeded, please retry", "rate_limit", True),
        ("upstream_rate_limit", "upstream_rate_limit", True),
        ("upstream rate limit", "upstream_rate_limit", True),
        ("resource exhausted", "rate_limit", True),
        ("429", "rate_limit", True),
        ("status 429", "rate_limit", True),
        ("14290", "unknown", False),
        ("overloaded", "overloaded", False),
        ("provider overloaded", "overloaded", False),
        ("overloaded: quota exceeded", "billing", True),
        ("context deadline exceeded during mcp preload", "cold_mcp_preload", False),
        ("context deadline exceeded", "timeout", False),
        ("not logged in", "auth_required", False),
        ("credential file absent", "unknown", False),
        ("caller_kind_refused:oneshot", "unknown", False),
        ("auth_required", "auth_required", False),
    ],
)
def test_classify_error_text(text: str, reason: str, eligible: bool) -> None:
    assert classify_error_text(text) == (reason, eligible)


def test_auth_and_cold_mcp_helpers() -> None:
    assert is_auth_failure_text("You are not logged in") is True
    assert is_auth_failure_text("provider overloaded") is False
    assert is_cold_mcp_preload_warning(
        "context deadline exceeded while preloading MCP tools"
    ) is True
    assert is_cold_mcp_preload_warning("context deadline exceeded") is False
    assert is_cold_mcp_preload_warning("mcp server ready") is False


def test_real_delegated_runtime_fallback_matrix() -> None:
    """The Hermes fallback helper, not a reimplementation of its classifier."""
    cases = (
        ("overloaded", False, None),
        ("billing hard limit", True, "billing"),
        ("rate_limit", True, "rate_limit"),
        ("caller_kind_refused:oneshot", False, None),
        ("auth_required", False, None),
        ("billing", False, None),
    )
    for text, expected, reason in cases:
        agent = FallbackAgent()
        activated = activate_delegated_runtime_fallback(agent, {"error": text})
        assert activated is expected
        if expected:
            assert [item.value for item in agent.reasons] == [reason]
        else:
            assert agent.reasons == []
