"""Offline end-to-end turns. The agy child is the fake process, not a real binary."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from agent.redact import redact_sensitive_text
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from agent.turn_recovery import activate_delegated_runtime_fallback
from approval_policy import set_surface_fn
from errors import AuthRequiredError
from fakes import FallbackAgent, write_projects_db
from fakes_proc import PERMISSION_OPTIONS, McpProbe, boot
from test_runtime import hermes_agy_registered
from gateway.session_finite import finite_turn_scope
from history_seed import _FENCE_BEGIN, _FENCE_END
from project_dirs import dirs_fingerprint
import approval_policy
import runtime
import session_proc
from session_proc import close_session, has_live
from tools.approval import (
    approve_session,
    clear_session,
    is_approval_bypass_active,
    is_approved,
)
from tools.approval_context import (
    get_current_session_key,
    reset_current_session_key,
    set_current_session_key,
)
from tools.thread_context import propagate_context_to_thread


_BANNED = ("429", "rate", "quota", "billing", "overloaded")
_LEAKY_APPROVAL_ENV = (
    "HERMES_EXEC_ASK",
    "HERMES_GATEWAY_SESSION",
    "HERMES_INTERACTIVE",
    "HERMES_SESSION_PLATFORM",
    "HERMES_SESSION_KEY",
    "HERMES_YOLO_MODE",
)
_TOOL = "mcp_hermes-tools_todo_list"


@pytest.fixture(autouse=True)
def _reset(monkeypatch) -> None:
    for name in _LEAKY_APPROVAL_ENV:
        monkeypatch.delenv(name, raising=False)
    set_surface_fn(None)
    runtime.requeued_steers.clear()
    yield
    session_proc.close_all()
    set_surface_fn(None)
    clear_session("sess-A")
    clear_session("sess-B")
    clear_session("default")


def _methods(report: dict) -> list[str]:
    return [item.get("method", "") for item in report.get("methods") or []]


def _prompt_text(report: dict) -> str:
    for item in reversed(report.get("methods") or []):
        if item.get("method") != "session/prompt":
            continue
        parts = (item.get("params") or {}).get("prompt") or []
        if parts and isinstance(parts[0], dict):
            return str(parts[0].get("text") or "")
    return ""


def _clean(text: str) -> None:
    lowered = text.lower()
    for word in _BANNED:
        assert word not in lowered, text


def _wait_until(pred, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def _permission(tool_name: str, raw: dict, perm_id: int) -> dict:
    return {
        "id": perm_id,
        "toolCall": {
            "name": tool_name,
            "kind": "read",
            "title": "title text",
            "toolSummary": "summary text",
            "rawInput": raw,
        },
        "options": PERMISSION_OPTIONS,
    }


def test_j1_permission_then_cancel(monkeypatch, tmp_path: Path, caplog) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-j1")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "parent-socket")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "parent-boot")
    parent_before = {
        "HOME": os.environ.get("HOME"),
        "HERMES_HOME": os.environ.get("HERMES_HOME"),
        "HERMES_DELEGATED_MCP_SOCKET": os.environ.get("HERMES_DELEGATED_MCP_SOCKET"),
        "HERMES_DELEGATED_MCP_BOOTSTRAP": os.environ.get("HERMES_DELEGATED_MCP_BOOTSTRAP"),
    }
    propagated: list[object] = []
    real_prop = session_proc.propagate_context_to_thread

    def spy_prop(fn):
        propagated.append(fn)
        return real_prop(fn)

    monkeypatch.setattr(session_proc, "propagate_context_to_thread", spy_prop)
    world.write({
        "session_id": "acp-j1-secret",
        "initialize": {"agentInfo": {"version": "1.2.3"}},
        "prompts": [
            {
                "updates_before": ["Hello "],
                "updates_during": ["WHILE"],
                "permission": _permission("read_notes", {"path": "notes.txt"}, 9101),
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 11,
                    "outputTokens": 0,
                    "cachedReadTokens": 2,
                    "cachedWriteTokens": 3,
                    "thoughtTokens": 4,
                    "totalTokens": 20,
                },
            },
            {
                "updates_before": ["partial"],
                "permission": _permission("read_notes", {"path": "other.txt"}, 9102),
                "stopReason": "end_turn",
            },
        ],
    })
    caplog.set_level(logging.DEBUG, logger="session_proc")
    messages = [{"role": "user", "content": "hi"}]
    result = runtime.run_turn(world.agent, user_message="hello", messages=messages)
    assert result["final_response"] == "Hello WHILE"
    assert result["api_calls"] == 1
    assert result["interrupted"] is False
    assert result["error"] is None
    assert result["completed"] is True
    assert result["partial"] is False
    assert result["usage"] == {
        "input_tokens": 11,
        "output_tokens": 0,
        "cached_read_tokens": 2,
        "cached_write_tokens": 3,
        "thought_tokens": 4,
        "total_tokens": 20,
    }
    assert result["messages"] is messages
    assert messages[0] == {"role": "user", "content": "hi"}
    assert messages[1] == {"role": "assistant", "content": "Hello WHILE"}
    report = world.report()
    assert report["argv"][1] == "acp"
    assert "--agent" not in report["argv"]
    assert report["env"]["HERMES_DELEGATED_MCP_SOCKET"] is None
    assert report["env"]["HERMES_DELEGATED_MCP_BOOTSTRAP"] is None
    assert report["env"]["HERMES_HOME"] is None
    assert report["env"]["HOME"] == parent_before["HOME"]
    parent_after = {
        "HOME": os.environ.get("HOME"),
        "HERMES_HOME": os.environ.get("HERMES_HOME"),
        "HERMES_DELEGATED_MCP_SOCKET": os.environ.get("HERMES_DELEGATED_MCP_SOCKET"),
        "HERMES_DELEGATED_MCP_BOOTSTRAP": os.environ.get("HERMES_DELEGATED_MCP_BOOTSTRAP"),
    }
    assert parent_after == parent_before
    results = [item for item in report["permission_results"] if item["id"] == 9101]
    assert len(results) == 1
    assert results[0]["result"]["outcome"]["optionId"] == "deny"
    assert results[0]["result"]["outcome"]["optionId"] != "always"
    assert propagated
    assert "acp-j1-secret" not in " ".join(record.getMessage() for record in caplog.records)

    entered = threading.Event()
    release = threading.Event()

    def blocked(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", blocked)
    box: dict = {}

    def run() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="stop", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    world.wait(lambda item: 9102 in (item.get("permissions_sent") or []), timeout=8)
    _wait_until(entered.is_set)
    world.agent._delegated_interrupt_hooks.request_interrupt()

    def _cancelled(item: dict) -> bool:
        return any(
            row.get("id") == 9102 and (row.get("result") or {}).get("outcome", {}).get("outcome") == "cancelled"
            for row in item.get("permission_results") or []
        )

    world.wait(_cancelled, timeout=8)
    rows = [row for row in world.report()["permission_results"] if row["id"] == 9102]
    assert len(rows) == 1
    assert rows[0]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert any(note.get("method") == "session/cancel" for note in world.report()["notifications"])
    release.set()
    time.sleep(0.3)
    rows = [row for row in world.report()["permission_results"] if row["id"] == 9102]
    assert len(rows) == 1
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    cancelled = box["result"]
    assert cancelled["interrupted"] is True
    assert cancelled["api_calls"] == 1
    assert cancelled["error"] is None
    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    close_session(world.agent)
    assert has_live(world.agent) is False
    assert world.spawns() == 1
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] == binding
    assert binding["session_id"] == "acp-j1-secret"
    assert binding["agy_version"] == "1.2.3"


def test_j2_seed_resume_load_and_reuse(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-j2")
    world.write({
        "session_id": "acp-resume-1",
        "prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}],
    })
    prior = [
        {"role": "user", "content": "earlier turn"},
        {"role": "assistant", "content": "ack"},
    ]
    first = runtime.run_turn(world.agent, user_message="hello-now", messages=list(prior))
    assert first["error"] is None
    text = _prompt_text(world.report())
    assert text.startswith(_FENCE_BEGIN + "\n")
    assert "earlier turn" in text
    assert text.endswith(_FENCE_END + "\n\nhello-now")
    assert _methods(world.report()) == [
        "initialize",
        "session/new",
        "session/set_config_option",
        "session/prompt",
    ]
    new_params = next(item["params"] for item in world.report()["methods"] if item["method"] == "session/new")
    assert "additionalDirectories" not in new_params
    assert prior == [
        {"role": "user", "content": "earlier turn"},
        {"role": "assistant", "content": "ack"},
    ]
    close_session(world.agent)
    assert has_live(world.agent) is False
    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert binding["session_id"] == "acp-resume-1"
    assert binding["cwd"] == os.path.realpath(world.work)
    assert binding["dirs_fingerprint"] == dirs_fingerprint([])

    resumed = runtime.run_turn(
        world.agent,
        user_message="second",
        messages=[{"role": "user", "content": "earlier turn"}],
    )
    assert resumed["error"] is None
    assert resumed["final_response"] == "ok"
    report = world.report()
    assert _methods(report) == [
        "initialize",
        "session/resume",
        "session/set_config_option",
        "session/prompt",
    ]
    resume = next(item for item in report["methods"] if item["method"] == "session/resume")
    assert resume["params"]["sessionId"] == "acp-resume-1"
    assert "additionalDirectories" not in resume["params"]
    assert _prompt_text(report) == "second"
    assert _FENCE_BEGIN not in _prompt_text(report)
    close_session(world.agent)

    world.write({
        "session_id": "acp-third",
        "errors": {
            "session/resume": {"code": -32601, "message": "missing"},
            "session/load": {"code": -32601, "message": "missing"},
        },
        "prompts": [{"updates_before": ["fresh"], "stopReason": "end_turn"}],
    })
    third = runtime.run_turn(
        world.agent,
        user_message="third",
        messages=[{"role": "user", "content": "kept prior"}],
    )
    assert third["error"] is None
    report = world.report()
    assert _methods(report) == [
        "initialize",
        "session/resume",
        "session/load",
        "session/new",
        "session/set_config_option",
        "session/prompt",
    ]
    created = next(item["params"] for item in report["methods"] if item["method"] == "session/new")
    assert "additionalDirectories" not in created
    assert "mcpServers" in created
    seeded = _prompt_text(report)
    assert _FENCE_BEGIN in seeded
    assert "kept prior" in seeded
    assert seeded.endswith(_FENCE_END + "\n\nthird")
    close_session(world.agent)

    world.write({
        "session_id": "acp-reuse",
        "prompts": [
            {"updates_before": ["one"], "stopReason": "end_turn"},
            {"updates_before": ["two"], "stopReason": "end_turn"},
        ],
    })
    # A new binding target: the previous binding still names acp-third, so clear it
    # by using a fresh agent session that has no binding yet.
    world.agent.session_id = "sess-reuse"
    runtime.run_turn(
        world.agent,
        user_message="hello-now",
        messages=[{"role": "user", "content": "earlier turn"}],
    )
    assert world.spawns() == 4
    runtime.run_turn(
        world.agent,
        user_message="again",
        messages=[{"role": "user", "content": "earlier turn"}],
    )
    assert world.spawns() == 4
    report = world.report()
    assert _methods(report) == [
        "initialize",
        "session/new",
        "session/set_config_option",
        "session/prompt",
        "session/prompt",
    ]
    prompts = [item for item in report["methods"] if item["method"] == "session/prompt"]
    assert _FENCE_BEGIN in prompts[0]["params"]["prompt"][0]["text"]
    assert prompts[1]["params"]["prompt"][0]["text"] == "again"


def _ok_prompt(*chunks: str) -> dict:
    return {"prompts": [{"updates_before": [text], "stopReason": "end_turn"} for text in chunks]}


def test_j3_ephemeral_callers_reap_and_persistent_callers_reuse(monkeypatch, tmp_path: Path) -> None:
    def _two(world, surface: str) -> None:
        set_surface_fn(lambda: surface)
        world.write(_ok_prompt("ok", "again"))
        first = runtime.run_turn(world.agent, user_message="hi", messages=[])
        second = runtime.run_turn(world.agent, user_message="again", messages=[])
        assert first["error"] is None
        assert second["error"] is None
        assert world.spawns() == 1
        assert has_live(world.agent) is True
        assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]["session_id"]

    operator = boot(monkeypatch, tmp_path, name="op", session_id="sess-op")
    _two(operator, "local")

    sub = boot(monkeypatch, tmp_path, name="sub", session_id="sess-sub")
    sub.agent._delegate_depth = 2
    _two(sub, "web")

    cron = boot(monkeypatch, tmp_path, name="cron", session_id="sess-cron", platform="cron")
    cron.write(_ok_prompt("cron-ok"))
    cron_result = runtime.run_turn(cron.agent, user_message="hi", messages=[])
    assert cron_result["final_response"] == "cron-ok"
    assert cron_result["error"] is None
    assert has_live(cron.agent) is False
    assert cron.spawns() == 1
    assert cron.agent.session_db.values[(cron.agent.session_id, "hermes_agy_acp")]["session_id"]
    runtime.run_turn(cron.agent, user_message="again", messages=[])
    assert cron.spawns() == 2
    assert has_live(cron.agent) is False

    oneshot = boot(monkeypatch, tmp_path, name="once", session_id="sess-once")
    oneshot.agent._oneshot_session = True
    oneshot.write(_ok_prompt("once-ok"))
    assert runtime.run_turn(oneshot.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(oneshot.agent) is False
    assert oneshot.spawns() == 1

    fork = boot(monkeypatch, tmp_path, name="fork", session_id="sess-fork")
    fork.agent._persist_disabled = True
    fork.write(_ok_prompt("fork-ok"))
    assert runtime.run_turn(fork.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(fork.agent) is False
    assert fork.agent.session_db.calls == []
    assert fork.agent.session_db.values == {}

    slot: dict[str, str | None] = {"bin": None}
    home = tmp_path / "blank-home"
    work = tmp_path / "blank-work"
    mcp = McpProbe()
    blank_a = boot(
        monkeypatch,
        tmp_path,
        name="blank-a",
        session_id="",
        home=home,
        work=work,
        slot=slot,
        mcp=mcp,
    )
    blank_b = boot(
        monkeypatch,
        tmp_path,
        name="blank-b",
        session_id="   ",
        home=home,
        work=work,
        slot=slot,
        mcp=mcp,
        activate_which=False,
    )
    key_a = session_proc._map_key(blank_a.agent)
    key_b = session_proc._map_key(blank_b.agent)
    assert key_a != key_b
    assert key_a[1].startswith("ephemeral:")
    assert key_b[1].startswith("ephemeral:")
    blank_a.write(_ok_prompt("a"))
    blank_a.activate()
    assert runtime.run_turn(blank_a.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(blank_a.agent) is False
    assert blank_a.agent.session_db.calls == []
    blank_b.write(_ok_prompt("b"))
    blank_b.activate()
    assert runtime.run_turn(blank_b.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(blank_b.agent) is False
    assert blank_b.agent.session_db.calls == []

    queried = boot(monkeypatch, tmp_path, name="query", session_id="sess-query")
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    queried.write(_ok_prompt("query-ok"))
    assert runtime.run_turn(queried.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(queried.agent) is False
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)

    finite = boot(monkeypatch, tmp_path, name="finite", session_id="sess-finite")
    finite.write(_ok_prompt("finite-ok"))
    with finite_turn_scope(True):
        assert runtime.run_turn(finite.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(finite.agent) is False

    telegram = boot(monkeypatch, tmp_path, name="tg", session_id="sess-tg", platform="telegram")
    _two(telegram, "telegram")


def test_j3_cron_followup_reuses_then_reaps(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-live")
    world.write({
        "session_id": "acp-live",
        "prompts": [
            {"updates_before": ["ok"], "stopReason": "end_turn"},
            {"updates_before": ["cron-ok"], "stopReason": "end_turn"},
        ],
    })
    order: list[object] = []
    real_close = runtime.close_proc

    def spy(agent):
        order.append(agent)
        return real_close(agent)

    monkeypatch.setattr(runtime, "close_proc", spy)
    set_surface_fn(lambda: "local")
    opened = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert opened["error"] is None
    assert order == []
    assert world.spawns() == 1
    assert has_live(world.agent) is True
    binding = dict(world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")])
    assert getattr(world.agent, "_delegated_interrupt_hooks", None) is None
    world.agent.platform = "cron"
    messages = [{"role": "user", "content": "again"}]
    followed = runtime.run_turn(world.agent, user_message="again", messages=messages)
    assert followed["error"] is None
    assert followed["final_response"] == "cron-ok"
    assert order == [world.agent]
    assert has_live(world.agent) is False
    assert world.spawns() == 1
    assert world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] == binding
    assert getattr(world.agent, "_delegated_interrupt_hooks", None) is None


def test_j4_add_dir_keeps_only_the_sibling(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-dirs")
    monkeypatch.setattr(session_proc, "should_include_project_dirs", lambda: True)
    sibling = world.root / "sibling"
    other = world.root / "other"
    ancestor = world.work.parent
    sibling.mkdir()
    other.mkdir()
    write_projects_db(world.profile_dir, [
        {
            "id": "owner",
            "slug": "app",
            "folders": [
                {"path": str(world.work), "is_primary": True},
                {"path": str(sibling)},
                {"path": str(ancestor)},
            ],
        },
        {
            "id": "else",
            "slug": "else",
            "folders": [{"path": str(other), "is_primary": True}],
        },
    ])
    world.write({"prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] is None
    sib = os.path.realpath(sibling)
    argv = world.report()["argv"]
    assert argv == [argv[0], "acp", "--add-dir", sib]
    created = next(item["params"] for item in world.report()["methods"] if item["method"] == "session/new")
    assert created["additionalDirectories"] == [sib]


def test_j4_default_off_omits_project_siblings_and_raw_mcp(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-defaults")
    sibling = world.root / "sibling"
    sibling.mkdir()
    cache_images = world.profile_dir / "cache" / "images"
    cache_images.mkdir(parents=True)
    write_projects_db(world.profile_dir, [
        {
            "id": "owner",
            "slug": "app",
            "folders": [
                {"path": str(world.work), "is_primary": True},
                {"path": str(sibling)},
            ],
        },
    ])
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: (_ for _ in ()).throw(AssertionError("raw MCP forwarding should stay off by default")),
    )
    world.write({"prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] is None
    img = os.path.realpath(cache_images)
    argv = world.report()["argv"]
    assert argv == [argv[0], "acp", "--add-dir", img]
    created = next(item["params"] for item in world.report()["methods"] if item["method"] == "session/new")
    assert created["additionalDirectories"] == [img]
    assert [entry["name"] for entry in created["mcpServers"]] == [HERMES_TOOLS_MCP_SERVER_NAME]


def test_j4_missing_db_and_degraded_mcp(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, name="degraded", acquire=False)
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "parent-socket")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "parent-boot")
    world.write({"prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] is None
    report = world.report()
    assert report["argv"] == [report["argv"][0], "acp"]
    assert report["env"]["HERMES_DELEGATED_MCP_SOCKET"] is None
    assert report["env"]["HERMES_DELEGATED_MCP_BOOTSTRAP"] is None
    assert os.environ["HERMES_DELEGATED_MCP_SOCKET"] == "parent-socket"
    created = next(item["params"] for item in report["methods"] if item["method"] == "session/new")
    entry = created["mcpServers"][0]
    assert entry["name"] == HERMES_TOOLS_MCP_SERVER_NAME
    names = [item["name"] for item in entry["env"]]
    assert "HERMES_DELEGATED_MCP_SOCKET" not in names
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in names
    assert world.mcp.acquires == 0
    assert world.mcp.registers == []


def test_j4_full_attach_registers_and_releases_once(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, name="full", acquire=True)
    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "parent-socket")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "parent-boot")
    world.write({"prompts": [{"updates_before": ["ok"], "stopReason": "end_turn"}]})
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] is None
    report = world.report()
    assert report["argv"] == [report["argv"][0], "acp"]
    assert report["env"]["HERMES_DELEGATED_MCP_SOCKET"] is None
    assert report["env"]["HERMES_DELEGATED_MCP_BOOTSTRAP"] is None
    assert report["env"]["HERMES_HOME"] is None
    created = next(item["params"] for item in report["methods"] if item["method"] == "session/new")
    env = {item["name"]: item["value"] for item in created["mcpServers"][0]["env"]}
    assert env["HERMES_DELEGATED_MCP_BOOTSTRAP"] == "boot-secret"
    assert env["HERMES_DELEGATED_MCP_SOCKET"]
    assert world.mcp.registers == [world.agent]
    close_session(world.agent)
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    close_session(world.agent)
    assert world.mcp.releases == 1


@pytest.mark.parametrize(
    ("config", "error", "api_calls", "live", "slow"),
    [
        ({"die_on": ["initialize"], "stderr": "not logged in\n"}, "auth_required", 0, False, False),
        ({"errors": {"initialize": {"code": -32602, "message": "rejected"}}}, "acp_rejected:initialize", 0, False, False),
        ({"die_on": ["session/prompt"], "exit_code": 3}, "agy_exited:3", 0, False, False),
        ({"hang_on": ["session/prompt"]}, "agy_prompt_timeout", 1, True, True),
        ({"prompts": [{"error": {"code": -32000, "message": "billing hard limit"}}]}, "billing", 1, True, False),
        ({"prompts": [{"error": {"code": -32000, "message": "provider overloaded"}}]}, "overloaded", 1, True, False),
        ({"prompts": [{"error": {"code": -32000, "message": "resource exhausted"}}]}, "rate_limit", 1, True, False),
        ({"prompts": [{"error": {"code": -32000, "message": "upstream rate limit"}}]}, "upstream_rate_limit", 1, True, False),
    ],
)
def test_real_error_rows(monkeypatch, tmp_path: Path, config, error, api_calls, live, slow) -> None:
    if slow:
        monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.3)
    world = boot(monkeypatch, tmp_path, name="err-" + error.replace(":", "-").replace("_", "-"))
    world.agent.provider = "hermes-agy"
    world.write(config)
    with hermes_agy_registered():
        result = runtime.run_turn(world.agent, user_message="hi", messages=[])
        assert result["error"] == error
        assert result["api_calls"] == api_calls
        assert result["interrupted"] is False
        assert has_live(world.agent) is live
        if error == "auth_required":
            assert result["final_response"] == str(AuthRequiredError())
            _clean(result["final_response"])
        fallback = {
            "billing": True,
            "overloaded": False,
            "rate_limit": True,
            "upstream_rate_limit": True,
            "auth_required": False,
        }
        if error in fallback:
            from agent.error_classifier import FailoverReason

            probe = FallbackAgent()
            probe.provider = "hermes-agy"
            assert activate_delegated_runtime_fallback(probe, result) is fallback[error]
            if error == "billing":
                assert result["error"] == "billing"
                assert probe.reasons == [FailoverReason.billing]
                refused = FallbackAgent()
                refused.provider = "hermes-agy"
                assert activate_delegated_runtime_fallback(
                    refused,
                    {"error": "caller_kind_refused:oneshot"},
                ) is False


def test_missing_agy_returns_before_spawn(monkeypatch, tmp_path: Path) -> None:
    world = boot(monkeypatch, tmp_path, name="missing-bin")
    monkeypatch.setattr(session_proc.shutil, "which", lambda _cmd: None)
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] == "agy_not_found"
    assert result["api_calls"] == 0
    assert result["interrupted"] is False
    assert world.spawns() == 0
    assert has_live(world.agent) is False


def test_cold_preload_and_tool_body_omit_error(monkeypatch, tmp_path: Path, caplog) -> None:
    world = boot(monkeypatch, tmp_path, name="cold", session_id="sess-cold")
    world.write({
        "session_id": "acp-cold-marker",
        "prompts": [{
            "cold_stderr": "context deadline exceeded during mcp preload\n",
            "updates_before": ["done"],
            "stopReason": "end_turn",
        }],
    })
    caplog.set_level(logging.DEBUG, logger="session_proc")
    result = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert result["error"] is None
    assert result["api_calls"] == 1
    assert result["final_response"] == "done"
    assert result["interrupted"] is False
    # The cold-preload line is logged by the stderr reader thread, which can
    # finish just after the prompt result is returned.
    deadline = time.monotonic() + 2.0
    warnings = [record.getMessage() for record in caplog.records if "cold MCP" in record.getMessage()]
    while not warnings and time.monotonic() < deadline:
        time.sleep(0.02)
        warnings = [record.getMessage() for record in caplog.records if "cold MCP" in record.getMessage()]
    assert warnings == ["agy cold MCP preload exceeded its deadline; the session continues"]
    assert "acp-cold-marker" not in " ".join(record.getMessage() for record in caplog.records)
    close_session(world.agent)

    world.write({
        "prompts": [{
            "updates_before": ["tool said resource exhausted"],
            "stopReason": "end_turn",
        }],
    })
    # Same binding resumes. The tool text stays inside the completed turn.
    body = runtime.run_turn(world.agent, user_message="next", messages=[])
    assert body["error"] is None
    assert body["api_calls"] == 1
    assert body["final_response"] == "tool said resource exhausted"
    assert activate_delegated_runtime_fallback(FallbackAgent(), body) is False


def test_two_session_allowlist_isolation(monkeypatch, tmp_path: Path) -> None:
    assert session_proc.propagate_context_to_thread is propagate_context_to_thread
    slot: dict[str, str | None] = {"bin": None}
    mcp = McpProbe(acquire=True, bridge=str(tmp_path / "bridge.sock"))
    world_a = boot(
        monkeypatch, tmp_path, name="iso-a", session_id="sess-A", slot=slot, mcp=mcp, activate_which=True,
    )
    world_b = boot(
        monkeypatch, tmp_path, name="iso-b", session_id="sess-B", slot=slot, mcp=mcp, activate_which=False,
    )
    assert slot["bin"] == str(world_a.binary)
    assert is_approval_bypass_active() is False
    raw = {"path": "notes.txt", "token": "sk-" + ("c" * 20)}
    canonical = redact_sensitive_text(json.dumps(raw, sort_keys=True, default=str), force=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    pattern = f"plugin_rule:{_TOOL}:{digest}"
    approve_session("sess-A", pattern)
    assert ("sk-" + ("c" * 20)) not in canonical
    assert canonical != json.dumps(raw, sort_keys=True, default=str)

    token = set_current_session_key("sess-A")
    bare: dict = {}
    propagated: dict = {}
    try:
        def bare_fn() -> None:
            key = get_current_session_key()
            bare["key"] = key
            bare["approved"] = is_approved(key, pattern)

        bare_thread = threading.Thread(target=bare_fn)
        bare_thread.start()
        bare_thread.join(timeout=2)
        assert not bare_thread.is_alive()
        assert bare["key"] != "sess-A"
        assert bare["approved"] is False

        def prop_fn() -> None:
            key = get_current_session_key()
            propagated["key"] = key
            propagated["approved"] = is_approved(key, pattern)

        wrapped = propagate_context_to_thread(prop_fn)
        prop_thread = threading.Thread(target=wrapped)
        prop_thread.start()
        prop_thread.join(timeout=2)
        assert not prop_thread.is_alive()
        assert propagated["key"] == "sess-A"
        assert propagated["approved"] is True
    finally:
        reset_current_session_key(token)

    perm = _permission(_TOOL, raw, 9201)
    perm_b = _permission(_TOOL, raw, 9202)
    world_a.write({"session_id": "acp-iso-a", "prompts": [{
        "updates_before": ["A"],
        "permission": perm,
        "stopReason": "end_turn",
    }]})
    world_b.write({"session_id": "acp-iso-b", "prompts": [{
        "updates_before": ["B"],
        "permission": perm_b,
        "stopReason": "end_turn",
    }]})
    seen: list[tuple] = []
    real_request = approval_policy.request_tool_approval

    def spy_request(tool_name, reason, *, rule_key="", approval_callback=None):
        seen.append((tool_name, reason, rule_key))
        return real_request(tool_name, reason, rule_key=rule_key, approval_callback=approval_callback)

    monkeypatch.setattr(approval_policy, "request_tool_approval", spy_request)
    state = {"n": 0}
    lock = threading.Lock()
    both = threading.Event()
    release = threading.Event()
    original = session_proc.decide

    def wrapped_decide(*args, **kwargs):
        with lock:
            state["n"] += 1
            if state["n"] >= 2:
                both.set()
        assert both.wait(8)
        assert release.wait(8)
        return original(*args, **kwargs)

    monkeypatch.setattr(session_proc, "decide", wrapped_decide)
    box: dict = {}

    def run(world, key: str, label: str) -> None:
        turn_token = set_current_session_key(key)
        try:
            box[label] = runtime.run_turn(world.agent, user_message=label, messages=[])
        except Exception as exc:
            box[label] = exc
        finally:
            reset_current_session_key(turn_token)

    thread_a = threading.Thread(target=run, args=(world_a, "sess-A", "A"))
    thread_a.start()
    world_a.wait(lambda item: 9201 in (item.get("permissions_sent") or []), timeout=8)
    _wait_until(lambda: state["n"] >= 1)
    world_b.activate()
    thread_b = threading.Thread(target=run, args=(world_b, "sess-B", "B"))
    thread_b.start()
    assert both.wait(8)
    release.set()
    thread_a.join(timeout=10)
    thread_b.join(timeout=10)
    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert not isinstance(box["A"], Exception)
    assert not isinstance(box["B"], Exception)
    option_a = next(row for row in world_a.report()["permission_results"] if row["id"] == 9201)
    option_b = next(row for row in world_b.report()["permission_results"] if row["id"] == 9202)
    assert option_a["result"]["outcome"]["optionId"] == "allow"
    assert option_b["result"]["outcome"]["optionId"] == "deny"
    assert len(seen) == 2
    assert all(rule_key == "" and reason == canonical for _tool, reason, rule_key in seen)
    assert all("title text" not in reason and "summary text" not in reason for _tool, reason, _rule in seen)
    assert box["A"]["final_response"] == "A"
    assert box["B"]["final_response"] == "B"
    assert box["A"]["error"] is None
    assert box["B"]["error"] is None


class _Meter:
    def __init__(self) -> None:
        self.compression_count = 0
        self.context_length = 0
        self.updates: list[dict] = []

    def update_from_response(self, payload: dict) -> None:
        self.updates.append(payload)


def test_j5_tool_turn_projects_cards_transcript_and_accounting(
    monkeypatch, tmp_path: Path
) -> None:
    from session_config import ForwardedMcpConfig

    secret = "hunter2-super-secret"
    world = boot(monkeypatch, tmp_path, session_id="sess-tools")
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(entries=(), fingerprint="", secrets=(secret,)),
    )
    cards: list[tuple] = []
    completions: list[tuple] = []
    comments: list[dict] = []
    deltas: list[str] = []
    meter = _Meter()
    setattr(world.agent, "tool_progress_callback", lambda *a, **k: cards.append((a, k)))
    setattr(world.agent, "tool_complete_callback", lambda *a: completions.append(a))
    setattr(world.agent, "_emit_interim_assistant_message", comments.append)
    setattr(world.agent, "stream_delta_callback", deltas.append)
    setattr(world.agent, "context_compressor", meter)
    world.write({
        "session_id": "acp-tools",
        "prompts": [{
            "updates_before": ["Checking..."],
            "raw_updates_before": [
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "call-1",
                    "status": "in_progress",
                    "name": "mcp_hermes-tools_todo_list",
                    "rawInput": {"action": "list", "token": secret},
                }
            ],
            "raw_updates_after": [
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "call-1",
                    "status": "completed",
                    "content": [
                        {"type": "content", "content": {"type": "text", "text": "done"}}
                    ],
                },
                {"sessionUpdate": "usage_update", "used": 900, "size": 4096},
                {"sessionUpdate": "session_info_update", "title": "  Tool turn  "},
                {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": [{"name": "compact"}],
                },
            ],
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 11,
                "outputTokens": 3,
                "cachedReadTokens": 2,
                "cachedWriteTokens": 1,
                "thoughtTokens": 0,
                "totalTokens": 17,
            },
        }],
    })
    messages = [{"role": "user", "content": "hi"}]
    result = runtime.run_turn(world.agent, user_message="hi", messages=messages)

    assert result["error"] is None
    assert result["final_response"] == "Checking..."
    assert result["messages"] is messages
    assert [row["role"] for row in messages] == [
        "user",
        "assistant",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[1] == {"role": "assistant", "content": "Checking..."}
    tool_row = messages[2]["tool_calls"][0]
    assert tool_row["id"] == "call-1"
    assert tool_row["function"]["name"] == "todo_list"
    arguments = json.loads(tool_row["function"]["arguments"])
    assert arguments["action"] == "list"
    assert arguments["token"] == "<REDACTED>"
    assert secret not in messages[2]["tool_calls"][0]["function"]["arguments"]
    assert messages[3] == {"role": "tool", "tool_call_id": "call-1", "content": "done"}
    assert messages[4] == {"role": "assistant", "content": "Checking..."}

    started = [card[0] for card in cards if card[0][0] == "tool.started"]
    completed = [card for card in cards if card[0][0] == "tool.completed"]
    assert len(started) == 1
    assert started[0][1] == "todo_list"
    assert len(completed) == 1
    assert completed[0][1]["is_error"] is False
    assert completed[0][1]["result"] == "done"
    assert [tuple(item) for item in completions] == [
        ("call-1", "todo_list", {"action": "list", "token": "<REDACTED>"}, "done")
    ]
    assert comments == [{"role": "assistant", "content": "Checking..."}]
    assert deltas == ["Checking..."]

    assert result["usage"]["total_tokens"] == 17
    assert result["last_prompt_tokens"] == 900
    assert meter.context_length == 4096
    assert result["session_title"] == "Tool turn"

    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert binding["session_id"] == "acp-tools"
    assert binding["mcp_fingerprint"] == ""
