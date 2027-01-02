"""Offline end-to-end turns. The agy child is the fake process, not a real binary."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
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


@pytest.mark.parametrize("fork_carrier", ["host_snapshot", "no_carrier"])
def test_j3_ephemeral_callers_reap_and_persistent_callers_reuse(
    monkeypatch, tmp_path: Path, fork_carrier: str
) -> None:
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
    if fork_carrier == "host_snapshot":
        fork.agent._inherited_model_config = {}
    fork.write(_ok_prompt("fork-ok"))
    assert runtime.run_turn(fork.agent, user_message="hi", messages=[])["error"] is None
    assert has_live(fork.agent) is False
    assert fork.spawns() == 1
    names = _methods(fork.report())
    assert "session/resume" not in names
    assert "session/load" not in names
    assert "session/new" in names
    if fork_carrier == "host_snapshot":
        assert fork.agent.session_db.calls == []
    else:
        assert fork.agent.session_db.calls == [
            ("get", fork.agent.session_id, "hermes_agy_acp")
        ]
        assert all(call[0] != "patch" for call in fork.agent.session_db.calls)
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


def test_reload_unload_reaps_idle_and_drains_active_turn_cleanly(
    monkeypatch, tmp_path: Path
) -> None:
    shared_home = tmp_path / "shared-home"
    shared_home.mkdir()
    probe = McpProbe(acquire=True, bridge=str(tmp_path / "bridge.sock"))
    slot: dict[str, str | None] = {"bin": None}

    idle_world = boot(
        monkeypatch,
        tmp_path,
        name="idle",
        session_id="sess-idle",
        home=shared_home,
        mcp=probe,
        slot=slot,
    )
    idle_world.write({
        "session_id": "acp-idle",
        "prompts": [{"updates_before": ["idle-ok"], "stopReason": "end_turn"}],
    })
    idle_res = runtime.run_turn(idle_world.agent, user_message="warm", messages=[])
    assert idle_res["error"] is None
    idle_proc = session_proc._lookup(idle_world.agent)
    assert idle_proc is not None
    assert has_live(idle_world.agent) is True

    active_world = boot(
        monkeypatch,
        tmp_path,
        name="active",
        session_id="sess-active",
        home=shared_home,
        mcp=probe,
        slot=slot,
    )
    active_world.write({
        "session_id": "acp-active",
        "prompts": [{
            "updates_before": ["Hello "],
            "updates_after": ["Done"],
            "permission": _permission("read_notes", {"path": "notes.txt"}, 9301),
            "stopReason": "end_turn",
        }],
    })
    entered = threading.Event()
    release = threading.Event()

    def gated_decide(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_active() -> None:
        try:
            box["result"] = runtime.run_turn(
                active_world.agent, user_message="keep going", messages=[]
            )
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_active)
    thread.start()
    assert entered.wait(8)
    active_proc = session_proc._lookup(active_world.agent)
    assert active_proc is not None
    assert has_live(active_world.agent) is True

    # Deferred unload must not block waiting on the active turn.
    t0 = time.monotonic()
    session_proc.close_all(defer_active=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0

    # Idle child is detached immediately and reaped asynchronously; active child keeps running.
    assert has_live(idle_world.agent) is False
    assert idle_proc.reap_done.wait(timeout=8)
    assert idle_proc.popen.poll() is not None
    assert "session/close" in _methods(idle_world.report())
    assert probe.releases == 1
    assert probe.unregisters == [idle_world.agent]

    assert thread.is_alive() is True
    assert has_live(active_world.agent) is True
    assert active_proc.popen.poll() is None
    assert active_proc.retire_on_idle is True
    assert active_proc.stale is False

    # Release the turn: it finishes cleanly, persists its binding, sends session/close, and reaps.
    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    result = box["result"]
    assert result["error"] is None
    assert result["completed"] is True
    assert result["final_response"] == "Hello Done"

    binding = active_world.agent.session_db.values[(active_world.agent.session_id, "hermes_agy_acp")]
    assert binding["session_id"] == "acp-active"

    assert has_live(active_world.agent) is False
    assert active_proc.popen.poll() is not None
    assert active_proc.reaped is True
    assert "session/close" in _methods(active_world.report())
    assert probe.releases == 2
    assert probe.unregisters == [idle_world.agent, active_world.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_cancel_reaches_draining_turn_after_deferred_unload(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-drain-cancel")
    world.write({
        "session_id": "acp-drain-cancel",
        "prompts": [{
            "updates_before": ["partial"],
            "permission": _permission("read_notes", {"path": "cancel.txt"}, 9302),
            "stopReason": "end_turn",
        }],
    })
    entered = threading.Event()
    release = threading.Event()

    def gated_decide(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_turn_thread() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="cancel me", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_turn_thread)
    thread.start()
    assert entered.wait(8)
    proc = session_proc._lookup(world.agent)
    assert proc is not None

    session_proc.close_all(defer_active=True)
    assert has_live(world.agent) is True
    assert proc.retire_on_idle is True

    # Cancel still finds the draining proc in _PROCS and cancels it cleanly.
    world.agent._delegated_interrupt_hooks.request_interrupt()
    world.wait(
        lambda item: any(
            note.get("method") == "session/cancel" for note in item.get("notifications") or []
        ),
        timeout=8,
    )
    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["interrupted"] is True
    assert box["result"]["error"] is None
    assert has_live(world.agent) is False
    assert proc.popen.poll() is not None
    assert proc.reaped is True
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]


def test_deferred_unload_during_startup_does_not_block_or_kill_and_reaps_on_exit(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-startup-unload")
    world.write({
        "session_id": "acp-startup-unload",
        "prompts": [{"updates_before": ["started-ok"], "stopReason": "end_turn"}],
    })
    real_init = session_proc._initialize
    entered = threading.Event()
    release = threading.Event()

    def gated_init(proc):
        entered.set()
        assert release.wait(8)
        return real_init(proc)

    monkeypatch.setattr(session_proc, "_initialize", gated_init)
    box: dict = {}

    def run_turn_thread() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="booting", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_turn_thread)
    thread.start()
    assert entered.wait(8)
    proc = session_proc._lookup(world.agent)
    assert proc is not None
    assert proc.starting is True

    # Must not block on _hold_key or kill startup.
    t0 = time.monotonic()
    session_proc.close_all(defer_active=True)
    assert time.monotonic() - t0 < 2.0
    assert has_live(world.agent) is True
    assert proc.popen.poll() is None
    assert proc.retire_on_idle is True
    assert proc.stale is False

    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["error"] is None
    assert box["result"]["final_response"] == "started-ok"
    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert binding["session_id"] == "acp-startup-unload"
    assert has_live(world.agent) is False
    assert proc.popen.poll() is not None
    assert proc.reaped is True
    assert "session/close" in _methods(world.report())
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_prompt_timeout_after_deferred_unload_reaps_cleanly(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-timeout-unload")
    world.write({"session_id": "acp-timeout-unload", "hang_on": ["session/prompt"]})
    monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.5)
    box: dict = {}

    def run_turn_thread() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="hang", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_turn_thread)
    thread.start()
    world.wait(lambda report: "session/prompt" in _methods(report), timeout=8)
    proc = session_proc._lookup(world.agent)
    assert proc is not None

    session_proc.close_all(defer_active=True)
    assert proc.retire_on_idle is True
    assert proc.stale is False

    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["error"] == "agy_prompt_timeout"
    assert proc.stale is True
    assert world.agent.session_db.values.get((world.agent.session_id, "hermes_agy_acp")) is None
    assert "session/close" not in _methods(world.report())
    assert has_live(world.agent) is False
    assert proc.popen.poll() is not None
    assert proc.reaped is True
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._DETACHED_BY_KEY == {}
    assert session_proc._ACTIVE_KEYS == {}


def test_unload_between_ensure_and_prompt_keeps_pin_and_detached_cancel(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-handoff")
    world.write({
        "session_id": "acp-handoff",
        "prompts": [{
            "updates_before": ["partial"],
            "permission": _permission("read_notes", {"path": "handoff.txt"}, 9310),
            "stopReason": "end_turn",
        }],
    })
    real_build = runtime.build_acp_prompt
    handoff_entered = threading.Event()
    handoff_release = threading.Event()
    perm_entered = threading.Event()
    perm_release = threading.Event()

    def gated_build(user_message):
        handoff_entered.set()
        assert handoff_release.wait(8)
        return real_build(user_message)

    def gated_decide(*_args, **_kwargs):
        perm_entered.set()
        assert perm_release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(runtime, "build_acp_prompt", gated_build)
    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_turn_a() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="handoff", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_turn_a)
    thread.start()
    assert handoff_entered.wait(8)

    # Turn A is paused strictly between ensure() and prompt().
    proc_a = session_proc._lookup(world.agent)
    assert proc_a is not None
    assert proc_a.active_turns == 1

    # Unload marks proc_a retiring without killing it.
    session_proc.close_all(defer_active=True)
    assert proc_a.retire_on_idle is True
    assert proc_a.stale is False
    assert proc_a.popen.poll() is None

    # Overlapping ensure() on the same key must detach proc_a (not kill it) and publish proc_b.
    proc_b = session_proc.ensure(world.agent).proc
    assert proc_b is not proc_a
    assert proc_a.popen.poll() is None
    assert proc_a.reaped is False
    key = session_proc._map_key(world.agent)
    assert proc_a in session_proc._DETACHED_PROCS
    assert proc_a in session_proc._DETACHED_BY_KEY[key]
    assert session_proc._lookup(world.agent) is proc_b

    # Release Turn A into prompt(): it must still succeed on detached proc_a and receive cancel().
    handoff_release.set()
    assert perm_entered.wait(8)
    world.agent._delegated_interrupt_hooks.request_interrupt()
    world.wait(
        lambda item: any(
            note.get("method") == "session/cancel" for note in item.get("notifications") or []
        ),
        timeout=8,
    )
    perm_release.set()
    thread.join(timeout=8)

    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["interrupted"] is True
    assert box["result"]["error"] is None
    assert proc_a.reaped is True
    assert proc_a.popen.poll() is not None
    assert proc_a not in session_proc._DETACHED_PROCS
    assert key not in session_proc._DETACHED_BY_KEY
    # Replacement proc_b must stay alive and untouched.
    assert has_live(world.agent) is True
    assert session_proc._lookup(world.agent) is proc_b
    assert proc_b.popen.poll() is None


def test_unload_during_transcript_flush_and_binding_persistence(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="sess-flush-unload")
    world.write({
        "session_id": "acp-flush-unload",
        "prompts": [{"updates_before": ["flushed-ok"], "stopReason": "end_turn"}],
    })
    flushed: list[list] = []
    seen_during_flush: dict = {}

    def flush_and_unload(messages_out):
        proc = session_proc._lookup(world.agent)
        session_proc.close_all(defer_active=True)
        seen_during_flush["proc"] = proc
        seen_during_flush["alive_after_unload"] = proc is not None and proc.popen.poll() is None
        seen_during_flush["retire_on_idle"] = proc.retire_on_idle if proc is not None else False
        seen_during_flush["stale"] = proc.stale if proc is not None else True
        flushed.append(list(messages_out))
        return True

    world.agent._session_db = world.agent.session_db
    world.agent._flush_messages_to_session_db = flush_and_unload

    result = runtime.run_turn(world.agent, user_message="persist me", messages=[])
    assert result["error"] is None
    assert result["completed"] is True
    assert result["agent_persisted"] is True
    assert result["final_response"] == "flushed-ok"
    assert seen_during_flush["alive_after_unload"] is True
    assert seen_during_flush["retire_on_idle"] is True
    assert seen_during_flush["stale"] is False
    assert len(flushed) == 1
    binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
    assert binding["session_id"] == "acp-flush-unload"
    proc = seen_during_flush["proc"]
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert has_live(world.agent) is False
    assert "session/close" in _methods(world.report())
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._ACTIVE_KEYS == {}


def test_ephemeral_turn_during_deferred_unload_reaps_once_and_drops_lock(
    monkeypatch, tmp_path: Path
) -> None:
    world = boot(monkeypatch, tmp_path, session_id="")
    world.write({
        "session_id": "acp-ephemeral-unload",
        "prompts": [{
            "updates_before": ["ephemeral-ok"],
            "permission": _permission("read_notes", {"path": "eph.txt"}, 9311),
            "stopReason": "end_turn",
        }],
    })
    entered = threading.Event()
    release = threading.Event()

    def gated_decide(*_args, **_kwargs):
        entered.set()
        assert release.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(session_proc, "decide", gated_decide)
    box: dict = {}

    def run_ephemeral() -> None:
        try:
            box["result"] = runtime.run_turn(world.agent, user_message="one-shot", messages=[])
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=run_ephemeral)
    thread.start()
    assert entered.wait(8)
    key = session_proc._map_key(world.agent)
    assert key[1].startswith("ephemeral:")
    proc = session_proc._lookup(world.agent)
    assert proc is not None

    session_proc.close_all(defer_active=True)
    assert proc.retire_on_idle is True
    assert proc.stale is False
    assert proc.popen.poll() is None

    release.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert box.get("error") is None
    assert box["result"]["error"] is None
    assert box["result"]["final_response"] == "ephemeral-ok"
    assert has_live(world.agent) is False
    assert proc.reaped is True
    assert proc.popen.poll() is not None
    assert world.mcp.releases == 1
    assert world.mcp.unregisters == [world.agent]
    assert key not in session_proc._LOCKS
    assert session_proc._DETACHED_PROCS == set()
    assert session_proc._ACTIVE_KEYS == {}


def test_full_plugin_manager_force_reload_drains_completes_resumes_and_cancels(
    monkeypatch, tmp_path: Path
) -> None:
    from agent.delegated_runtime import get_delegated_runtime
    import agent.transports.delegated_mcp_uds as uds_mod
    from hermes_cli.plugins import PluginManager
    from providers import get_provider_profile, unregister_provider

    plugin_home = tmp_path / "pm-home"
    plugins_dir = plugin_home / "plugins"
    plugins_dir.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[1]
    (plugins_dir / "hermes-agy").symlink_to(repo_root)
    empty_bundled = tmp_path / "empty-bundled"
    empty_bundled.mkdir()
    (plugin_home / "config.yaml").write_text(
        "plugins:\n"
        "  enabled:\n"
        "    - hermes-agy\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      granted_capabilities:\n"
        "        - delegated_runtime\n",
        encoding="utf-8",
    )

    probe = McpProbe(acquire=True, bridge=str(tmp_path / "pm-bridge.sock"))
    world = boot(
        monkeypatch,
        tmp_path,
        name="pm-world",
        session_id="sess-pm-reload",
        home=plugin_home,
        mcp=probe,
    )
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    (fake_bin / "agy").symlink_to(world.binary)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("HERMES_HOME", str(plugin_home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty_bundled))
    monkeypatch.setattr(uds_mod, "acquire_listener", probe.acquire_listener)
    monkeypatch.setattr(uds_mod, "release_listener", probe.release_listener)
    monkeypatch.setattr(uds_mod, "register_child", probe.register_child)
    monkeypatch.setattr(uds_mod, "unregister_child", probe.unregister_child)
    monkeypatch.setattr(uds_mod, "bridge_path", probe.bridge_path)

    loaded_session_procs: list = []
    pm = PluginManager(scope_key=str(plugin_home))
    try:
        pm.discover_and_load()
        assert "hermes-agy" in pm._plugins
        assert pm._plugins["hermes-agy"].error is None
        old_spec = get_delegated_runtime("agy_acp_delegated")
        assert old_spec is not None
        old_sp = sys.modules[old_spec.run_turn.__module__.rsplit(".", 1)[0] + ".session_proc"]
        loaded_session_procs.append(old_sp)

        # Phase 1: in-flight turn on old module completes across discover_and_load(force=True)
        # and the new module resumes its persisted binding on the next turn.
        world.write({
            "session_id": "acp-pm-phase1",
            "prompts": [{
                "updates_before": ["Old "],
                "updates_after": ["Finished"],
                "permission": _permission("read_notes", {"path": "pm1.txt"}, 9320),
                "stopReason": "end_turn",
            }],
        })
        entered = threading.Event()
        release = threading.Event()

        def gated_decide_1(*_args, **_kwargs):
            entered.set()
            assert release.wait(8)
            return {"outcome": {"outcome": "selected", "optionId": "allow"}}

        monkeypatch.setattr(old_sp, "decide", gated_decide_1)
        box1: dict = {}

        def run_old_turn() -> None:
            try:
                box1["result"] = old_spec.run_turn(world.agent, user_message="phase1", messages=[])
            except Exception as exc:
                box1["error"] = exc

        t1 = threading.Thread(target=run_old_turn)
        t1.start()
        assert entered.wait(8)
        old_proc = old_sp._lookup(world.agent)
        assert old_proc is not None

        t0 = time.monotonic()
        pm.discover_and_load(force=True)
        assert time.monotonic() - t0 < 4.0

        new_spec = get_delegated_runtime("agy_acp_delegated")
        assert new_spec is not None
        assert new_spec.run_turn is not old_spec.run_turn
        assert get_provider_profile("hermes-agy") is not None
        new_sp = sys.modules[new_spec.run_turn.__module__.rsplit(".", 1)[0] + ".session_proc"]
        assert new_sp is not old_sp
        loaded_session_procs.append(new_sp)

        # Old turn is still running on old module while replacement package is live.
        assert t1.is_alive() is True
        assert old_proc.popen.poll() is None
        assert old_proc.retire_on_idle is True
        assert old_proc.stale is False

        release.set()
        t1.join(timeout=8)
        assert not t1.is_alive()
        assert box1.get("error") is None
        assert box1["result"]["error"] is None
        assert box1["result"]["final_response"] == "Old Finished"
        assert old_proc.reaped is True
        assert old_proc.popen.poll() is not None
        assert old_sp.has_live(world.agent) is False
        binding = world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")]
        assert binding["session_id"] == "acp-pm-phase1"

        # Next turn on the reloaded module resumes the persisted binding cleanly;
        # preload prompt index 1 for Phase 2 on the same warm child.
        world.write({
            "session_id": "acp-pm-unused",
            "prompts": [
                {"updates_before": ["Resumed on new module"], "stopReason": "end_turn"},
                {
                    "updates_before": ["Draining..."],
                    "permission": _permission("read_notes", {"path": "pm2.txt"}, 9321),
                    "stopReason": "end_turn",
                },
            ],
        })
        resumed = new_spec.run_turn(world.agent, user_message="phase2", messages=[])
        assert resumed["error"] is None
        assert resumed["final_response"] == "Resumed on new module"
        assert "session/resume" in _methods(world.report())
        new_proc = new_sp._lookup(world.agent)
        assert new_proc is not None
        assert new_proc.acp_session_id == "acp-pm-phase1"

        # Phase 2: force-reload while a turn is active on new_sp, then cancel that draining turn
        # after a third replacement package is already loaded.
        entered2 = threading.Event()
        release2 = threading.Event()

        def gated_decide_2(*_args, **_kwargs):
            entered2.set()
            assert release2.wait(8)
            return {"outcome": {"outcome": "selected", "optionId": "allow"}}

        monkeypatch.setattr(new_sp, "decide", gated_decide_2)
        box2: dict = {}

        def run_cancel_turn() -> None:
            try:
                box2["result"] = new_spec.run_turn(world.agent, user_message="cancel-me", messages=[])
            except Exception as exc:
                box2["error"] = exc

        t2 = threading.Thread(target=run_cancel_turn)
        t2.start()
        assert entered2.wait(8)

        pm.discover_and_load(force=True)
        third_spec = get_delegated_runtime("agy_acp_delegated")
        assert third_spec is not None
        assert third_spec.run_turn is not new_spec.run_turn
        third_sp = sys.modules[third_spec.run_turn.__module__.rsplit(".", 1)[0] + ".session_proc"]
        loaded_session_procs.append(third_sp)

        # Interrupt still reaches the draining turn on new_sp.
        world.agent._delegated_interrupt_hooks.request_interrupt()
        world.wait(
            lambda item: any(
                note.get("method") == "session/cancel" for note in item.get("notifications") or []
            ),
            timeout=8,
        )
        release2.set()
        t2.join(timeout=8)
        assert not t2.is_alive()
        assert box2.get("error") is None
        assert box2["result"]["interrupted"] is True
        assert box2["result"]["error"] is None
        assert new_proc.reaped is True
        assert new_proc.popen.poll() is not None
        assert new_sp.has_live(world.agent) is False
    finally:
        try:
            pm.unload()
        except Exception:
            pass
        for sp_mod in loaded_session_procs:
            try:
                sp_mod.close_all()
            except Exception:
                pass
        unregister_provider("hermes-agy")


def _bootstrap_secret_of(proc: Any) -> str:
    att = getattr(proc, "attachment", None)
    assert isinstance(att, dict)
    for item in att.get("entry", {}).get("env") or []:
        if item.get("name") == "HERMES_DELEGATED_MCP_BOOTSTRAP":
            return str(item["value"])
    raise AssertionError("bootstrap secret missing")


def test_cross_reload_plugin_manager_preserves_real_uds_bootstrap_across_generations(
    monkeypatch, tmp_path: Path
) -> None:
    from agent.delegated_runtime import get_delegated_runtime
    import agent.transports.delegated_mcp_uds as uds_mod
    from hermes_cli.plugins import PluginManager
    from providers import unregister_provider

    plugin_home = tmp_path / "pm-uds-home"
    plugins_dir = plugin_home / "plugins"
    plugins_dir.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[1]
    (plugins_dir / "hermes-agy").symlink_to(repo_root)
    empty_bundled = tmp_path / "empty-bundled-uds"
    empty_bundled.mkdir()
    (plugin_home / "config.yaml").write_text(
        "plugins:\n"
        "  enabled:\n"
        "    - hermes-agy\n"
        "  entries:\n"
        "    hermes-agy:\n"
        "      granted_capabilities:\n"
        "        - delegated_runtime\n",
        encoding="utf-8",
    )

    world = boot(
        monkeypatch,
        tmp_path,
        name="pm-uds-world",
        session_id="sess-pm-uds",
        home=plugin_home,
    )
    fake_bin = tmp_path / "fake-bin-uds"
    fake_bin.mkdir()
    (fake_bin / "agy").symlink_to(world.binary)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("HERMES_HOME", str(plugin_home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty_bundled))
    # Keep REAL uds_mod.register_child / unregister_child / _match_bootstrap!
    monkeypatch.setattr(uds_mod, "acquire_listener", lambda: True)
    monkeypatch.setattr(uds_mod, "release_listener", lambda: None)
    monkeypatch.setattr(uds_mod, "bridge_path", lambda: str(tmp_path / "pm-uds.sock"))

    loaded_session_procs: list = []
    pm = PluginManager(scope_key=str(plugin_home))
    entered = threading.Event()
    release = threading.Event()
    try:
        pm.discover_and_load()
        old_spec = get_delegated_runtime("agy_acp_delegated")
        assert old_spec is not None
        old_sp = sys.modules[old_spec.run_turn.__module__.rsplit(".", 1)[0] + ".session_proc"]
        loaded_session_procs.append(old_sp)

        world.write({
            "session_id": "acp-pm-uds-old",
            "prompts": [{
                "updates_before": ["old-gen"],
                "permission": _permission("read_notes", {"path": "uds.txt"}, 9410),
                "stopReason": "end_turn",
            }],
        })

        def gated_decide(*_args, **_kwargs):
            entered.set()
            assert release.wait(8)
            return {"outcome": {"outcome": "selected", "optionId": "allow"}}

        monkeypatch.setattr(old_sp, "decide", gated_decide)
        box: dict = {}

        def run_old_turn() -> None:
            try:
                box["result"] = old_spec.run_turn(world.agent, user_message="old", messages=[])
            except Exception as exc:
                box["error"] = exc

        t_old = threading.Thread(target=run_old_turn)
        t_old.start()
        assert entered.wait(8)
        old_proc = old_sp._lookup(world.agent)
        assert old_proc is not None
        old_secret = _bootstrap_secret_of(old_proc)
        assert uds_mod._match_bootstrap(old_secret) is world.agent

        # Reload plugin while old_proc is still draining on old_sp.
        pm.discover_and_load(force=True)
        new_spec = get_delegated_runtime("agy_acp_delegated")
        assert new_spec is not None
        new_sp = sys.modules[new_spec.run_turn.__module__.rsplit(".", 1)[0] + ".session_proc"]
        assert new_sp is not old_sp
        loaded_session_procs.append(new_sp)

        # New module starts replacement Q for the SAME agent before old_proc reaps.
        world.write({"session_id": "acp-pm-uds-new"})
        new_proc = new_sp.ensure(world.agent).proc
        new_secret = _bootstrap_secret_of(new_proc)
        assert new_secret != old_secret
        assert uds_mod._match_bootstrap(new_secret) is world.agent

        # Old module finishes and reaps P: Q's real UDS bootstrap must stay valid!
        release.set()
        t_old.join(timeout=8)
        assert not t_old.is_alive()
        assert box.get("error") is None
        assert box["result"]["error"] is None
        assert old_proc.reaped is True
        assert old_proc.popen.poll() is not None
        assert uds_mod._match_bootstrap(new_secret) is world.agent

        # Reaping Q on new_sp removes all rows for world.agent cleanly.
        new_sp.close_all()
        assert new_proc.reaped is True
        assert new_proc.popen.poll() is not None
        with uds_mod._state:
            left = [row for row in uds_mod._children if row[2] is world.agent]
        assert left == []
        assert uds_mod._match_bootstrap(new_secret) is None
    finally:
        release.set()
        try:
            pm.unload()
        except Exception:
            pass
        for sp_mod in loaded_session_procs:
            try:
                sp_mod.close_all()
            except Exception:
                pass
        uds_mod.unregister_child(world.agent)
        unregister_provider("hermes-agy")


def test_ephemeral_turn_finalizer_only_reaps_its_own_proc_leaving_replacement_alive(
    monkeypatch, tmp_path: Path
) -> None:
    home = tmp_path / "eph-overlap-home"
    work = tmp_path / "eph-overlap-work"
    slot: dict[str, str | None] = {"bin": None}
    probe = McpProbe(acquire=True, bridge=str(tmp_path / "eph-overlap.sock"))
    world_a = boot(
        monkeypatch,
        tmp_path,
        name="eph-a",
        session_id="sess-ephemeral-overlap",
        home=home,
        work=work,
        slot=slot,
        mcp=probe,
    )
    world_b = boot(
        monkeypatch,
        tmp_path,
        name="eph-b",
        session_id="sess-ephemeral-overlap",
        home=home,
        work=work,
        slot=slot,
        mcp=probe,
        store=world_a.agent.session_db,
        activate_which=False,
    )
    ephemeral_agent = world_a.agent
    ephemeral_agent._oneshot_session = True
    replacement_agent = world_b.agent

    world_a.write({
        "session_id": "acp-eph-p",
        "prompts": [{"updates_before": ["ephemeral-a"], "stopReason": "end_turn"}],
    })
    world_b.write({
        "session_id": "acp-eph-q",
        "prompts": [{
            "updates_before": ["replacement-b"],
            "permission": _permission("read_notes", {"path": "rep.txt"}, 9420),
            "stopReason": "end_turn",
        }],
    })
    real_prompt = runtime.prompt
    at_handoff = threading.Event()
    resume_a = threading.Event()
    b_in_prompt = threading.Event()
    release_b = threading.Event()
    box: dict = {}

    def gated_prompt(agent, proc, blocks, *, timeout=None):
        if agent is ephemeral_agent and "proc_p" not in box:
            box["proc_p"] = proc
            at_handoff.set()
            assert resume_a.wait(8)
        return real_prompt(agent, proc, blocks, timeout=timeout)

    def gated_decide(*_args, **_kwargs):
        b_in_prompt.set()
        assert release_b.wait(8)
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}

    monkeypatch.setattr(runtime, "prompt", gated_prompt)
    monkeypatch.setattr(session_proc, "decide", gated_decide)

    def run_ephemeral_a() -> None:
        try:
            box["res_a"] = runtime.run_turn(ephemeral_agent, user_message="eph", messages=[])
        except Exception as exc:
            box["err_a"] = exc

    def run_replacement_b() -> None:
        try:
            box["res_b"] = runtime.run_turn(replacement_agent, user_message="rep", messages=[])
        except Exception as exc:
            box["err_b"] = exc

    try:
        world_a.activate()
        t_a = threading.Thread(target=run_ephemeral_a)
        t_a.start()
        assert at_handoff.wait(8)
        proc_p = box["proc_p"]

        # Deferred unload marks P retiring while ephemeral turn A is paused before prompt().
        session_proc.close_all(defer_active=True)
        assert proc_p.retire_on_idle is True
        assert proc_p.popen.poll() is None

        # Same-key replacement turn B detaches P, publishes Q, and holds an active prompt on Q.
        world_b.activate()
        t_b = threading.Thread(target=run_replacement_b)
        t_b.start()
        assert b_in_prompt.wait(8)
        proc_q = session_proc._lookup(replacement_agent)
        assert proc_q is not None
        assert proc_q is not proc_p
        assert proc_q.active_turns >= 1

        # Ephemeral turn A finishes and runs its outer finally: P is reaped, Q stays alive!
        resume_a.set()
        t_a.join(timeout=8)
        assert not t_a.is_alive()
        assert box.get("err_a") is None
        assert box["res_a"]["error"] is None
        assert box["res_a"]["final_response"] == "ephemeral-a"
        assert proc_p.reaped is True
        assert proc_p.popen.poll() is not None
        assert session_proc._lookup(replacement_agent) is proc_q
        assert proc_q.reaped is False
        assert proc_q.popen.poll() is None
        assert proc_q.active_turns >= 1

        # Replacement turn B completes normally on Q, and Q remains live and mapped.
        release_b.set()
        t_b.join(timeout=8)
        assert not t_b.is_alive()
        assert box.get("err_b") is None
        assert box["res_b"]["error"] is None
        assert box["res_b"]["final_response"] == "replacement-b"
        assert has_live(replacement_agent) is True
        assert session_proc._lookup(replacement_agent) is proc_q
        assert proc_q.popen.poll() is None
    finally:
        resume_a.set()
        release_b.set()
        session_proc.close_all()


def test_ephemeral_failed_reuse_reaps_child_and_releases_mcp_unmocked(
    monkeypatch, tmp_path: Path
) -> None:
    probe = McpProbe(acquire=True, bridge=str(tmp_path / "eph-reuse-fail.sock"))
    world = boot(
        monkeypatch,
        tmp_path,
        name="eph-reuse-fail",
        session_id="sess-eph-reuse-fail",
        mcp=probe,
    )
    world.write({
        "session_id": "acp-eph-reuse-fail",
        "errors": {
            "session/set_model": {"code": -32000, "message": "not logged in"},
        },
        "prompts": [{"updates_before": ["first-ok"], "stopReason": "end_turn"}],
    })
    assert runtime.close_proc is runtime._DEFAULT_CLOSE_PROC
    set_surface_fn(lambda: "local")
    first = runtime.run_turn(world.agent, user_message="hi", messages=[])
    assert first["error"] is None
    assert first["final_response"] == "first-ok"
    assert world.spawns() == 1
    assert has_live(world.agent) is True
    proc_p = session_proc._lookup(world.agent)
    assert proc_p is not None
    assert proc_p.popen.poll() is None
    assert probe.acquires == 1
    assert probe.releases == 0
    assert probe.registers == [world.agent]
    assert probe.unregisters == []

    # Ephemeral follow-up reuses P and fails during session/set_model before ensure() returns.
    world.agent.platform = "cron"
    world.agent.model = "claude-opus-4-6"
    second = runtime.run_turn(world.agent, user_message="second", messages=[])
    assert second["error"] == "auth_required"
    assert world.spawns() == 1
    assert has_live(world.agent) is False
    assert session_proc._lookup(world.agent) is None
    assert proc_p.reaped is True
    assert proc_p.reap_done.is_set() is True
    assert proc_p.popen.poll() is not None
    assert probe.releases == 1
    assert probe.unregisters == [world.agent]
    assert getattr(world.agent, "_delegated_interrupt_hooks", None) is None


def test_ephemeral_failed_reuse_does_not_kill_concurrent_replacement(
    monkeypatch, tmp_path: Path
) -> None:
    home = tmp_path / "eph-fail-rep-home"
    work = tmp_path / "eph-fail-rep-work"
    slot: dict[str, str | None] = {"bin": None}
    probe = McpProbe(acquire=True, bridge=str(tmp_path / "eph-fail-rep.sock"))
    world_a = boot(
        monkeypatch,
        tmp_path,
        name="eph-fail-a",
        session_id="sess-eph-fail-rep",
        home=home,
        work=work,
        slot=slot,
        mcp=probe,
    )
    world_b = boot(
        monkeypatch,
        tmp_path,
        name="eph-fail-b",
        session_id="sess-eph-fail-rep",
        home=home,
        work=work,
        slot=slot,
        mcp=probe,
        store=world_a.agent.session_db,
        activate_which=False,
    )
    world_a.write({
        "session_id": "acp-eph-fail-p",
        "errors": {
            "session/set_model": {"code": -32000, "message": "not logged in"},
        },
        "prompts": [{"updates_before": ["p-ok"], "stopReason": "end_turn"}],
    })
    world_b.write({
        "session_id": "acp-eph-fail-q",
        "prompts": [{"updates_before": ["q-ok"], "stopReason": "end_turn"}],
    })
    assert runtime.close_proc is runtime._DEFAULT_CLOSE_PROC
    world_a.activate()
    proc_p = session_proc.ensure(world_a.agent).proc
    assert proc_p.popen.poll() is None
    assert probe.acquires == 1
    assert probe.releases == 0

    world_a.agent._oneshot_session = True
    world_a.agent.model = "claude-opus-4-6"

    real_failure = runtime._failure
    in_failure = threading.Event()
    resume_a = threading.Event()
    box: dict = {}

    def gated_failure(exc, messages, agent=None, *, proc=None):
        if agent is world_a.agent:
            in_failure.set()
            assert resume_a.wait(8)
        return real_failure(exc, messages, agent=agent, proc=proc)

    monkeypatch.setattr(runtime, "_failure", gated_failure)

    def run_ephemeral_a() -> None:
        try:
            box["res_a"] = runtime.run_turn(world_a.agent, user_message="fail", messages=[])
        except Exception as exc:
            box["err_a"] = exc

    try:
        t_a = threading.Thread(target=run_ephemeral_a)
        t_a.start()
        assert in_failure.wait(8)
        assert proc_p.active_turns == 1
        assert proc_p.reaped is False

        # Deferred unload retires P while A is still inside its active_turn frame;
        # replacement turn B detaches P and publishes Q on the same key.
        session_proc.close_all(defer_active=True)
        assert proc_p.retire_on_idle is True
        assert proc_p.popen.poll() is None

        world_b.activate()
        res_b = runtime.run_turn(world_b.agent, user_message="rep", messages=[])
        assert res_b["error"] is None
        assert res_b["final_response"] == "q-ok"
        proc_q = session_proc._lookup(world_b.agent)
        assert proc_q is not None
        assert proc_q is not proc_p
        assert proc_q.popen.poll() is None

        # A finishes exiting its ephemeral turn: P is reaped, Q stays alive and mapped.
        resume_a.set()
        t_a.join(timeout=8)
        assert not t_a.is_alive()
        assert box.get("err_a") is None
        assert box["res_a"]["error"] == "auth_required"
        assert proc_p.reaped is True
        assert proc_p.reap_done.is_set() is True
        assert proc_p.popen.poll() is not None
        assert probe.releases == 1
        assert probe.unregisters == [world_a.agent]
        assert has_live(world_b.agent) is True
        assert session_proc._lookup(world_b.agent) is proc_q
        assert proc_q.reaped is False
        assert proc_q.popen.poll() is None
    finally:
        resume_a.set()
        session_proc.close_all()


def test_mid_turn_timeout_preserves_partial_tool_rows_and_clears_binding(
    monkeypatch, tmp_path: Path
) -> None:
    from agent.turn_failure_copy import PARTIAL_FAILED_TURN_NOTICE, failed_turn_notice

    monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.35)
    world = boot(monkeypatch, tmp_path, name="partial-timeout", session_id="sess-partial-to")
    world.agent.session_db.values[(world.agent.session_id, "hermes_agy_acp")] = {
        "session_id": "stale-prior-binding",
        "cwd": str(world.work),
        "dirs_fingerprint": "",
        "prompt_fingerprint": "",
        "mcp_fingerprint": "",
    }
    world.write(
        {
            "session_id": "acp-partial-timeout",
            "prompts": [
                {
                    "updates_before": ["Checking status..."],
                    "raw_updates_before": [
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "tool-live-1",
                            "name": "run_command",
                            "kind": "execute",
                            "rawInput": {"CommandLine": "sleep 600"},
                        }
                    ],
                    "hang_after_updates": True,
                }
            ],
        }
    )

    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run long task",
            messages=[{"role": "user", "content": "run long task"}],
        )
        assert result["error"] == "agy_prompt_timeout"
        assert result["failure_reason"] == "timeout"
        assert result["failure_retryable"] is True
        assert result["completed"] is False
        assert result["partial"] is True
        assert "0.35s" in result["final_response"]
        assert [row["role"] for row in result["messages"]] == [
            "user",
            "assistant",
            "assistant",
            "tool",
        ]
        assert failed_turn_notice(result["messages"]) == PARTIAL_FAILED_TURN_NOTICE
        # Binding must be cleared on timeout and never persisted for the failed session.
        assert world.agent.session_db.values.get((world.agent.session_id, "hermes_agy_acp")) is None
    finally:
        session_proc.close_all()


def test_startup_initialize_timeout_through_run_turn_is_retryable_timeout(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(session_proc, "INITIALIZE_TIMEOUT", 0.2)
    world = boot(monkeypatch, tmp_path, name="hang-init", session_id="sess-hang-init")
    world.write({"hang_on": ["initialize"]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="hello",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert result["error"] == "agy_acp_timeout"
        assert result["failure_reason"] == "timeout"
        assert result["failure_retryable"] is True
        assert result["api_calls"] == 0
        assert result["completed"] is False
        assert result["partial"] is True
        assert "initialize" in result["final_response"]
        assert "timed out" in result["final_response"].lower()
        assert has_live(world.agent) is False
    finally:
        session_proc.close_all()


def test_core_delegated_runtime_turn_refuses_fallback_after_tool_activity_and_allows_pre_tool_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    from agent.conversation_loop import _close_durable_failed_turn, _delegated_runtime_turn
    from agent.delegated_runtime import DelegatedRuntimeSpec
    from agent.turn_failure_copy import PARTIAL_FAILED_TURN_NOTICE

    spec = DelegatedRuntimeSpec(
        api_mode="agy_acp_delegated",
        run_turn=runtime.run_turn,
        activate_fallback=runtime.activate_fallback,
        owns_authoritative_thread=True,
        supports_hermes_compaction=False,
        refuses_checkpoint_required=True,
        background_review_fallback_mode=None,
        lease_host_id=None,
        close_session=runtime.close_session,
    )

    def _wire_fallback_hooks(agent: Any) -> tuple[list[Any], list[list[dict]]]:
        activated: list[Any] = []
        flushed: list[list[dict]] = []
        agent.provider = "hermes-agy"
        agent.api_mode = "agy_acp_delegated"
        agent.log_prefix = "[test] "
        agent._persist_disabled = False
        agent._has_pending_fallback = lambda: True
        agent._buffer_diagnostic_status = lambda _msg: None

        def _try_activate(*, reason=None):
            activated.append(reason)
            return True

        def _flush(msgs):
            flushed.append(list(msgs))
            return True

        agent._try_activate_fallback = _try_activate
        agent._flush_messages_to_session_db = _flush
        agent._session_db = agent.session_db
        agent._session_db.latest_conversation_role = lambda _sid: "user"
        return activated, flushed

    # 1. Mid-turn rate_limit and billing AFTER a completed tool call refuse fallback,
    #    preserve partial rows, and let core _close_durable_failed_turn append PARTIAL_FAILED_TURN_NOTICE.
    slot: dict[str, str | None] = {"bin": None}
    world_mid = boot(
        monkeypatch,
        tmp_path,
        name="core-fb-mid",
        session_id="sess-core-fb-mid",
        slot=slot,
        activate_which=True,
    )
    activated_mid, flushed_mid = _wire_fallback_hooks(world_mid.agent)
    world_mid.write(
        {
            "session_id": "acp-core-fb-mid",
            "prompts": [
                {
                    "raw_updates_before": [
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "tc-mid-1",
                            "name": "run_command",
                            "kind": "execute",
                            "rawInput": {"CommandLine": "echo side-effect"},
                        },
                        {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": "tc-mid-1",
                            "status": "completed",
                            "rawOutput": {"exit_code": 0, "output": "side-effect\n"},
                        },
                    ],
                    "error_after_updates": {"code": -32000, "message": "HTTP 429 rate limit exceeded"},
                },
                {
                    "raw_updates_before": [
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "tc-mid-2",
                            "name": "run_command",
                            "kind": "execute",
                            "rawInput": {"CommandLine": "echo side-effect-2"},
                        },
                        {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": "tc-mid-2",
                            "status": "completed",
                            "rawOutput": {"exit_code": 0, "output": "side-effect-2\n"},
                        },
                    ],
                    "error_after_updates": {"code": -32000, "message": "billing hard limit reached"},
                },
            ],
        }
    )

    # 2. Pre-tool rate_limit (even with prior-turn tool rows in s.messages!) activates fallback.
    world_pre = boot(
        monkeypatch,
        tmp_path,
        name="core-fb-pre",
        session_id="sess-core-fb-pre",
        slot=slot,
        activate_which=False,
    )
    activated_pre, _flushed_pre = _wire_fallback_hooks(world_pre.agent)
    world_pre.write(
        {
            "session_id": "acp-core-fb-pre",
            "prompts": [
                {
                    "error": {"code": -32000, "message": "HTTP 429 rate limit exceeded"},
                }
            ],
        }
    )

    try:
        for expected_error, turn_id in (("rate_limit", "turn-mid-1"), ("billing", "turn-mid-2")):
            flushed_mid.clear()
            state_mid = SimpleNamespace(
                turn_id=turn_id,
                user_message="do side effect",
                original_user_message="do side effect",
                messages=[{"role": "user", "content": "do side effect"}],
                effective_task_id=None,
                _should_review_memory=False,
                api_call_count=0,
                active_system_prompt="",
            )
            mid_result = _delegated_runtime_turn(world_mid.agent, state_mid, spec)
            assert mid_result is not None
            assert activated_mid == []
            assert mid_result["error"] == expected_error
            assert mid_result.get("partial_tool_activity") is True
            assert [row["role"] for row in mid_result["messages"]] == ["user", "assistant", "tool"]

            # Core's durable failed-turn closer persists the partial tool rows + PARTIAL_FAILED_TURN_NOTICE.
            _close_durable_failed_turn(world_mid.agent, mid_result)
            assert flushed_mid
            persisted_rows = flushed_mid[-1]
            assert [row["role"] for row in persisted_rows] == ["user", "assistant", "tool", "assistant"]
            assert persisted_rows[-1]["content"] == PARTIAL_FAILED_TURN_NOTICE
            assert persisted_rows[-1].get("display_kind") == "failed_turn"

        world_pre.activate()
        prior_messages = [
            {"role": "user", "content": "turn 1"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc-old-1",
                        "type": "function",
                        "function": {"name": "exec_command", "arguments": '{"command": "pwd"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc-old-1", "content": "/tmp"},
            {"role": "assistant", "content": "finished turn 1"},
            {"role": "user", "content": "turn 2"},
        ]
        state_pre = SimpleNamespace(
            turn_id="turn-pre-1",
            user_message="turn 2",
            original_user_message="turn 2",
            messages=list(prior_messages),
            effective_task_id=None,
            _should_review_memory=False,
            api_call_count=0,
            active_system_prompt="",
        )
        pre_result = _delegated_runtime_turn(world_pre.agent, state_pre, spec)
        assert pre_result is None
        assert len(activated_pre) == 1
    finally:
        session_proc.close_all()


@pytest.mark.parametrize(
    "outcome",
    ["success", "timeout", "eof", "rpc_error", "unexpected_error"],
)
def test_multi_layer_json_secret_redacted_across_run_turn_outcomes(
    monkeypatch, tmp_path: Path, outcome: str
) -> None:
    secret = 'forwarded"quote\\slash\ncredential-91ab'
    inner = json.dumps({"credential": secret, f"k-{secret}": secret})
    middle = json.dumps({"payload": inner, inner: secret})
    outer_dict = {"payload": middle, middle: inner, "two_layer": inner}

    if outcome == "timeout":
        monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.3)

    probe = McpProbe(
        acquire=True,
        bridge=str(tmp_path / f"multi-{outcome}.sock"),
        bootstrap=secret,
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"multi-{outcome}",
        session_id=f"sess-multi-{outcome}",
        mcp=probe,
    )

    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-done",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(outer_dict),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-done",
            "status": "completed",
            "rawOutput": dict(outer_dict),
        },
    ]
    if outcome != "success":
        raw_updates.append(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(outer_dict),
            }
        )

    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [json.dumps(outer_dict)]
        prompt_spec["stopReason"] = "end_turn"
    elif outcome == "timeout":
        prompt_spec["hang_after_updates"] = True
    elif outcome == "eof":
        prompt_spec["die_after_updates"] = True
    elif outcome == "rpc_error":
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}
    elif outcome == "unexpected_error":
        prompt_spec["updates_after"] = ["trigger-boom"]
        prompt_spec["stopReason"] = "end_turn"
        real_note = session_proc._note_update

        def _boom_on_sentinel(proc, params):
            real_note(proc, params)
            upd = params.get("update") if isinstance(params, dict) else None
            if (
                isinstance(upd, dict)
                and upd.get("sessionUpdate") == "agent_message_chunk"
                and (upd.get("content") or {}).get("text") == "trigger-boom"
            ):
                raise RuntimeError("unexpected mid-turn crash")

        monkeypatch.setattr(session_proc, "_note_update", _boom_on_sentinel)

    world.write({"session_id": f"acp-multi-{outcome}", "prompts": [prompt_spec]})

    def _assert_3layer_clean(raw_str: str) -> None:
        l1 = json.loads(raw_str)
        l2 = json.loads(l1["payload"])
        l3 = json.loads(l2["payload"])
        assert l3["credential"] == "<REDACTED>"
        assert l3["k-<REDACTED>"] == "<REDACTED>"
        assert all(secret not in k for k in l3)
        two = json.loads(l1["two_layer"])
        assert two["credential"] == "<REDACTED>"
        l1_json_keys = [k for k in l1 if k not in {"payload", "two_layer"}]
        assert len(l1_json_keys) == 1
        assert json.loads(json.loads(l1_json_keys[0])["payload"])["credential"] == "<REDACTED>"
        assert json.loads(l1[l1_json_keys[0]])["credential"] == "<REDACTED>"

    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run nested tool",
            messages=[{"role": "user", "content": "run nested tool"}],
        )
        if outcome == "success":
            assert result["error"] is None
            _assert_3layer_clean(result["final_response"])
        elif outcome == "timeout":
            assert result["error"] == "agy_prompt_timeout"
        elif outcome == "eof":
            assert str(result["error"]).startswith("agy_exited:")
        elif outcome == "rpc_error":
            assert result["error"] == "overloaded"
        elif outcome == "unexpected_error":
            assert result["error"] is not None

        tool_call_args: list[str] = []
        tool_outputs: dict[str, str] = {}
        for row in result["messages"]:
            if row.get("role") == "assistant" and row.get("tool_calls"):
                for call in row["tool_calls"]:
                    tool_call_args.append(call["function"]["arguments"])
            elif row.get("role") == "tool":
                tool_outputs[row["tool_call_id"]] = row["content"]

        expected_calls = 1 if outcome == "success" else 2
        assert len(tool_call_args) == expected_calls
        for arg_str in tool_call_args:
            _assert_3layer_clean(arg_str)

        assert "tc-done" in tool_outputs
        _assert_3layer_clean(tool_outputs["tc-done"])
        if outcome != "success":
            assert "tc-live" in tool_outputs
            assert "incomplete" in tool_outputs["tc-live"]
    finally:
        session_proc.close_all()


@pytest.mark.parametrize("mode", ["alone", "paired"])
@pytest.mark.parametrize("outcome", ["success", "rpc_error"])
def test_long_forwarded_secret_redacted_in_run_turn(
    monkeypatch, tmp_path: Path, mode: str, outcome: str
) -> None:
    from session_config import ForwardedMcpConfig

    long_secret = 'long"credential\\line\n' + ("x" * 16_385)
    normal_boot = "normal-bootstrap-42"
    probe = (
        McpProbe(acquire=False)
        if mode == "alone"
        else McpProbe(
            acquire=True,
            bridge=str(tmp_path / f"long-{mode}-{outcome}.sock"),
            bootstrap=normal_boot,
        )
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"long-{mode}-{outcome}",
        session_id=f"sess-long-{mode}-{outcome}",
        mcp=probe,
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(entries=(), fingerprint="", secrets=(long_secret,)),
    )

    payload_dict = {
        "credential": long_secret,
        f"k-{long_secret}": [long_secret],
        "nested": json.dumps({"deep": long_secret}),
        "boot": normal_boot,
    }
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-long-done",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-long-done",
            "status": "completed",
            "rawOutput": dict(payload_dict),
        },
    ]
    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [json.dumps({"final": long_secret, "boot": normal_boot})]
        prompt_spec["stopReason"] = "end_turn"
    else:
        raw_updates.append(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-long-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(payload_dict),
            }
        )
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}

    world.write({"session_id": f"acp-long-{mode}-{outcome}", "prompts": [prompt_spec]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run long secret tool",
            messages=[{"role": "user", "content": "run long secret tool"}],
        )
        assert long_secret not in str(result)
        if outcome == "success":
            assert result["error"] is None
            final_obj = json.loads(result["final_response"])
            assert final_obj["final"] == "<REDACTED>"
            if mode == "paired":
                assert final_obj["boot"] == "<REDACTED>"
        else:
            assert result["error"] == "overloaded"

        arg_rows = [
            call["function"]["arguments"]
            for row in result["messages"]
            if row.get("role") == "assistant" and row.get("tool_calls")
            for call in row["tool_calls"]
        ]
        tool_rows = {
            row["tool_call_id"]: row["content"]
            for row in result["messages"]
            if row.get("role") == "tool"
        }
        assert len(arg_rows) == (1 if outcome == "success" else 2)
        for arg_str in arg_rows:
            decoded = json.loads(arg_str)
            assert decoded["credential"] == "<REDACTED>"
            assert decoded["k-<REDACTED>"] == ["<REDACTED>"]
            assert json.loads(decoded["nested"])["deep"] == "<REDACTED>"
            if mode == "paired":
                assert decoded["boot"] == "<REDACTED>"

        done_out = json.loads(tool_rows["tc-long-done"])
        assert done_out["credential"] == "<REDACTED>"
        assert done_out["k-<REDACTED>"] == ["<REDACTED>"]
        assert json.loads(done_out["nested"])["deep"] == "<REDACTED>"
        if outcome != "success":
            assert "incomplete" in tool_rows["tc-long-live"]
    finally:
        session_proc.close_all()


@pytest.mark.parametrize("placement", ["arguments", "output", "interim"])
def test_deep_nested_json_preserves_completed_tool_pairs_in_run_turn(
    monkeypatch, tmp_path: Path, placement: str
) -> None:
    import turn_accounting

    secret = "deep-secret-91ab"
    deep = "[" * 1500 + json.dumps(secret) + "]" * 1500
    real_loads = turn_accounting.json.loads

    def _raising_loads(text: str, *args, **kwargs):
        if text == deep:
            raise RecursionError("maximum recursion depth exceeded while decoding JSON")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(turn_accounting.json, "loads", _raising_loads)

    probe = McpProbe(
        acquire=True,
        bridge=str(tmp_path / f"deep-{placement}.sock"),
        bootstrap=secret,
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"deep-{placement}",
        session_id=f"sess-deep-{placement}",
        mcp=probe,
    )
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-normal",
            "name": "run_command",
            "kind": "execute",
            "status": "pending",
            "rawInput": {"CommandLine": "echo normal"},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-normal",
            "status": "completed",
            "rawOutput": {"exit_code": 0, "output": "normal\n"},
        },
    ]
    if placement == "interim":
        raw_updates.append(
            {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": json.dumps({"interim": deep})},
            }
        )
    raw_updates.append(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-second",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": {"payload": deep} if placement == "arguments" else {"ok": True},
        }
    )
    raw_updates.append(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-second",
            "status": "completed",
            "rawOutput": {"payload": deep} if placement == "output" else {"ok": True},
        }
    )
    world.write(
        {
            "session_id": f"acp-deep-{placement}",
            "prompts": [
                {
                    "raw_updates_before": raw_updates,
                    "error_after_updates": {"code": -32000, "message": "provider overloaded"},
                }
            ],
        }
    )
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run deep json turn",
            messages=[{"role": "user", "content": "run deep json turn"}],
        )
        assert result["error"] == "overloaded"
        assert secret not in str(result)
        tool_ids = [
            row["tool_call_id"]
            for row in result["messages"]
            if row.get("role") == "tool"
        ]
        assert tool_ids == ["tc-normal", "tc-second"]
        if placement == "interim":
            interim_rows = [
                row["content"]
                for row in result["messages"]
                if row.get("role") == "assistant" and isinstance(row.get("content"), str)
            ]
            assert any(json.loads(c) == {"interim": "<REDACTED>"} for c in interim_rows)
    finally:
        session_proc.close_all()


@pytest.mark.parametrize("secret,ordinary", [('credential-91ab"', "credential-91ab"), ("credential-91ab\\", "credential-91ab\nnext")])
@pytest.mark.parametrize("outcome", ["success", "rpc_error"])
def test_quote_and_backslash_ending_secrets_keep_valid_json_in_run_turn(
    monkeypatch, tmp_path: Path, secret: str, ordinary: str, outcome: str
) -> None:
    tag = "quote" if secret.endswith('"') else "slash"
    probe = McpProbe(
        acquire=True,
        bridge=str(tmp_path / f"syntax-{tag}-{outcome}.sock"),
        bootstrap=secret,
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"syntax-{tag}-{outcome}",
        session_id=f"sess-syntax-{tag}-{outcome}",
        mcp=probe,
    )
    payload = {"credential": secret, "ordinary": ordinary}
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-syn-1",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(payload),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-syn-1",
            "status": "completed",
            "rawOutput": dict(payload),
        },
    ]
    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [json.dumps({"ordinary": ordinary})]
        prompt_spec["stopReason"] = "end_turn"
    else:
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}

    world.write({"session_id": f"acp-syntax-{tag}-{outcome}", "prompts": [prompt_spec]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run syntax check",
            messages=[{"role": "user", "content": "run syntax check"}],
        )
        if outcome == "success":
            assert result["error"] is None
            assert json.loads(result["final_response"]) == {"ordinary": ordinary}
        else:
            assert result["error"] == "overloaded"

        args_rows = [
            call["function"]["arguments"]
            for row in result["messages"]
            if row.get("role") == "assistant" and row.get("tool_calls")
            for call in row["tool_calls"]
        ]
        tool_rows = [
            row["content"]
            for row in result["messages"]
            if row.get("role") == "tool"
        ]
        assert len(args_rows) == 1
        assert len(tool_rows) == 1
        assert json.loads(args_rows[0]) == {"credential": "<REDACTED>", "ordinary": ordinary}
        assert json.loads(tool_rows[0]) == {"credential": "<REDACTED>", "ordinary": ordinary}
    finally:
        session_proc.close_all()


@pytest.mark.parametrize("mode", ["alone", "paired"])
@pytest.mark.parametrize(
    "outcome",
    ["success", "timeout", "eof", "rpc_error", "unexpected_error"],
)
def test_long_secret_truncated_json_redacted_across_run_turn_outcomes(
    monkeypatch, tmp_path: Path, mode: str, outcome: str
) -> None:
    from session_config import ForwardedMcpConfig

    long_secret = 'long"credential\\line\n' + ("x" * 16_385)
    normal_boot = "normal-bootstrap-42"
    escaped_1 = json.dumps(long_secret)[1:-1]
    escaped_2 = json.dumps(escaped_1)[1:-1]
    cut_1 = json.dumps({"credential": long_secret})[:-1]
    cut_2 = json.dumps({"payload": json.dumps({"credential": long_secret})})[:-1]

    if outcome == "timeout":
        monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.3)

    probe = (
        McpProbe(acquire=False)
        if mode == "alone"
        else McpProbe(
            acquire=True,
            bridge=str(tmp_path / f"long-trunc-{mode}-{outcome}.sock"),
            bootstrap=normal_boot,
        )
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"long-trunc-{mode}-{outcome}",
        session_id=f"sess-long-trunc-{mode}-{outcome}",
        mcp=probe,
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(entries=(), fingerprint="", secrets=(long_secret,)),
    )

    payload_dict = {
        "trunc_val": cut_1,
        "trunc_multi": cut_2,
        cut_1: "key-carried",
        "boot": normal_boot,
    }
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-trunc-done",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-trunc-done",
            "status": "completed",
            "rawOutput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-trunc-raw",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": {"payload": cut_1, cut_1: "raw-key"},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-trunc-raw",
            "status": "completed",
            "rawOutput": cut_1,
        },
    ]
    if outcome != "success":
        raw_updates.append(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-trunc-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(payload_dict),
            }
        )

    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [cut_1]
        prompt_spec["stopReason"] = "end_turn"
    elif outcome == "timeout":
        prompt_spec["hang_after_updates"] = True
    elif outcome == "eof":
        prompt_spec["die_after_updates"] = True
    elif outcome == "rpc_error":
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}
    elif outcome == "unexpected_error":
        prompt_spec["updates_after"] = ["trigger-boom"]
        prompt_spec["stopReason"] = "end_turn"
        real_note = session_proc._note_update

        def _boom_on_sentinel(proc, params):
            real_note(proc, params)
            upd = params.get("update") if isinstance(params, dict) else None
            if (
                isinstance(upd, dict)
                and upd.get("sessionUpdate") == "agent_message_chunk"
                and (upd.get("content") or {}).get("text") == "trigger-boom"
            ):
                raise RuntimeError("unexpected mid-turn crash")

        monkeypatch.setattr(session_proc, "_note_update", _boom_on_sentinel)

    world.write({"session_id": f"acp-long-trunc-{mode}-{outcome}", "prompts": [prompt_spec]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run long truncated tool",
            messages=[{"role": "user", "content": "run long truncated tool"}],
        )
        serialized_result = str(result)
        assert long_secret not in serialized_result
        assert escaped_1 not in serialized_result
        assert escaped_2 not in serialized_result
        assert "x" * 1000 not in serialized_result

        if outcome == "success":
            assert result["error"] is None
            assert json.loads(result["final_response"] + "}") == {"credential": "<REDACTED>"}
        elif outcome == "timeout":
            assert result["error"] == "agy_prompt_timeout"
        elif outcome == "eof":
            assert str(result["error"]).startswith("agy_exited:")
        elif outcome == "rpc_error":
            assert result["error"] == "overloaded"
        elif outcome == "unexpected_error":
            assert result["error"] is not None

        arg_rows = [
            call["function"]["arguments"]
            for row in result["messages"]
            if row.get("role") == "assistant" and row.get("tool_calls")
            for call in row["tool_calls"]
        ]
        tool_rows = {
            row["tool_call_id"]: row["content"]
            for row in result["messages"]
            if row.get("role") == "tool"
        }
        assert len(arg_rows) == (2 if outcome == "success" else 3)
        for idx, arg_str in enumerate(arg_rows):
            decoded = json.loads(arg_str)
            if idx == 1:
                assert json.loads(decoded["payload"] + "}") == {"credential": "<REDACTED>"}
                raw_keys = [k for k in decoded if k != "payload"]
                assert len(raw_keys) == 1
                assert json.loads(raw_keys[0] + "}") == {"credential": "<REDACTED>"}
                assert decoded[raw_keys[0]] == "raw-key"
                continue
            assert json.loads(decoded["trunc_val"] + "}") == {"credential": "<REDACTED>"}
            assert json.loads(json.loads(decoded["trunc_multi"] + "}")["payload"]) == {
                "credential": "<REDACTED>"
            }
            trunc_keys = [
                k for k in decoded if k not in {"trunc_val", "trunc_multi", "boot"}
            ]
            assert len(trunc_keys) == 1
            assert json.loads(trunc_keys[0] + "}") == {"credential": "<REDACTED>"}
            assert decoded[trunc_keys[0]] == "key-carried"
            if mode == "paired":
                assert decoded["boot"] == "<REDACTED>"

        done_out = json.loads(tool_rows["tc-trunc-done"])
        assert json.loads(done_out["trunc_val"] + "}") == {"credential": "<REDACTED>"}
        assert json.loads(json.loads(done_out["trunc_multi"] + "}")["payload"]) == {
            "credential": "<REDACTED>"
        }
        out_keys = [
            k for k in done_out if k not in {"trunc_val", "trunc_multi", "boot"}
        ]
        assert len(out_keys) == 1
        assert json.loads(out_keys[0] + "}") == {"credential": "<REDACTED>"}
        assert json.loads(tool_rows["tc-trunc-raw"] + "}") == {"credential": "<REDACTED>"}
        if outcome != "success":
            assert "incomplete" in tool_rows["tc-trunc-live"]
    finally:
        session_proc.close_all()


def _wrap_malformed_layers(secret: str, layers: int) -> str:
    doc = json.dumps({"credential": secret})
    for _ in range(layers - 1):
        doc = json.dumps({"payload": doc})
    return doc[:-1]


@pytest.mark.parametrize("mode", ["alone", "paired"])
@pytest.mark.parametrize(
    "outcome",
    ["success", "timeout", "eof", "rpc_error", "unexpected_error"],
)
def test_deeply_escaped_malformed_json_redacted_across_run_turn_outcomes(
    monkeypatch, tmp_path: Path, mode: str, outcome: str
) -> None:
    from session_config import ForwardedMcpConfig

    long_secret = 'long"credential\\line\n' + ("x" * 16_385)
    normal_boot = "normal-bootstrap-42"
    cut_5 = _wrap_malformed_layers(long_secret, 5)
    cut_6 = _wrap_malformed_layers(long_secret, 6)
    cut_8 = _wrap_malformed_layers(long_secret, 8)
    assert len(cut_5) > 16_000

    if outcome == "timeout":
        monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.3)

    probe = (
        McpProbe(acquire=False)
        if mode == "alone"
        else McpProbe(
            acquire=True,
            bridge=str(tmp_path / f"deep-mal-{mode}-{outcome}.sock"),
            bootstrap=normal_boot,
        )
    )
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"deep-mal-{mode}-{outcome}",
        session_id=f"sess-deep-mal-{mode}-{outcome}",
        mcp=probe,
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(entries=(), fingerprint="", secrets=(long_secret,)),
    )

    payload_dict = {
        "val_5": cut_5,
        "val_6": cut_6,
        "val_8": cut_8,
        cut_5: "key-5",
        cut_6: "key-6",
        cut_8: "key-8",
        "ordinary": "C:\\Users\\alice\\notes",
        "boot": normal_boot,
    }
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-deep-dict",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-deep-dict",
            "status": "completed",
            "rawOutput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-deep-raw",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": {"payload": cut_6, cut_8: "raw-key"},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-deep-raw",
            "status": "completed",
            "rawOutput": cut_5,
        },
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-deep-exec",
            "name": "run_command",
            "kind": "execute",
            "status": "pending",
            "rawInput": {"CommandLine": cut_5},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-deep-exec",
            "status": "completed",
            "rawOutput": {"exit_code": 0, "output": cut_6},
        },
    ]
    if outcome != "success":
        raw_updates.append(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-deep-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(payload_dict),
            }
        )

    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [cut_5]
        prompt_spec["stopReason"] = "end_turn"
    elif outcome == "timeout":
        prompt_spec["hang_after_updates"] = True
    elif outcome == "eof":
        prompt_spec["die_after_updates"] = True
    elif outcome == "rpc_error":
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}
    elif outcome == "unexpected_error":
        prompt_spec["updates_after"] = ["trigger-boom"]
        prompt_spec["stopReason"] = "end_turn"
        real_note = session_proc._note_update

        def _boom_on_sentinel(proc, params):
            real_note(proc, params)
            upd = params.get("update") if isinstance(params, dict) else None
            if (
                isinstance(upd, dict)
                and upd.get("sessionUpdate") == "agent_message_chunk"
                and (upd.get("content") or {}).get("text") == "trigger-boom"
            ):
                raise RuntimeError("unexpected mid-turn crash")

        monkeypatch.setattr(session_proc, "_note_update", _boom_on_sentinel)

    world.write({"session_id": f"acp-deep-mal-{mode}-{outcome}", "prompts": [prompt_spec]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run deeply escaped malformed tool",
            messages=[{"role": "user", "content": "run deeply escaped malformed tool"}],
        )
        serialized_result = str(result)
        assert long_secret not in serialized_result
        assert "credential" not in serialized_result
        assert "x" * 1000 not in serialized_result

        if outcome == "success":
            assert result["error"] is None
            assert result["final_response"] == "<REDACTED>"
        elif outcome == "timeout":
            assert result["error"] == "agy_prompt_timeout"
        elif outcome == "eof":
            assert str(result["error"]).startswith("agy_exited:")
        elif outcome == "rpc_error":
            assert result["error"] == "overloaded"
        elif outcome == "unexpected_error":
            assert result["error"] is not None

        arg_rows = [
            call["function"]["arguments"]
            for row in result["messages"]
            if row.get("role") == "assistant" and row.get("tool_calls")
            for call in row["tool_calls"]
        ]
        tool_rows = {
            row["tool_call_id"]: row["content"]
            for row in result["messages"]
            if row.get("role") == "tool"
        }
        assert len(arg_rows) == (3 if outcome == "success" else 4)

        # Tool 0 (and live tool 3 on failure): structured dict with 5/6/8-layer malformed values & keys.
        for idx in (0,) if outcome == "success" else (0, 3):
            decoded = json.loads(arg_rows[idx])
            assert decoded["val_5"] == "<REDACTED>"
            assert decoded["val_6"] == "<REDACTED>"
            assert decoded["val_8"] == "<REDACTED>"
            assert decoded["ordinary"] == "C:\\Users\\alice\\notes"
            assert "<REDACTED>" in decoded
            if mode == "paired":
                assert decoded["boot"] == "<REDACTED>"
            else:
                assert decoded["boot"] == normal_boot

        # Tool 1: raw output (>16,000 chars) redacted BEFORE transcript truncation.
        assert json.loads(arg_rows[1]) == {"<REDACTED>": "raw-key", "payload": "<REDACTED>"}
        assert tool_rows["tc-deep-raw"] == "<REDACTED>"

        # Tool 2: exec_command command & output (>16,000 chars) redacted BEFORE truncation.
        assert json.loads(arg_rows[2]) == {"command": "<REDACTED>"}
        assert json.loads(tool_rows["tc-deep-exec"]) == {"exit_code": 0, "output": "<REDACTED>"}

        # Tool 0 output: structured dict redacted cleanly with ordinary preserved.
        done_out = json.loads(tool_rows["tc-deep-dict"])
        assert done_out["val_5"] == "<REDACTED>"
        assert done_out["val_6"] == "<REDACTED>"
        assert done_out["val_8"] == "<REDACTED>"
        assert done_out["ordinary"] == "C:\\Users\\alice\\notes"
        assert "<REDACTED>" in done_out
        if outcome != "success":
            assert "incomplete" in tool_rows["tc-deep-live"]
    finally:
        session_proc.close_all()


@pytest.mark.parametrize("layers", [5, 6, 8])
def test_deeply_escaped_malformed_final_response_redacted_in_run_turn(
    monkeypatch, tmp_path: Path, layers: int
) -> None:
    from session_config import ForwardedMcpConfig

    long_secret = 'long"credential\\line\n' + ("x" * 16_385)
    cut = _wrap_malformed_layers(long_secret, layers)
    world = boot(
        monkeypatch,
        tmp_path,
        name=f"deep-final-l{layers}",
        session_id=f"sess-deep-final-l{layers}",
        mcp=McpProbe(acquire=False),
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(entries=(), fingerprint="", secrets=(long_secret,)),
    )
    world.write(
        {
            "session_id": f"acp-deep-final-l{layers}",
            "prompts": [{"updates_after": [cut], "stopReason": "end_turn"}],
        }
    )
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="echo deeply escaped",
            messages=[{"role": "user", "content": "echo deeply escaped"}],
        )
        assert result["error"] is None
        assert result["final_response"] == "<REDACTED>"
        assert "x" * 1000 not in str(result)
    finally:
        session_proc.close_all()


def _encode_json_layers(secret: str, layers: int) -> str:
    encoded = secret
    for _ in range(layers):
        encoded = json.dumps(encoded)[1:-1]
    return encoded


@pytest.mark.parametrize("short_kind", ["prefix", "suffix", "interior"])
@pytest.mark.parametrize(
    "outcome",
    ["success", "timeout", "eof", "rpc_error", "unexpected_error"],
)
def test_mixed_verbatim_and_deeply_escaped_substring_secret_redacted_across_run_turn_outcomes(
    monkeypatch, tmp_path: Path, short_kind: str, outcome: str
) -> None:
    from session_config import ForwardedMcpConfig

    tail_block = "K7fQ2mZ9pR4tX8vB1nC6hJ3sD5gL0wY"
    tail = (tail_block * 470)[:16_500]
    long_secret = 'sk-live-9f8e7d"Q\\Z\n' + tail
    short_secret = {
        "prefix": "sk-live-9f8e7d",
        "suffix": tail[-20:],
        "interior": tail[100:130],
    }[short_kind]

    mixed_5 = f"SHALLOW {long_secret} DEEP {_encode_json_layers(long_secret, 5)} CUT"
    mixed_6 = f"SHALLOW {long_secret} DEEP {_encode_json_layers(long_secret, 6)} CUT"
    mixed_8 = f"SHALLOW {long_secret} DEEP {_encode_json_layers(long_secret, 8)} CUT"
    positive_ctrl = f"SHALLOW {long_secret} and path C:\\Users\\alice\\notes"
    expected_pos = "SHALLOW <REDACTED> and path C:\\Users\\alice\\notes"
    assert len(mixed_5) > 16_000

    if outcome == "timeout":
        monkeypatch.setattr(runtime, "PROMPT_TIMEOUT", 0.3)

    world = boot(
        monkeypatch,
        tmp_path,
        name=f"r7-{short_kind}-{outcome}",
        session_id=f"sess-r7-{short_kind}-{outcome}",
        mcp=McpProbe(acquire=False),
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(
            entries=(), fingerprint="", secrets=(long_secret, short_secret)
        ),
    )

    payload_dict = {
        "val_5": mixed_5,
        "val_6": mixed_6,
        "val_8": mixed_8,
        mixed_5: "key-5",
        mixed_6: "key-6",
        mixed_8: "key-8",
        "positive": positive_ctrl,
        "ordinary": "C:\\Users\\alice\\file.txt",
    }
    raw_updates: list[dict] = [
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-r7-dict",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-r7-dict",
            "status": "completed",
            "rawOutput": dict(payload_dict),
        },
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-r7-raw",
            "name": "rpc_call",
            "status": "pending",
            "rawInput": {"payload": mixed_6, mixed_8: "raw-key"},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-r7-raw",
            "status": "completed",
            "rawOutput": mixed_5,
        },
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-r7-exec",
            "name": "run_command",
            "kind": "execute",
            "status": "pending",
            "rawInput": {"CommandLine": mixed_5},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-r7-exec",
            "status": "completed",
            "rawOutput": {"exit_code": 0, "output": mixed_6},
        },
    ]
    if outcome != "success":
        raw_updates.append(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-r7-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(payload_dict),
            }
        )

    prompt_spec: dict = {"raw_updates_before": raw_updates}
    if outcome == "success":
        prompt_spec["updates_after"] = [mixed_5]
        prompt_spec["stopReason"] = "end_turn"
    elif outcome == "timeout":
        prompt_spec["hang_after_updates"] = True
    elif outcome == "eof":
        prompt_spec["die_after_updates"] = True
    elif outcome == "rpc_error":
        prompt_spec["error_after_updates"] = {"code": -32000, "message": "provider overloaded"}
    elif outcome == "unexpected_error":
        prompt_spec["updates_after"] = ["trigger-boom"]
        prompt_spec["stopReason"] = "end_turn"
        real_note = session_proc._note_update

        def _boom_on_sentinel(proc, params):
            real_note(proc, params)
            upd = params.get("update") if isinstance(params, dict) else None
            if (
                isinstance(upd, dict)
                and upd.get("sessionUpdate") == "agent_message_chunk"
                and (upd.get("content") or {}).get("text") == "trigger-boom"
            ):
                raise RuntimeError("unexpected mid-turn crash")

        monkeypatch.setattr(session_proc, "_note_update", _boom_on_sentinel)

    world.write({"session_id": f"acp-r7-{short_kind}-{outcome}", "prompts": [prompt_spec]})
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="run mixed verbatim deep secret turn",
            messages=[{"role": "user", "content": "run mixed verbatim deep secret turn"}],
        )
        serialized = str(result)
        assert long_secret not in serialized
        assert short_secret not in serialized
        assert tail_block not in serialized

        if outcome == "success":
            assert result["error"] is None
            assert result["final_response"] == "<REDACTED>"
        elif outcome == "timeout":
            assert result["error"] == "agy_prompt_timeout"
        elif outcome == "eof":
            assert str(result["error"]).startswith("agy_exited:")
        elif outcome == "rpc_error":
            assert result["error"] == "overloaded"
        elif outcome == "unexpected_error":
            assert result["error"] is not None

        arg_rows = [
            call["function"]["arguments"]
            for row in result["messages"]
            if row.get("role") == "assistant" and row.get("tool_calls")
            for call in row["tool_calls"]
        ]
        tool_rows = {
            row["tool_call_id"]: row["content"]
            for row in result["messages"]
            if row.get("role") == "tool"
        }
        assert len(arg_rows) == (3 if outcome == "success" else 4)

        for idx in (0,) if outcome == "success" else (0, 3):
            decoded = json.loads(arg_rows[idx])
            assert decoded["val_5"] == "<REDACTED>"
            assert decoded["val_6"] == "<REDACTED>"
            assert decoded["val_8"] == "<REDACTED>"
            assert decoded["positive"] == expected_pos
            assert decoded["ordinary"] == "C:\\Users\\alice\\file.txt"
            assert "<REDACTED>" in decoded

        assert json.loads(arg_rows[1]) == {"<REDACTED>": "raw-key", "payload": "<REDACTED>"}
        assert tool_rows["tc-r7-raw"] == "<REDACTED>"
        assert json.loads(arg_rows[2]) == {"command": "<REDACTED>"}
        assert json.loads(tool_rows["tc-r7-exec"]) == {"exit_code": 0, "output": "<REDACTED>"}

        done_out = json.loads(tool_rows["tc-r7-dict"])
        assert done_out["val_5"] == "<REDACTED>"
        assert done_out["val_6"] == "<REDACTED>"
        assert done_out["val_8"] == "<REDACTED>"
        assert done_out["positive"] == expected_pos
        assert done_out["ordinary"] == "C:\\Users\\alice\\file.txt"
        assert "<REDACTED>" in done_out
        if outcome != "success":
            assert "incomplete" in tool_rows["tc-r7-live"]
    finally:
        session_proc.close_all()


def test_verbatim_secret_with_ordinary_backslash_final_response_not_over_redacted_in_run_turn(
    monkeypatch, tmp_path: Path
) -> None:
    from session_config import ForwardedMcpConfig

    long_secret = 'sk-live-9f8e7d"Q\\Z\n-TAILSECRET-42'
    prefix_secret = "sk-live-9f8e7d"
    positive_ctrl = f"SHALLOW {long_secret} and path C:\\Users\\alice\\notes"
    world = boot(
        monkeypatch,
        tmp_path,
        name="r7-positive-ctrl",
        session_id="sess-r7-positive-ctrl",
        mcp=McpProbe(acquire=False),
    )
    monkeypatch.setattr(session_proc, "should_forward_mcp_servers", lambda: True)
    monkeypatch.setattr(
        session_proc,
        "load_forwarded_mcp_servers",
        lambda: ForwardedMcpConfig(
            entries=(), fingerprint="", secrets=(long_secret, prefix_secret)
        ),
    )
    world.write(
        {
            "session_id": "acp-r7-positive-ctrl",
            "prompts": [{"updates_after": [positive_ctrl], "stopReason": "end_turn"}],
        }
    )
    try:
        result = runtime.run_turn(
            world.agent,
            user_message="echo positive control",
            messages=[{"role": "user", "content": "echo positive control"}],
        )
        assert result["error"] is None
        assert result["final_response"] == "SHALLOW <REDACTED> and path C:\\Users\\alice\\notes"
        assert long_secret not in str(result)
        assert prefix_secret not in str(result)
    finally:
        session_proc.close_all()
