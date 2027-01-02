"""Cold login-root isolation: no prior-transcript reseeding across accounts.

Real fake-CLI subprocesses (``fakes_proc.boot``), real ``session_proc`` and
``runtime.run_turn``, synthetic meter/config under a disposable HERMES_HOME.
No real login, credential, provider or network is used.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import approval_policy
import runtime
import session_proc
from fakes_proc import Agent, MemoryStore, boot

_BINDING_KEY = "hermes_agy_acp"

_ALPHA_USER = "ALPHA_PRIVATE_USER_CANARY_7f31"
_ALPHA_ASSISTANT = "ALPHA_PRIVATE_ASSISTANT_CANARY_8a42"
_ALPHA_TOOL = "ALPHA_PRIVATE_TOOL_CANARY_9b53"
_ALPHA_MARKERS = (_ALPHA_USER, _ALPHA_ASSISTANT, _ALPHA_TOOL)
_BETA_REPLY = "BETA_PRIVATE_REPLY_CANARY_6c24"
_BETA_MARKERS = (_BETA_REPLY,)
_UNKNOWN_PRIOR = "UNKNOWN_PRIOR_PRIVATE_CANARY_5d15"


@pytest.fixture(autouse=True)
def _reap() -> Any:
    yield
    session_proc.close_all()


def _root(path: str | Path) -> str:
    return hashlib.sha256(os.path.realpath(str(path)).encode("utf-8")).hexdigest()


def _now_iso(offset: int = -30) -> str:
    return (datetime.now(UTC) + timedelta(seconds=offset)).isoformat()


def _pool() -> dict[str, Any]:
    return {
        "health": "ok",
        "eligible": True,
        "weekly_left": 80.0,
        "short_left": 70.0,
        "weekly_reset_at": None,
        "short_reset_at": None,
        "pace": 10.0,
    }


def _acct(root_id: str, *, priority: int, label: str, models: list[str]) -> dict[str, Any]:
    return {
        "label": label,
        "priority": priority,
        "root_id": root_id,
        "status": "ok",
        "observed_at": _now_iso(),
        "models": list(models),
        "pools": {"agy-gemini": _pool(), "agy-3p": _pool()},
    }


def _account_dirs(world: Any, *names: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        directory = world.root / f"gemini-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        out[name] = str(directory)
    return out


def _configure_accounts(world: Any, dirs: dict[str, str]) -> None:
    accounts = {
        "alpha": {
            "label": "Alpha",
            "priority": 0,
            "gemini_dir": dirs["alpha"],
        },
        "beta": {
            "label": "Beta",
            "priority": 1,
            "gemini_dir": dirs["beta"],
        },
    }
    payload = {"plugins": {"entries": {"hermes-agy": {"accounts": accounts}}}}
    (Path(world.profile_dir) / "config.yaml").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _write_meter(world: Any, dirs: dict[str, str]) -> None:
    accounts = {
        "alpha": _acct(
            _root(dirs["alpha"]),
            priority=0,
            label="Alpha",
            models=["gemini-4-neon"],
        ),
        "beta": _acct(
            _root(dirs["beta"]),
            priority=1,
            label="Beta",
            models=["gemini-4-neon", "claude-opus-5-5"],
        ),
    }
    path = Path(world.profile_dir) / "plugin-data" / "model-routing" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": accounts}}),
        encoding="utf-8",
    )


def _fake_config(
    *,
    session_id: str,
    reply: str = "ok",
    error: dict[str, Any] | None = None,
    fork: bool = False,
    current_model_id: str = "",
) -> dict[str, Any]:
    capabilities: dict[str, Any] = {
        "_meta": {"antigravity": {"systemPrompt": {"append": True}}}
    }
    if fork:
        capabilities["sessionCapabilities"] = {"fork": {}}
    prompt: dict[str, Any] = {"updates_before": [reply], "stopReason": "end_turn"}
    if error is not None:
        prompt = {"error": error}
    config: dict[str, Any] = {
        "session_id": session_id,
        "initialize": {"agentInfo": {"version": "1.6.7"}, "agentCapabilities": capabilities},
        "prompts": [prompt],
    }
    if current_model_id:
        config["current_model_id"] = current_model_id
    return config


def _boot_world(monkeypatch, tmp_path: Path, *, name: str, model: str = "gemini-4-neon") -> tuple[Any, dict[str, str]]:
    world = boot(
        monkeypatch,
        tmp_path,
        name=name,
        session_id="sess-cold",
        model=model,
    )
    dirs = _account_dirs(world, "alpha", "beta")
    _configure_accounts(world, dirs)
    _write_meter(world, dirs)
    return world, dirs


def _stored(world: Any, session_id: str | None = None) -> dict[str, Any]:
    sid = world.agent.session_id if session_id is None else session_id
    value = world.agent.session_db.values.get((sid, _BINDING_KEY))
    assert isinstance(value, dict), value
    return value


def _argv(world: Any) -> list[str]:
    return list(world.report().get("argv") or [])


def _gemini_dir(argv: list[str]) -> str | None:
    for index, part in enumerate(argv):
        if part == "--gemini-dir":
            return argv[index + 1] if index + 1 < len(argv) else ""
    return None


def _method_params(report: dict[str, Any], method: str) -> list[dict[str, Any]]:
    return [
        item.get("params") if isinstance(item.get("params"), dict) else {}
        for item in report.get("methods") or []
        if item.get("method") == method
    ]


def _methods(report: dict[str, Any]) -> list[str]:
    return [str(item.get("method") or "") for item in report.get("methods") or []]


def _all_method_text(report: dict[str, Any]) -> str:
    return json.dumps(report.get("methods") or [])


def _prompt_text(report: dict[str, Any]) -> str:
    return json.dumps(_method_params(report, "session/prompt"))


def _system_context_text(report: dict[str, Any]) -> str:
    methods = ("session/new", "session/resume", "session/load", "session/fork")
    return json.dumps([m for m in report.get("methods") or [] if m.get("method") in methods])


def _run(
    world: Any,
    agent: Any,
    messages: list[dict[str, Any]],
    user_message: str,
    notices: list[tuple[str, str]],
) -> dict[str, Any]:
    agent.status_callback = lambda level, message: notices.append((str(level), str(message)))
    return runtime.run_turn(
        agent,
        user_message=user_message,
        original_user_message=user_message,
        messages=messages,
    )


def _prior_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": _ALPHA_USER},
        {"role": "assistant", "content": _ALPHA_ASSISTANT},
        {"role": "tool", "content": _ALPHA_TOOL},
    ]


def _switch_a_to_b(world: Any, dirs: dict[str, str]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    world.write(_fake_config(session_id="acp-alpha-1", reply="alpha reply"))
    notices: list[tuple[str, str]] = []
    result1 = _run(world, world.agent, [], "hello alpha", notices)
    assert result1["completed"] is True
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    binding1 = _stored(world)
    assert binding1["login_id"] == "alpha"
    assert binding1["login_root_id"] == _root(dirs["alpha"])
    assert binding1["session_id"] == "acp-alpha-1"

    world.agent.model = "claude-opus-5-5"
    world.write(_fake_config(session_id="acp-beta-1", reply=_BETA_REPLY))
    notices.clear()
    prior_messages = result1["messages"] + _prior_messages()
    result2 = _run(world, world.agent, prior_messages, "switch to beta", notices)
    return result2, notices


# ---------------------------------------------------------------------------
# 1. Real cold change: no prior account transcript crosses the root boundary
# ---------------------------------------------------------------------------


def test_real_cold_change_blocks_prior_transcript_and_surfaces_account_change(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="cold-change")
    result2, notices = _switch_a_to_b(world, dirs)
    report = world.report()

    assert result2["completed"] is True
    assert _gemini_dir(_argv(world)) == dirs["beta"]
    assert "session/new" in _methods(report)
    assert "session/resume" not in _methods(report)
    assert "session/load" not in _methods(report)
    assert _ALPHA_USER not in _prompt_text(report)
    assert "switch to beta" in _prompt_text(report)
    for marker in _ALPHA_MARKERS:
        assert marker not in _all_method_text(report)
        assert marker not in _system_context_text(report)
    assert "acp-alpha-1" not in json.dumps(_method_params(report, "session/new"))
    assert "acp-alpha-1" not in _prompt_text(report)
    assert len(_method_params(report, "session/prompt")) == 1
    assert sum(1 for row in result2["messages"] if row.get("content") == _BETA_REPLY) == 1

    assert notices, "cold account change must be visible, not silent"
    notice_text = " ".join(message for _, message in notices)
    assert ("account" in notice_text.lower() or "login" in notice_text.lower())
    assert "cold" in notice_text.lower() or "prior" in notice_text.lower()
    assert dirs["alpha"] not in notice_text and dirs["beta"] not in notice_text
    assert _root(dirs["alpha"]) not in notice_text and _root(dirs["beta"]) not in notice_text

    binding = _stored(world)
    assert binding["login_id"] == "beta"
    assert binding["login_root_id"] == _root(dirs["beta"])
    assert "acp-alpha-1" not in json.dumps(binding)


# ---------------------------------------------------------------------------
# 2. Resumed new root after restart vs cold restart on a crossed session
# ---------------------------------------------------------------------------


def _restart(world: Any, *, session_id: str, model: str, store: Any) -> Agent:
    session_proc.close_all()
    agent = Agent(session_id=session_id, platform="cli", model=model, store=store)
    return agent


def test_restart_resumes_new_root_without_refalse_alert_or_reseed(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="restart-resume")
    result2, _ = _switch_a_to_b(world, dirs)
    store = world.agent.session_db
    agent = _restart(world, session_id="sess-cold", model="claude-opus-5-5", store=store)
    world.write(_fake_config(session_id="unused", reply="beta resumed"))
    notices: list[tuple[str, str]] = []
    result3 = _run(world, agent, result2["messages"], "after restart", notices)
    report = world.report()

    assert result3["completed"] is True
    assert "session/resume" in _methods(report) or "session/load" in _methods(report)
    assert "session/new" not in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["beta"]
    assert "after restart" in _prompt_text(report)
    for marker in _ALPHA_MARKERS:
        assert marker not in _all_method_text(report)
    assert notices == []
    binding = _stored(world)
    assert binding["login_id"] == "beta"
    assert binding["login_root_id"] == _root(dirs["beta"])


def test_restart_cold_new_session_on_new_root_still_blocks_crossed_history(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="restart-cold")
    result2, _ = _switch_a_to_b(world, dirs)
    # Simulate a failed native resume after restart: both resume and load fail,
    # so the binding loses its ACP id (pin survives) and a new ACP session opens.
    store = world.agent.session_db
    agent = _restart(world, session_id="sess-cold", model="claude-opus-5-5", store=store)
    world.write(
        {
            **_fake_config(session_id="acp-beta-restart", reply="beta cold"),
            "errors": {
                "session/resume": {"code": -32601, "message": "missing"},
                "session/load": {"code": -32601, "message": "missing"},
            },
        }
    )
    notices: list[tuple[str, str]] = []
    result3 = _run(world, agent, result2["messages"], "cold after restart", notices)
    report = world.report()

    assert result3["completed"] is True
    assert "session/new" in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["beta"]
    for marker in _ALPHA_MARKERS + _BETA_MARKERS:
        assert marker not in _all_method_text(report)
        assert marker not in _system_context_text(report)
    assert "cold after restart" in _prompt_text(report)
    assert len(_method_params(report, "session/prompt")) == 1
    assert notices, "dropped prior transcript on a crossed session must be visible"
    notice_text = " ".join(message for _, message in notices)
    assert "transcript" in notice_text.lower() or "history" in notice_text.lower()
    assert dirs["alpha"] not in notice_text and dirs["beta"] not in notice_text
    binding = _stored(world)
    assert binding["login_id"] == "beta"
    assert binding["login_root_id"] == _root(dirs["beta"])


# ---------------------------------------------------------------------------
# 3. Same-root ordinary cold branch (and ordinary same-root cold start)
# ---------------------------------------------------------------------------


def test_same_root_ordinary_cold_branch_keeps_same_account_seed(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="same-root-branch")
    world.write(_fake_config(session_id="acp-parent", reply="parent reply"))
    notices: list[tuple[str, str]] = []
    parent = _run(world, world.agent, [], "parent turn", notices)
    assert parent["completed"] is True
    assert _stored(world)["login_id"] == "alpha"
    copied = parent["messages"] + _prior_messages()

    child_sid = "sess-branch-1"
    child_store = MemoryStore()
    child_store.values[(child_sid, _BINDING_KEY)] = {
        "login_id": "alpha",
        "login_root_id": _root(dirs["alpha"]),
        "login_model": "gemini-4-neon",
    }
    child = Agent(session_id=child_sid, platform="cli", model="gemini-4-neon", store=child_store)
    world.write(_fake_config(session_id="acp-branch", reply="branch reply"))
    child_notices: list[tuple[str, str]] = []
    branched = _run(world, child, copied, "branch question", child_notices)
    report = world.report()

    assert branched["completed"] is True
    assert "session/new" in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert _ALPHA_USER in _prompt_text(report)
    assert _ALPHA_ASSISTANT in _prompt_text(report)
    assert _ALPHA_TOOL in _prompt_text(report)
    assert "branch question" in _prompt_text(report)
    assert child_notices == []
    assert child_store.values[(child_sid, _BINDING_KEY)]["login_id"] == "alpha"

    # Ordinary same-root cold start on the parent session itself (lost native
    # thread but same login root) also keeps the same-account seed canary.
    session_proc.close_all()
    session_proc.clear_binding(world.agent)
    world.write(_fake_config(session_id="acp-parent-cold", reply="parent cold"))
    cold_notices: list[tuple[str, str]] = []
    cold_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    cold = _run(world, cold_agent, copied, "cold same root", cold_notices)
    cold_report = world.report()
    assert cold["completed"] is True
    assert "session/new" in _methods(cold_report)
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert _ALPHA_USER in _prompt_text(cold_report)
    assert cold_notices == []


# ---------------------------------------------------------------------------
# 4. Return to the previous login root is still cold, never a same-root resume
# ---------------------------------------------------------------------------


def test_return_to_previous_root_blocks_crossed_history_and_old_thread(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="return-root")
    result2, _ = _switch_a_to_b(world, dirs)
    world.agent.model = "gemini-4-neon"
    world.write(_fake_config(session_id="acp-alpha-2", reply="alpha again"))
    notices: list[tuple[str, str]] = []
    result3 = _run(world, world.agent, result2["messages"], "back to alpha", notices)
    report = world.report()

    assert result3["completed"] is True
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert "session/new" in _methods(report)
    assert "session/resume" not in _methods(report)
    assert "session/load" not in _methods(report)
    assert "acp-alpha-1" not in json.dumps(_method_params(report, "session/new"))
    assert "back to alpha" in _prompt_text(report)
    for marker in _ALPHA_MARKERS + _BETA_MARKERS:
        assert marker not in _all_method_text(report)
        assert marker not in _system_context_text(report)
    assert len(_method_params(report, "session/prompt")) == 1
    assert notices
    notice_text = " ".join(message for _, message in notices)
    assert "account" in notice_text.lower() or "login" in notice_text.lower()
    binding = _stored(world)
    assert binding["login_id"] == "alpha"
    assert binding["login_root_id"] == _root(dirs["alpha"])
    assert "acp-beta-1" not in json.dumps(binding)


# ---------------------------------------------------------------------------
# 5. Detached background review stays on the parent identity and is isolated
# ---------------------------------------------------------------------------


def _make_review_agent(parent: Agent, *, tools: frozenset[str]) -> Agent:
    review = Agent(
        session_id=parent.session_id,
        platform=parent.platform,
        model=parent.model,
        store=MemoryStore(),
    )
    review._persist_disabled = True
    review._session_db = None
    review.session_db = None
    review.persistence = None
    review.skip_background_review = True
    review._memory_write_origin = "background_review"
    review._memory_write_context = "background_review"
    review._turn_origin = "background_review"
    review._delegated_review_parent = parent
    review._delegated_review_tools = tools
    return review


def test_detached_review_uses_parent_root_without_seeding_or_notice(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: True)
    world, dirs = _boot_world(
        monkeypatch, tmp_path, name="review-isolation", model="gemini-4-neon-high"
    )
    world.write(
        _fake_config(
            session_id="acp-parent-1",
            reply="parent-reply",
            fork=True,
            current_model_id="gemini-4-neon-high",
        )
    )
    notices: list[tuple[str, str]] = []
    parent = _run(
        world,
        world.agent,
        [{"role": "user", "content": _ALPHA_USER}, {"role": "assistant", "content": _ALPHA_ASSISTANT}],
        "hello parent",
        notices,
    )
    assert parent["completed"] is True
    stored_before = dict(world.agent.session_db.values)

    review_config = _fake_config(
        session_id="acp-parent-1",
        reply="review-done",
        fork=True,
        current_model_id="gemini-4-neon-high",
    )
    review_config["fork_session_id"] = "acp-review-fork-1"
    world.write(review_config)
    review = _make_review_agent(world.agent, tools=frozenset({"skill_view", "skills_list"}))
    review_notices: list[tuple[str, str]] = []
    review_result = _run(
        world,
        review,
        [
            {"role": "user", "content": "OLD_PARENT_PRIVATE_SHOULD_NOT_BE_SEEDED"},
            {"role": "assistant", "content": "parent-reply"},
        ],
        "review only this prompt",
        review_notices,
    )
    report = world.report()

    assert review_result["completed"] is True
    assert review_result["final_response"] == "review-done"
    assert "session/fork" in _methods(report)
    assert "session/new" not in _methods(report)
    assert "session/resume" not in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert "review only this prompt" in _prompt_text(report)
    assert "OLD_PARENT_PRIVATE_SHOULD_NOT_BE_SEEDED" not in _all_method_text(report)
    assert _ALPHA_USER not in _all_method_text(report)
    assert review_notices == []
    assert dict(world.agent.session_db.values) == stored_before
    assert review.session_db is None


# ---------------------------------------------------------------------------
# 6. Fail closed when the identity boundary cannot be guaranteed
# ---------------------------------------------------------------------------


def test_unknown_prior_identity_fails_closed_and_marks_session(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="unknown-identity")
    world.write(_fake_config(session_id="acp-alpha-fresh", reply="first reply"))
    notices: list[tuple[str, str]] = []
    prior = [
        {"role": "user", "content": _UNKNOWN_PRIOR},
        {"role": "assistant", "content": "old assistant"},
    ]
    result = _run(world, world.agent, prior, "new question", notices)
    report = world.report()

    assert result["completed"] is True
    assert "session/new" in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert _UNKNOWN_PRIOR not in _all_method_text(report)
    assert _UNKNOWN_PRIOR not in _system_context_text(report)
    assert "new question" in _prompt_text(report)
    assert notices, "unproven same-account boundary must surface a cold-start notice"
    notice_text = " ".join(message for _, message in notices)
    assert "transcript" in notice_text.lower() or "history" in notice_text.lower()
    binding = _stored(world)
    assert binding.get("login_history_crossed") is True

    # A later cold start on the same root must stay blocked.
    session_proc.close_all()
    session_proc.clear_binding(world.agent)
    cold_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    world.write(_fake_config(session_id="acp-alpha-cold2", reply="second reply"))
    cold_notices: list[tuple[str, str]] = []
    cold = _run(world, cold_agent, result["messages"], "later question", cold_notices)
    cold_report = world.report()
    assert cold["completed"] is True
    assert "session/new" in _methods(cold_report)
    assert _UNKNOWN_PRIOR not in _all_method_text(cold_report)
    assert "later question" in _prompt_text(cold_report)
    assert _stored(world).get("login_history_crossed") is True


# ---------------------------------------------------------------------------
# 7. Failed switch turn keeps the account change and the crossed boundary
# ---------------------------------------------------------------------------


def test_failed_switch_keeps_crossed_marker_for_next_cold_turn(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="failed-switch")
    world.write(_fake_config(session_id="acp-alpha-1", reply="alpha reply"))
    notices: list[tuple[str, str]] = []
    first = _run(world, world.agent, [], "hello alpha", notices)
    assert first["completed"] is True
    assert _stored(world)["login_id"] == "alpha"

    world.agent.model = "claude-opus-5-5"
    world.write(
        _fake_config(
            session_id="acp-beta-fail",
            error={"code": -32603, "message": "boom"},
        )
    )
    notices.clear()
    prior_messages = first["messages"] + _prior_messages()
    failed = _run(world, world.agent, prior_messages, "switch now", notices)
    assert failed["completed"] is False
    assert notices, "account change must be surfaced even when the turn fails"
    binding = _stored(world)
    assert binding["login_id"] == "beta"
    assert binding["login_root_id"] == _root(dirs["beta"])
    assert binding.get("login_history_crossed") is True

    session_proc.close_all()
    session_proc.clear_binding(world.agent)
    world.write(_fake_config(session_id="acp-beta-cold", reply="beta after fail"))
    cold_agent = Agent(
        session_id="sess-cold",
        platform="cli",
        model="claude-opus-5-5",
        store=world.agent.session_db,
    )
    cold_notices: list[tuple[str, str]] = []
    cold = _run(world, cold_agent, prior_messages, "after failure", cold_notices)
    report = world.report()
    assert cold["completed"] is True
    assert "session/new" in _methods(report)
    assert _gemini_dir(_argv(world)) == dirs["beta"]
    for marker in _ALPHA_MARKERS:
        assert marker not in _all_method_text(report)
        assert marker not in _system_context_text(report)
    assert len(_method_params(report, "session/prompt")) == 1
