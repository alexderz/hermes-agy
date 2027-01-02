"""First-turn history boundary: multimodal and context-appended user turns.

Real fake-CLI subprocesses (``fakes_proc.boot``), real ``session_proc`` and
``runtime.run_turn``, synthetic multi-login meter/config under a disposable
HERMES_HOME. No real login, credential, provider or network is used.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import runtime
import session_proc
from fakes_proc import Agent, boot

_BINDING_KEY = "hermes_agy_acp"
_ALPHA_PRIOR_USER = "ALPHA_PRIOR_USER_ROW_7f31"
_ALPHA_PRIOR_ASSISTANT = "ALPHA_PRIOR_ASSISTANT_ROW_8a42"
_ALPHA_PRIOR_TOOL = "ALPHA_PRIOR_TOOL_ROW_9b53"
_ALPHA_MARKERS = (_ALPHA_PRIOR_USER, _ALPHA_PRIOR_ASSISTANT, _ALPHA_PRIOR_TOOL)

_MM_IMAGE = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,AAAA"},
}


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
        "alpha": {"label": "Alpha", "priority": 0, "gemini_dir": dirs["alpha"]},
        "beta": {"label": "Beta", "priority": 1, "gemini_dir": dirs["beta"]},
    }
    payload = {"plugins": {"entries": {"hermes-agy": {"accounts": accounts}}}}
    (Path(world.profile_dir) / "config.yaml").write_text(json.dumps(payload), encoding="utf-8")


def _write_meter(world: Any, dirs: dict[str, str]) -> None:
    accounts = {
        "alpha": _acct(
            _root(dirs["alpha"]), priority=0, label="Alpha", models=["gemini-4-neon"]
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


def _fake_config(session_id: str, reply: str = "ok") -> dict[str, Any]:
    capabilities: dict[str, Any] = {
        "_meta": {"antigravity": {"systemPrompt": {"append": True}}}
    }
    return {
        "session_id": session_id,
        "initialize": {"agentInfo": {"version": "1.6.7"}, "agentCapabilities": capabilities},
        "prompts": [{"updates_before": [reply], "stopReason": "end_turn"}],
    }


def _boot_world(monkeypatch, tmp_path: Path, *, name: str) -> tuple[Any, dict[str, str]]:
    world = boot(
        monkeypatch, tmp_path, name=name, session_id="sess-first", model="gemini-4-neon"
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


def _methods(report: dict[str, Any]) -> list[str]:
    return [str(item.get("method") or "") for item in report.get("methods") or []]


def _method_params(report: dict[str, Any], method: str) -> list[dict[str, Any]]:
    return [
        item.get("params") if isinstance(item.get("params"), dict) else {}
        for item in report.get("methods") or []
        if item.get("method") == method
    ]


def _all_method_text(report: dict[str, Any]) -> str:
    return json.dumps(report.get("methods") or [])


def _prompt_text(report: dict[str, Any]) -> str:
    return json.dumps(_method_params(report, "session/prompt"))


def _run(
    world: Any,
    agent: Any,
    messages: list[dict[str, Any]],
    user_message: Any,
    original_user_message: Any,
    notices: list[tuple[str, str]],
) -> dict[str, Any]:
    agent.status_callback = lambda level, message: notices.append((str(level), str(message)))
    return runtime.run_turn(
        agent,
        user_message=user_message,
        original_user_message=original_user_message,
        messages=messages,
    )


def _prior_rows() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": _ALPHA_PRIOR_USER},
        {"role": "assistant", "content": _ALPHA_PRIOR_ASSISTANT},
        {"role": "tool", "content": _ALPHA_PRIOR_TOOL},
    ]


# --- unit-level: normalized current-user row matching -----------------------


def test_prior_transcript_plain_first_turn_is_false() -> None:
    assert (
        runtime._prior_transcript_present(
            [{"role": "user", "content": "hello"}], "hello", "hello"
        )
        is False
    )


def test_prior_transcript_text_with_appended_context_is_false() -> None:
    messages = [{"role": "user", "content": "hello"}]
    effective = "hello\n\nHeld note (Home): context for this turn"
    assert runtime._prior_transcript_present(messages, effective, "hello") is False
    # Original omitted: effective still matches the stored row.
    assert runtime._prior_transcript_present(messages, "hello") is False


def test_prior_transcript_multimodal_first_turn_is_false() -> None:
    content = [{"type": "text", "text": "describe this"}, dict(_MM_IMAGE)]
    messages = [{"role": "user", "content": content}]
    effective = [
        {"type": "text", "text": "describe this"},
        dict(_MM_IMAGE),
        {"type": "text", "text": "Held note (Home): context"},
    ]
    assert runtime._prior_transcript_present(messages, effective, content) is False
    assert runtime._prior_transcript_present(messages, effective, "describe this") is False
    # Image-only multimodal with appended context: original list normalizes to "".
    image_only = [dict(_MM_IMAGE)]
    assert (
        runtime._prior_transcript_present(
            [{"role": "user", "content": image_only}],
            [dict(_MM_IMAGE), {"type": "text", "text": "note"}],
            image_only,
        )
        is False
    )


def test_prior_transcript_never_discards_non_user_or_older_rows() -> None:
    # Older assistant/tool/system rows are prior transcript even when their
    # text equals the current user message.
    assert (
        runtime._prior_transcript_present(
            [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "hello"}],
            "hello",
            "hello",
        )
        is True
    )
    assert (
        runtime._prior_transcript_present(
            [{"role": "tool", "content": "hello"}, {"role": "user", "content": "hello"}],
            "hello",
            "hello",
        )
        is True
    )
    assert (
        runtime._prior_transcript_present(
            [{"role": "system", "content": "hello"}, {"role": "user", "content": "hello"}],
            "hello",
            "hello",
        )
        is True
    )
    # Last row not a user row is never trimmed by text equality.
    for role in ("assistant", "tool", "system"):
        assert (
            runtime._prior_transcript_present([{"role": role, "content": "hello"}], "hello", "hello")
            is True
        )


def test_prior_transcript_genuine_prior_turn_is_true() -> None:
    rows = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new question"},
    ]
    assert runtime._prior_transcript_present(rows, "new question", "new question") is True


# --- real run_turn + fake CLI -----------------------------------------------


def test_unpinned_first_turn_multimodal_keeps_clean_pin_and_later_seed(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="first-mm")
    world.write(_fake_config("acp-first-mm", reply="mm reply"))
    content = [{"type": "text", "text": "describe this"}, dict(_MM_IMAGE)]
    effective = [
        {"type": "text", "text": "describe this"},
        dict(_MM_IMAGE),
        {"type": "text", "text": "Held note (Home): appended context"},
    ]
    notices: list[tuple[str, str]] = []
    result = _run(
        world,
        world.agent,
        [{"role": "user", "content": content}],
        effective,
        content,
        notices,
    )
    report = world.report()
    assert result["completed"] is True
    assert notices == []
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert "describe this" in _prompt_text(report)
    assert "Held note (Home): appended context" in _prompt_text(report)
    binding = _stored(world)
    assert binding["login_id"] == "alpha"
    assert binding["login_root_id"] == _root(dirs["alpha"])
    assert binding.get("login_history_crossed") is not True

    # Later same-account cold start (native thread lost) keeps seeding prior rows.
    session_proc.close_all()
    session_proc.clear_binding(world.agent)
    world.write(_fake_config("acp-first-mm-cold", reply="cold reply"))
    cold_agent = Agent(
        session_id="sess-first",
        platform="cli",
        model="gemini-4-neon",
        store=world.agent.session_db,
    )
    prior = result["messages"] + _prior_rows()
    cold_notices: list[tuple[str, str]] = []
    cold = _run(world, cold_agent, prior, "later question", "later question", cold_notices)
    cold_report = world.report()
    assert cold["completed"] is True
    assert "session/new" in _methods(cold_report)
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert _ALPHA_PRIOR_USER in _prompt_text(cold_report)
    assert _ALPHA_PRIOR_ASSISTANT in _prompt_text(cold_report)
    assert _ALPHA_PRIOR_TOOL in _prompt_text(cold_report)
    assert cold_notices == []


def test_unpinned_first_turn_text_with_appended_context_keeps_clean_pin(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="first-note")
    world.write(_fake_config("acp-first-note", reply="note reply"))
    effective = "hello\n\nHeld note (Home): context for this turn"
    notices: list[tuple[str, str]] = []
    result = _run(
        world,
        world.agent,
        [{"role": "user", "content": "hello"}],
        effective,
        "hello",
        notices,
    )
    report = world.report()
    assert result["completed"] is True
    assert notices == []
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert "Held note (Home): context for this turn" in _prompt_text(report)
    binding = _stored(world)
    assert binding["login_id"] == "alpha"
    assert binding.get("login_history_crossed") is not True


def test_unpinned_real_prior_transcript_still_blocks_and_marks_crossed(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="prior-blocked")
    world.write(_fake_config("acp-prior", reply="prior reply"))
    messages = _prior_rows() + [{"role": "user", "content": "new question"}]
    notices: list[tuple[str, str]] = []
    result = _run(world, world.agent, messages, "new question", "new question", notices)
    report = world.report()
    assert result["completed"] is True
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert notices, "real prior transcript on an unproven identity must surface a notice"
    for marker in _ALPHA_MARKERS:
        assert marker not in _all_method_text(report)
    assert _stored(world).get("login_history_crossed") is True


def test_unpinned_prior_assistant_text_equal_to_user_message_still_blocks(
    monkeypatch, tmp_path: Path
) -> None:
    world, dirs = _boot_world(monkeypatch, tmp_path, name="assistant-equal")
    world.write(_fake_config("acp-equal", reply="ok reply"))
    messages = [
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "hello"},
    ]
    notices: list[tuple[str, str]] = []
    result = _run(world, world.agent, messages, "hello", "hello", notices)
    report = world.report()
    assert result["completed"] is True
    assert _gemini_dir(_argv(world)) == dirs["alpha"]
    assert notices
    # The older assistant row must not be seeded; only the current user text is.
    assert "hello" in _prompt_text(report)
    assert "assistant" not in json.dumps(_method_params(report, "session/prompt"))
    assert _stored(world).get("login_history_crossed") is True
