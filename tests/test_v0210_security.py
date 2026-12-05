"""v0.2.10 regressions for Spike's low security findings."""

from __future__ import annotations

import inspect
import json
import os
import queue

import approval_policy
import runtime
import session_proc
from fakes_proc import Agent, MemoryStore


_OPTIONS = [
    {"optionId": "allow", "kind": "allow_once"},
    {"optionId": "deny", "kind": "reject_once"},
]
_EXACT_SECRET = "opaque-diff-secret-91ab"
_STOP_SECRET = "opaque-stop-secret-91ab"
_LOG_SECRET = "opaque-log-secret-91ab"


class _Live:
    pid = 1

    def poll(self) -> None:
        return None


def _pattern() -> str:
    return "sk-" + ("c" * 20)


def _bearer() -> str:
    return "Authorization: Bearer " + ("b" * 32)


def _decide(monkeypatch, **kwargs):
    captured: dict[str, str] = {}

    def _approve(name: str, description: str, **_ignored) -> dict:
        del name
        captured["description"] = description
        return {"approved": True}

    monkeypatch.setattr(approval_policy, "request_tool_approval", _approve)
    monkeypatch.setattr(approval_policy, "is_approval_bypass_active", lambda: False)
    approval_policy.decide("edit_file", "IGNORE TITLE", _OPTIONS, **kwargs)
    return captured["description"]


def test_matching_diff_path_is_labeled_untrusted_and_kept(monkeypatch) -> None:
    description = _decide(
        monkeypatch,
        raw_input={"path": "src/app.py"},
        content=[{
            "type": "diff",
            "path": "src/app.py",
            "oldText": "a\n",
            "newText": "KEEP_THIS_LINE\n",
        }],
    )
    label_at = description.index("untrusted diff preview:")
    assert description.index('{"path": "src/app.py"}') < label_at
    assert "KEEP_THIS_LINE" in description
    assert "IGNORE TITLE" not in description


def test_mismatched_diff_path_is_omitted(monkeypatch) -> None:
    description = _decide(
        monkeypatch,
        raw_input={"path": "src/app.py", "file_path": "src/app.py"},
        content=[
            {
                "type": "diff",
                "path": "notes/readme.md",
                "oldText": "a\n",
                "newText": "OMIT_THIS_LINE\n",
            },
            {
                "type": "diff",
                "path": "./src/app.py",
                "oldText": "a\n",
                "newText": "KEEP_THIS_LINE\n",
            },
        ],
    )
    assert "OMIT_THIS_LINE" not in description
    assert "notes/readme.md" not in description
    assert "KEEP_THIS_LINE" in description
    assert "untrusted diff preview:" in description


def test_alias_target_matches_exact_spelling_not_basename(monkeypatch) -> None:
    omitted = _decide(
        monkeypatch,
        raw_input={"TargetFile": "src/app.py"},
        content=[{
            "type": "diff",
            "path": "/tmp/other/app.py",
            "oldText": "a\n",
            "newText": "BASENAME_OMIT\n",
        }],
    )
    assert "BASENAME_OMIT" not in omitted
    assert "untrusted diff preview:" not in omitted

    kept = _decide(
        monkeypatch,
        raw_input={"TargetFile": "src/app.py"},
        content=[{
            "type": "diff",
            "path": "./src/app.py",
            "oldText": "a\n",
            "newText": "ALIAS_KEEP\n",
        }],
    )
    assert "ALIAS_KEEP" in kept
    assert "untrusted diff preview:" in kept


def test_diff_preview_still_scrubs_secrets_on_a_matching_path(monkeypatch) -> None:
    pattern = _pattern()
    exact = _EXACT_SECRET
    description = _decide(
        monkeypatch,
        raw_input={"filename": "src/app.py"},
        content=[{
            "type": "diff",
            "path": "src/app.py",
            "oldText": f"a {exact} {pattern}\n",
            "newText": "b\n",
        }],
        extra_secrets=(exact,),
    )
    assert exact not in description
    assert pattern not in description
    assert "untrusted diff preview:" in description
    assert json.loads(description.split("untrusted diff preview:", 1)[0])["filename"] == "src/app.py"


def test_diff_without_a_target_path_is_omitted(monkeypatch) -> None:
    description = _decide(
        monkeypatch,
        raw_input={"action": "list"},
        content=[{
            "type": "diff",
            "path": "anywhere.md",
            "oldText": "a\n",
            "newText": "UNTARGETED_OMIT\n",
        }],
    )
    assert "UNTARGETED_OMIT" not in description
    assert "untrusted diff preview:" not in description
    assert '{"action": "list"}' in description


def test_normal_turn_scrubs_arbitrary_stop_reason() -> None:
    pattern = _pattern()
    exact = _STOP_SECRET
    bearer = _bearer()
    proc = session_proc.Proc(popen=_Live(), client=None, cwd="/tmp", dirs_fingerprint="fp")
    proc.attachment = {"forwarded_secrets": [exact]}
    agent = type("TurnAgent", (), {})()
    raw_stop = f"peer {pattern} {exact} {bearer}"

    turn_queue: queue.Queue = queue.Queue()
    turn_queue.put(("done", {"stopReason": raw_stop}))
    outcome = session_proc._drain_turn(agent, proc, None, turn_queue, 2)  # pyright: ignore[reportArgumentType]
    assert pattern not in outcome["stop_reason"]
    assert exact not in outcome["stop_reason"]
    assert bearer not in outcome["stop_reason"]
    assert outcome["interrupted"] is False

    folded = runtime._success([], outcome, agent, proc=proc)
    assert pattern not in folded["stop_reason"]
    assert exact not in folded["stop_reason"]
    assert bearer not in folded["stop_reason"]

    direct = runtime._success(
        [],
        {
            "final_response": "ok",
            "stop_reason": raw_stop,
            "projected_messages": [{"role": "assistant", "content": "ok"}],
        },
        agent,
        proc=proc,
    )
    assert pattern not in direct["stop_reason"]
    assert exact not in direct["stop_reason"]
    assert bearer not in direct["stop_reason"]
    assert "stop_reason" in direct

    known = runtime._success(
        [],
        {"final_response": "done", "stop_reason": "end_turn", "projected_messages": []},
        agent,
        proc=proc,
    )
    assert known["stop_reason"] == "end_turn"


def test_scrub_log_text_redacts_pattern_and_exact_secrets() -> None:
    pattern = _pattern()
    exact = _LOG_SECRET
    bearer = _bearer()
    cleaned = session_proc._scrub_log_text(
        f"child failed {pattern} {exact} {bearer}",
        (exact,),
    )
    assert pattern not in cleaned
    assert exact not in cleaned
    assert bearer not in cleaned
    pattern_only = session_proc._scrub_log_text(f"err {pattern} {bearer}", ())
    assert pattern not in pattern_only
    assert bearer not in pattern_only


def test_read_named_binding_enforces_caller_session() -> None:
    binding_a = {"session_id": "acp-a", "cwd": "/work"}
    binding_b = {"session_id": "acp-b", "cwd": "/other"}
    store = MemoryStore()
    store.patch_model_config("A", {"hermes_agy_acp": binding_a})
    store.patch_model_config("B", {"hermes_agy_acp": binding_b})
    agent = Agent(session_id="A", store=store)

    assert session_proc._read_named_binding("B", persistence=store, agent=agent) is None

    matched = session_proc._read_named_binding("A", persistence=store, agent=agent)
    assert matched is not None
    assert matched["session_id"] == "acp-a"

    cold = session_proc._read_named_binding("B", persistence=store, agent=None)
    assert cold is not None
    assert cold["session_id"] == "acp-b"

    persistence = MemoryStore()
    persistence.patch_model_config("A", {"hermes_agy_acp": binding_a})
    empty_agent = Agent(session_id="A", store=MemoryStore())
    fallthrough = session_proc._read_named_binding("A", persistence=persistence, agent=empty_agent)
    assert fallthrough is not None
    assert fallthrough["cwd"] == "/work"


_MISSING = object()


def _marked(monkeypatch, raw_input, marker, *, diff_path=_MISSING, session_cwd=None):
    block = {"type": "diff", "oldText": "a\n", "newText": marker + "\n"}
    if diff_path is not _MISSING:
        block["path"] = diff_path
    return _decide(
        monkeypatch,
        raw_input=raw_input,
        content=[block],
        session_cwd=session_cwd,
    )


def _assert_omitted(description: str, marker: str) -> None:
    assert marker not in description
    assert "untrusted diff preview:" not in description


def test_same_basename_in_different_directories_is_omitted(monkeypatch) -> None:
    description = _marked(
        monkeypatch,
        {"path": "/etc/service/config.json"},
        "BASENAME_DIR_OMIT",
        diff_path="/home/user/demo/config.json",
        session_cwd="/home/user/demo",
    )
    _assert_omitted(description, "BASENAME_DIR_OMIT")


def test_relative_and_absolute_different_files_under_session_cwd_are_omitted(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    description = _marked(
        monkeypatch,
        {"path": "config.json"},
        "PROCESS_CWD_OMIT",
        diff_path=str(tmp_path / "config.json"),
        session_cwd="/work/demo",
    )
    _assert_omitted(description, "PROCESS_CWD_OMIT")
    other = _marked(
        monkeypatch,
        {"path": "/etc/service/config.json"},
        "OTHER_DIR_OMIT",
        diff_path="config.json",
        session_cwd="/home/user/demo",
    )
    _assert_omitted(other, "OTHER_DIR_OMIT")


def test_relative_and_absolute_same_file_under_session_cwd_is_included(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    description = _marked(
        monkeypatch,
        {"path": "config.json"},
        "SAME_FILE_KEEP",
        diff_path="/work/demo/config.json",
        session_cwd="/work/demo",
    )
    assert "SAME_FILE_KEEP" in description
    assert "untrusted diff preview:" in description
    reverse = _marked(
        monkeypatch,
        {"path": "/work/demo/config.json"},
        "REVERSE_KEEP",
        diff_path="./config.json",
        session_cwd="/work/demo/",
    )
    assert "REVERSE_KEEP" in reverse


def test_relative_versus_absolute_without_session_cwd_is_omitted(monkeypatch) -> None:
    description = _marked(
        monkeypatch,
        {"path": "/work/demo/config.json"},
        "NO_CWD_OMIT",
        diff_path="config.json",
    )
    _assert_omitted(description, "NO_CWD_OMIT")
    relative_cwd = _marked(
        monkeypatch,
        {"path": "config.json"},
        "REL_CWD_OMIT",
        diff_path="/work/config.json",
        session_cwd="work",
    )
    _assert_omitted(relative_cwd, "REL_CWD_OMIT")


def test_traversal_segments_are_omitted(monkeypatch) -> None:
    assert os.path.normpath("/work/link/../config.json") == "/work/config.json"
    assert approval_policy._clean_exact_path("/work/link/../config.json") is None
    assert approval_policy._clean_exact_path("foo\\..\\config.json") is None
    linked = _marked(
        monkeypatch,
        {"path": "/work/link/../config.json"},
        "LINK_DOTDOT_OMIT",
        diff_path="/work/config.json",
        session_cwd="/work",
    )
    _assert_omitted(linked, "LINK_DOTDOT_OMIT")
    relative = _marked(
        monkeypatch,
        {"path": "config.json"},
        "REL_DOTDOT_OMIT",
        diff_path="../config.json",
        session_cwd="/work",
    )
    _assert_omitted(relative, "REL_DOTDOT_OMIT")
    same_spelling = _marked(
        monkeypatch,
        {"path": "../config.json"},
        "SAME_TRAVERSAL_OMIT",
        diff_path="../config.json",
        session_cwd="/work",
    )
    _assert_omitted(same_spelling, "SAME_TRAVERSAL_OMIT")


def test_diff_path_matches_never_consults_process_cwd(monkeypatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("process cwd consulted")

    monkeypatch.setattr(approval_policy.os.path, "abspath", _boom)
    monkeypatch.setattr(approval_policy.os.path, "normpath", _boom)
    monkeypatch.setattr(approval_policy.os.path, "realpath", _boom)
    monkeypatch.setattr(approval_policy.os, "getcwd", _boom)
    assert approval_policy._diff_path_matches(
        "config.json",
        ("/work/demo/config.json",),
        session_cwd="/work/demo",
    ) is True
    assert approval_policy._diff_path_matches(
        "/etc/service/config.json",
        ("/home/user/demo/config.json",),
        session_cwd="/home/user/demo",
    ) is False
    assert approval_policy._clean_exact_path("./src//app.py") == (False, "src/app.py")
    assert approval_policy._clean_exact_path("/work/./config.json") == (True, "/work/config.json")


def test_unrecognized_targets_omit_preview(monkeypatch) -> None:
    cases = (
        {"operation": "update"},
        {"path": ""},
        {"path": "   "},
        {"destination": "/etc/service/config.json"},
        {"path": {"nested": "/etc/service/config.json"}},
        {"path": 12},
        {"path": ["/etc/service/config.json"]},
    )
    for raw in cases:
        description = _marked(
            monkeypatch,
            raw,
            "BAD_TARGET_OMIT",
            diff_path="/home/user/demo/readme.txt",
        )
        _assert_omitted(description, "BAD_TARGET_OMIT")


def test_missing_diff_path_is_omitted(monkeypatch) -> None:
    missing = _marked(
        monkeypatch,
        {"path": "/etc/service/config.json"},
        "MISSING_PATH_OMIT",
    )
    _assert_omitted(missing, "MISSING_PATH_OMIT")
    blank = _marked(
        monkeypatch,
        {"path": "/etc/service/config.json"},
        "BLANK_PATH_OMIT",
        diff_path="   ",
    )
    _assert_omitted(blank, "BLANK_PATH_OMIT")
    wrong_type = _decide(
        monkeypatch,
        raw_input={"path": "/etc/service/config.json"},
        content=[{
            "type": "diff",
            "path": 4,
            "oldText": "a\n",
            "newText": "INT_PATH_OMIT\n",
        }],
    )
    _assert_omitted(wrong_type, "INT_PATH_OMIT")


def test_redundant_slash_spelling_still_matches(monkeypatch) -> None:
    description = _marked(
        monkeypatch,
        {"path": "src/app.py"},
        "SLASH_KEEP",
        diff_path="src//./app.py",
    )
    assert "SLASH_KEEP" in description


def test_read_named_binding_does_not_trim_session_ids() -> None:
    exact = {"session_id": "acp-exact", "cwd": "/work"}
    padded = {"session_id": "acp-padded", "cwd": "/other"}
    store = MemoryStore()
    store.patch_model_config("A", {"hermes_agy_acp": exact})
    store.patch_model_config("A ", {"hermes_agy_acp": padded})
    agent = Agent(session_id="A", store=store)

    assert session_proc._read_named_binding("A ", persistence=store, agent=agent) is None
    matched = session_proc._read_named_binding("A", persistence=store, agent=agent)
    assert matched is not None
    assert matched["session_id"] == "acp-exact"

    padded_agent = Agent(session_id="A ", store=store)
    assert session_proc._read_named_binding("A", persistence=store, agent=padded_agent) is None

    only_padded = MemoryStore()
    only_padded.patch_model_config("A ", {"hermes_agy_acp": padded})
    assert session_proc._read_named_binding("A ", persistence=only_padded, agent=agent) is None
    cold = session_proc._read_named_binding("A ", persistence=only_padded, agent=None)
    assert cold is not None
    assert cold["session_id"] == "acp-padded"


def test_handle_permission_forwards_session_cwd(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _capture(*_args, **kwargs):
        captured["session_cwd"] = kwargs.get("session_cwd")
        return {"outcome": {"outcome": "cancelled"}}

    monkeypatch.setattr(session_proc, "decide", _capture)
    monkeypatch.setattr(session_proc, "_send_permission_result_bounded", lambda *_a, **_k: None)
    session_proc._handle_permission(  # pyright: ignore[reportArgumentType]
        None,
        7,
        {"toolCall": {"name": "edit_file", "rawInput": {"path": "a.py"}}, "options": []},
        session_cwd="/work/demo",
    )
    assert captured["session_cwd"] == "/work/demo"


def test_drain_turn_passes_proc_cwd_to_permission_handler() -> None:
    source = inspect.getsource(session_proc._drain_turn)
    assert '"session_cwd": proc.cwd' in source


def test_whitespace_padded_paths_are_rejected_in_both_directions(monkeypatch) -> None:
    # Trailing space on target vs clean diff
    trailing_target = _marked(
        monkeypatch,
        {"path": "/workspace/config.json "},
        "TRAILING_TARGET_OMIT",
        diff_path="/workspace/config.json",
        session_cwd="/workspace",
    )
    _assert_omitted(trailing_target, "TRAILING_TARGET_OMIT")

    # Clean target vs trailing space on diff
    trailing_diff = _marked(
        monkeypatch,
        {"path": "/workspace/config.json"},
        "TRAILING_DIFF_OMIT",
        diff_path="/workspace/config.json ",
        session_cwd="/workspace",
    )
    _assert_omitted(trailing_diff, "TRAILING_DIFF_OMIT")

    # Leading space cannot turn a relative filename into an absolute path
    leading_rel_to_abs = _marked(
        monkeypatch,
        {"path": " /workspace/config.json"},
        "LEADING_TARGET_OMIT",
        diff_path="/workspace/config.json",
        session_cwd="/workspace",
    )
    _assert_omitted(leading_rel_to_abs, "LEADING_TARGET_OMIT")

    leading_diff_to_abs = _marked(
        monkeypatch,
        {"path": "/workspace/config.json"},
        "LEADING_DIFF_OMIT",
        diff_path=" /workspace/config.json",
        session_cwd="/workspace",
    )
    _assert_omitted(leading_diff_to_abs, "LEADING_DIFF_OMIT")

    # Identical whitespace-padded paths are also conservatively omitted
    both_padded = _marked(
        monkeypatch,
        {"path": "/workspace/config.json "},
        "BOTH_PADDED_OMIT",
        diff_path="/workspace/config.json ",
        session_cwd="/workspace",
    )
    _assert_omitted(both_padded, "BOTH_PADDED_OMIT")

    # Legitimate exact match without trimming still renders
    legit = _marked(
        monkeypatch,
        {"path": "/workspace/config.json"},
        "EXACT_CLEAN_KEEP",
        diff_path="/workspace/config.json",
        session_cwd="/workspace",
    )
    assert "EXACT_CLEAN_KEEP" in legit
    assert "untrusted diff preview:" in legit
