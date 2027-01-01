"""ACP ``session/update`` projection: streaming, tool-card dedup, and transcript rows."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

import event_projector
from event_projector import (
    TERMINAL_TOOL_STATUSES,
    AcpTurnProjector,
    TurnProjection,
    extract_tool_output,
    normalize_tool_args,
    normalize_tool_name,
    redact_display_args,
    tool_preview,
    touch_activity,
)

_SECRET_ENV = "token=abc123def456ghi"


class RecordingAgent:
    """Duck-typed stand-in for the agent surface the projector touches."""

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.deltas: list[str] = []
        self.reasoning_deltas: list[str] = []
        self.progress: list[tuple] = []
        self.starts: list[tuple] = []
        self.completions: list[tuple] = []
        self.interim: list[dict] = []
        self.show_commentary = True
        # Mirrors Hermes: the delivered-text record accumulates exactly what the stream
        # callbacks were handed and is cleared per interim flush and at turn end.
        self._current_streamed_assistant_text = ""
        self.record_streamed_deltas = True

    def _touch_activity(self, label: str) -> None:
        self.labels.append(label)

    def _fire_stream_delta(self, text: str) -> None:
        self.deltas.append(text)
        if self.record_streamed_deltas:
            self._current_streamed_assistant_text += text

    def _fire_reasoning_delta(self, text: str) -> None:
        self.reasoning_deltas.append(text)

    def tool_progress_callback(self, kind, name, preview, display_args, **kwargs) -> None:
        self.progress.append((kind, name, preview, display_args, kwargs))

    def tool_start_callback(self, call_id, name, display_args) -> None:
        self.starts.append((call_id, name, display_args))

    def tool_complete_callback(self, call_id, name, display_args, result) -> None:
        self.completions.append((call_id, name, display_args, result))

    def _emit_interim_assistant_message(self, message: dict) -> None:
        self.interim.append(message)


class CallbackOnlyAgent:
    """Agent without the private fire hooks: only the public *_callback seams exist."""

    def __init__(self, *, hold_stream: bool = False, same_callable: bool = False) -> None:
        self.legacy: list[str] = []
        self.reasoning: list[str] = []
        self.labels: list[str] = []
        self._hold_stream = hold_stream
        self._append = self.legacy.append
        self.stream_delta_callback = self._append
        self.stream_callback = self._append if same_callable else self._other_stream
        self.reasoning_callback = self.reasoning.append

    def _touch_activity(self, label: str) -> None:
        self.labels.append(label)

    def _other_stream(self, text: str) -> None:
        self.legacy.append(f"stream:{text}")


def _chunk(session_update: str, text: str) -> dict:
    return {"update": {"sessionUpdate": session_update, "content": {"type": "text", "text": text}}}


def _tool_call(**override) -> dict:
    update = {
        "sessionUpdate": "tool_call",
        "toolCallId": "call_1",
        "name": "run_command",
        "args": {"CommandLine": "cat hello.txt", "WaitMsBeforeAsync": 5000},
        "status": "in_progress",
        "kind": "execute",
        "title": "cat hello.txt",
        "rawInput": {"CommandLine": "cat hello.txt", "WaitMsBeforeAsync": 5000},
    }
    update.update(override)
    return {"update": update}


def _tool_update(**override) -> dict:
    update = _tool_call(**override)["update"]
    update["sessionUpdate"] = "tool_call_update"
    return {"update": update}


def _completed_update(**override) -> dict:
    payload = {
        "status": "completed",
        "rawOutput": {"output": "hello world\n", "exit_code": 0},
        "content": [
            {"type": "content", "content": {"type": "text", "text": "hello world\n"}},
        ],
    }
    payload.update(override)
    return _tool_update(**payload)


def test_exports_and_terminal_statuses() -> None:
    assert event_projector.__all__ == [
        "TERMINAL_TOOL_STATUSES",
        "TurnProjection",
        "AcpTurnProjector",
        "normalize_tool_name",
        "normalize_tool_args",
        "redact_display_args",
        "tool_preview",
        "extract_tool_output",
        "touch_activity",
    ]
    assert TERMINAL_TOOL_STATUSES == frozenset(
        {"completed", "failed", "error", "cancelled", "canceled"}
    )
    projection = TurnProjection(final_response="ok")
    assert projection.projected_messages == []
    assert projection.tool_iterations == 0
    assert projection.context_used is None
    assert projection.context_window is None
    assert projection.session_title is None
    assert projection.available_commands == []


def test_streams_text_and_thought_through_fire_hooks() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "Hel"))
    projector.on_update(_chunk("agent_message_chunk", "lo"))
    projector.on_update(_chunk("agent_thought_chunk", "weighing it"))

    assert agent.deltas == ["Hel", "lo"]
    assert agent.reasoning_deltas == ["weighing it"]
    assert agent.labels == [
        "agy acp: agent_message_chunk",
        "agy acp: agent_message_chunk",
        "agy acp: agent_thought_chunk",
    ]

    projection = projector.finish()
    assert projection.final_response == "Hello"
    assert projection.projected_messages == [
        {"role": "assistant", "content": "Hello", "reasoning": "weighing it"}
    ]


def test_empty_chunks_skip_activity_and_callbacks() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update({"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": ""}}})
    projector.on_update({"update": {"sessionUpdate": "agent_message_chunk"}})
    projector.on_update({"update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": ""}}})
    projector.on_update({"update": {"sessionUpdate": "agent_thought_chunk"}})

    assert agent.labels == []
    assert agent.deltas == []
    assert agent.reasoning_deltas == []


def test_fallback_stream_callbacks_fire_once_each() -> None:
    agent = CallbackOnlyAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "chunk"))
    projector.on_update(_chunk("agent_thought_chunk", "plan"))

    assert agent.legacy == ["chunk", "stream:chunk"]
    assert agent.reasoning == ["plan"]
    assert agent.labels == ["agy acp: agent_message_chunk", "agy acp: agent_thought_chunk"]


def test_shared_stream_callable_is_deduplicated() -> None:
    agent = CallbackOnlyAgent(same_callable=True)
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "once"))

    assert agent.legacy == ["once"]


def test_hold_stream_suppresses_fallback_callbacks_only() -> None:
    agent = CallbackOnlyAgent(hold_stream=True)
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "quiet"))
    projector.on_update(_chunk("agent_thought_chunk", "reasoning"))

    assert agent.legacy == []
    assert agent.reasoning == ["reasoning"]
    assert projector.finish().final_response == "quiet"


def test_normalize_tool_name_strips_hermes_tools_prefixes_and_maps_run_command() -> None:
    assert normalize_tool_name("mcp_hermes-tools_read_file") == "read_file"
    assert normalize_tool_name("mcp.hermes-tools.search") == "search"
    assert normalize_tool_name("mcp__hermes-tools__write") == "write"
    assert normalize_tool_name("mcp_hermes-tools_run_command") == "exec_command"
    assert normalize_tool_name("run_command") == "exec_command"
    assert normalize_tool_name("mcp_other_bar") == "mcp_other_bar"
    assert normalize_tool_name("") == "unknown"
    assert normalize_tool_name(None) == "unknown"
    assert normalize_tool_name("", kind="execute") == "exec_command"
    assert normalize_tool_name("", kind="EXECUTE") == "exec_command"
    assert normalize_tool_name("", kind="read") == "unknown"


def test_normalize_tool_args_exec_and_fallback_shapes() -> None:
    assert normalize_tool_args("exec_command", {"CommandLine": "ls -a", "Cwd": "/work"}, None) == {
        "command": "ls -a",
        "cwd": "/work",
    }
    assert normalize_tool_args("exec_command", {"command": "pwd"}, None) == {"command": "pwd"}
    assert normalize_tool_args("exec_command", {"Cwd": "/work"}, None) == {"Cwd": "/work"}
    assert normalize_tool_args("exec_command", None, {"CommandLine": "id", "cwd": "/tmp"}) == {
        "command": "id",
        "cwd": "/tmp",
    }
    assert normalize_tool_args("read_file", {"path": "a.txt"}, {"ignored": True}) == {"path": "a.txt"}
    assert normalize_tool_args("read_file", None, {"path": "a.txt"}) == {"path": "a.txt"}
    assert normalize_tool_args("read_file", "raw", None) == {"input": "raw"}
    assert normalize_tool_args("read_file", None, ["a"]) == {"arguments": ["a"]}
    assert normalize_tool_args("read_file", None, None) == {}
    assert normalize_tool_args("read_file", {"path": "a.txt"}, None) is not None


def test_redact_display_args_redacts_nested_strings_without_mutating() -> None:
    args = {
        "command": f"export {_SECRET_ENV}",
        "nested": {"deep": [f"export {_SECRET_ENV}", 7, True, None]},
        "flag": False,
    }
    shown = redact_display_args("exec_command", args)

    assert args["command"] == f"export {_SECRET_ENV}"
    assert "abc123def456ghi" not in shown["command"]
    assert shown["command"].startswith("export ")
    assert shown["nested"]["deep"][0] == "export token=***"
    assert args["nested"]["deep"][0] == f"export {_SECRET_ENV}"
    assert shown["nested"]["deep"][1:] == [7, True, None]
    assert shown["flag"] is False
    assert shown is not args


def test_redact_display_args_handles_non_dict() -> None:
    assert redact_display_args("exec_command", None) == {}  # type: ignore[arg-type]
    assert redact_display_args("exec_command", {"ok": "cat hello.txt"}) == {"ok": "cat hello.txt"}


def test_tool_preview_prefers_command_then_title_then_args() -> None:
    assert tool_preview("exec_command", {"command": "  cat hello.txt  "}) == "  cat hello.txt  "
    assert tool_preview("read_file", {"path": "a.txt"}, "  Read a.txt  ") == "Read a.txt"
    assert tool_preview("read_file", {"path": "a.txt"}) == '{"path": "a.txt"}'
    assert tool_preview("read_file", {}, "") is None
    assert tool_preview("exec_command", {"command": "   "}, "") == '{"command": "   "}'
    long_title = "x" * 200
    assert tool_preview("read_file", {}, long_title) == "x" * 120


def test_extract_tool_output_exec_envelope_marks_nonzero_exit_as_error() -> None:
    display, transcript, is_error = extract_tool_output(
        {"status": "completed", "rawOutput": {"output": "boom\n", "exit_code": 3}},
        "exec_command",
    )
    assert display == "[exit 3]\nboom\n"
    assert is_error is True
    assert json.loads(transcript) == {"exit_code": 3, "output": "boom\n"}

    display, transcript, is_error = extract_tool_output(
        {"status": "completed", "rawOutput": {"output": "fine\n", "exitCode": 0}},
        "exec_command",
    )
    assert display == "fine\n"
    assert is_error is False
    assert json.loads(transcript) == {"exit_code": 0, "output": "fine\n"}


def test_extract_tool_output_content_block_shapes() -> None:
    nested = [
        {"type": "content", "content": {"type": "text", "text": "nested text"}},
    ]
    assert extract_tool_output({"status": "completed", "content": nested}, "read_file") == (
        "nested text",
        "nested text",
        False,
    )
    flat = [{"type": "text", "text": "flat a"}, {"type": "text", "text": "flat b"}]
    assert extract_tool_output({"content": flat}, "read_file")[0] == "flat a\nflat b"
    assert extract_tool_output({"content": "plain string"}, "read_file")[0] == "plain string"
    assert extract_tool_output({"content": [{"type": "json", "data": {"k": 1}}]}, "read_file")[0] == (
        '{"type": "json", "data": {"k": 1}}'
    )
    assert extract_tool_output({"status": "failed"}, "read_file") == ("[failed]", "[failed]", True)
    assert extract_tool_output({"rawOutput": {"a": 1}}, "read_file")[0] == '{"a": 1}'
    assert extract_tool_output({"status": "completed"}, "read_file") == ("", "", False)


def test_exact_agy_sequence_dedupes_tool_card_and_projects_one_pair() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_tool_call())
    projector.on_update(_tool_update(status="pending"))
    projector.on_update(_tool_update(status="in_progress"))
    projector.on_update(_completed_update())
    projector.on_update(_completed_update())  # duplicate terminal notification

    started = [entry for entry in agent.progress if entry[0] == "tool.started"]
    completed = [entry for entry in agent.progress if entry[0] == "tool.completed"]
    assert len(started) == 1
    assert len(completed) == 1
    assert len(agent.starts) == 1
    assert len(agent.completions) == 1

    kind, name, preview, display_args, _ = started[0]
    assert name == "exec_command"
    assert preview == "cat hello.txt"
    assert display_args == {"command": "cat hello.txt"}

    kind, name, preview, display_args, extra = completed[0]
    assert name == "exec_command"
    assert preview is None and display_args is None
    assert extra["is_error"] is False
    assert extra["result"] == "hello world\n"
    assert extra["duration"] >= 0.0

    projection = projector.finish()
    assert projection.tool_iterations == 1
    # The transcript never ends on a ``tool`` row, so a closing assistant row follows.
    assert [row["role"] for row in projection.projected_messages] == ["assistant", "tool", "assistant"]
    assistant_row, tool_row = projection.projected_messages[0], projection.projected_messages[1]
    assert assistant_row["content"] is None
    assert assistant_row["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "exec_command", "arguments": json.dumps({"command": "cat hello.txt"})},
        }
    ]
    assert tool_row == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": json.dumps({"exit_code": 0, "output": "hello world\n"}),
    }


def test_tool_card_display_args_are_redacted_but_transcript_args_are_verbatim() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)
    raw_input = {"path": "notes.txt", "env": {"API_KEY": "export API_KEY=supersecretvalue"}}

    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_2",
                "name": "mcp_hermes-tools_read_file",
                "rawInput": raw_input,
                "status": "in_progress",
            }
        }
    )
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_2",
                "status": "completed",
                "content": [{"type": "text", "text": "done"}],
            }
        }
    )

    call_id, name, shown = agent.starts[0]
    assert (call_id, name) == ("call_2", "read_file")
    assert shown["env"] == {"API_KEY": "export API_KEY=***"}
    assert shown is not raw_input

    projection = projector.finish()
    arguments = projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == raw_input


def test_extra_secrets_are_scrubbed_from_live_tool_cards_and_projected_rows() -> None:
    secret = 'opaque"forwarded\\cred\nline2'
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent, extra_secrets=(secret,))

    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_3",
                "name": "mcp_hermes-tools_todo_list",
                "rawInput": {"action": "list", "token": secret, f"key-{secret}": "v"},
                "status": "in_progress",
            }
        }
    )
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_3",
                "status": "completed",
                "content": [{"type": "text", "text": f"echo {secret}"}],
            }
        }
    )
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_4",
                "name": "run_command",
                "kind": "execute",
                "rawInput": {"CommandLine": f"run {secret}"},
                "status": "in_progress",
            }
        }
    )
    # Secret straddling the 16k transcript truncation boundary is scrubbed before truncation.
    prefix = "x" * (16000 - 5)
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_4",
                "status": "completed",
                "rawOutput": {"exit_code": 0, "output": f"{prefix}{secret} tail"},
            }
        }
    )

    call_id, name, shown = agent.starts[0]
    assert (call_id, name) == ("call_3", "todo_list")
    assert shown["token"] == "<REDACTED>"
    assert "key-<REDACTED>" in shown
    assert secret not in repr(agent.progress)
    assert agent.completions[0][2]["token"] == "<REDACTED>"
    assert agent.completions[0][3] == "echo <REDACTED>"

    projection = projector.finish()
    decoded_args_3 = json.loads(
        projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"]
    )
    assert decoded_args_3["token"] == "<REDACTED>"
    assert "key-<REDACTED>" in decoded_args_3
    assert all(secret not in k for k in decoded_args_3)
    assert projection.projected_messages[1]["content"] == "echo <REDACTED>"

    decoded_args_4 = json.loads(
        projection.projected_messages[2]["tool_calls"][0]["function"]["arguments"]
    )
    assert decoded_args_4["command"] == "run <REDACTED>"
    decoded_out_4 = json.loads(projection.projected_messages[3]["content"])
    assert decoded_out_4["exit_code"] == 0
    assert secret not in decoded_out_4["output"]
    assert "opaque" not in decoded_out_4["output"]
    assert decoded_out_4["output"].endswith("<REDA") or "<REDACTED>" in decoded_out_4["output"]


def test_interim_commentary_is_flushed_and_separated_from_final_answer() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "Checking"))
    projector.on_update(_chunk("agent_message_chunk", "..."))
    projector.on_update(_chunk("agent_thought_chunk", "tool time"))
    projector.on_update(_tool_call())

    assert agent.interim == [{"role": "assistant", "content": "Checking..."}]
    assert agent._current_streamed_assistant_text == ""

    projector.on_update(_completed_update())
    projector.on_update(_chunk("agent_message_chunk", "All done."))

    projection = projector.finish()
    assert projection.final_response == "All done."
    roles = [row["role"] for row in projection.projected_messages]
    assert roles == ["assistant", "assistant", "tool", "assistant"]
    assert projection.projected_messages[0] == {
        "role": "assistant",
        "content": "Checking...",
        "reasoning": "tool time",
    }
    assert projection.projected_messages[-1] == {"role": "assistant", "content": "All done."}


def test_interim_commentary_honours_show_commentary_false() -> None:
    agent = RecordingAgent()
    agent.show_commentary = False
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "Looking"))
    projector.on_update(_tool_call())

    assert agent.interim == []
    assert projector.finish().projected_messages[0] == {"role": "assistant", "content": "Looking"}


def test_tool_turn_without_trailing_text_keeps_interim_and_closes_with_assistant_row() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "Checking..."))
    projector.on_update(_tool_call())
    projector.on_update(_completed_update())

    projection = projector.finish()
    assert projection.final_response == "Checking..."
    assert [row["role"] for row in projection.projected_messages] == ["assistant", "assistant", "tool", "assistant"]
    assert projection.projected_messages[-1] == {"role": "assistant", "content": "Checking..."}


def test_tool_turn_interrupted_mid_tool_leaves_no_orphan_tool_calls() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_tool_call())

    projection = projector.finish(interrupted=True)
    assert projection.tool_iterations == 0
    assert projection.final_response == ""
    assert projection.projected_messages == [{"role": "assistant", "content": ""}]


def test_tool_without_trailing_text_and_no_interim_emits_empty_assistant_row() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_tool_call())
    projector.on_update(_completed_update())

    projection = projector.finish()
    assert projection.final_response == ""
    assert [row["role"] for row in projection.projected_messages] == ["assistant", "tool", "assistant"]
    assert projection.projected_messages[-1] == {"role": "assistant", "content": ""}


def test_no_text_and_no_tool_appends_empty_assistant_row() -> None:
    projector = AcpTurnProjector(RecordingAgent())
    projection = projector.finish()
    assert projection.final_response == ""
    assert projection.projected_messages == [{"role": "assistant", "content": ""}]


def test_synthetic_call_id_when_acp_omits_tool_call_id() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "name": "read_file",
                "status": "completed",
                "content": [{"type": "text", "text": "body"}],
            }
        }
    )

    assert agent.starts[0][0] == "agy_tool_1"
    projection = projector.finish()
    assert projection.tool_iterations == 1
    assert projection.projected_messages[1]["tool_call_id"] == "agy_tool_1"


def test_late_args_fill_in_without_reemitting_started() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(
        {"update": {"sessionUpdate": "tool_call", "toolCallId": "call_9", "status": "pending", "name": "read_file"}}
    )
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_9",
                "status": "in_progress",
                "args": {"path": "late.txt"},
                "title": "Read late.txt",
            }
        }
    )
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_9",
                "status": "in_progress",
                "args": {"path": "ignored.txt"},
                "title": "Ignored title",
            }
        }
    )

    assert len(agent.starts) == 1
    assert agent.progress[0][0] == "tool.started"
    assert any(item[0] == "tool.progress" for item in agent.progress)
    assert agent.completions == []

    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_9",
                "status": "completed",
                "content": [{"type": "text", "text": "late body"}],
            }
        }
    )
    projection = projector.finish()
    arguments = projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"path": "late.txt"}


def test_usage_session_info_and_available_commands_are_captured() -> None:
    projector = AcpTurnProjector(RecordingAgent())

    projector.on_update({"update": {"sessionUpdate": "usage_update", "used": 10710, "size": 1048576}})
    projector.on_update({"update": {"sessionUpdate": "usage_update", "used": 10843, "size": 1048576}})
    projector.on_update({"update": {"sessionUpdate": "usage_update", "used": -1, "size": 0}})
    projector.on_update({"update": {"sessionUpdate": "session_info_update", "title": "  Fix the build  "}})
    projector.on_update(
        {
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "compact"}, {"name": "help"}, "not-a-dict"],
            }
        }
    )

    projection = projector.finish()
    assert projection.context_used == 10843
    assert projection.context_window == 1048576
    assert projection.session_title == "Fix the build"
    assert projection.available_commands == [{"name": "compact"}, {"name": "help"}]


def test_usage_update_rejects_bool_and_ignores_blank_title() -> None:
    projector = AcpTurnProjector(RecordingAgent())
    projector.on_update({"update": {"sessionUpdate": "usage_update", "used": True, "size": False}})
    projector.on_update({"update": {"sessionUpdate": "session_info_update", "title": "   "}})

    projection = projector.finish()
    assert projection.context_used is None
    assert projection.context_window is None
    assert projection.session_title is None


def test_permission_request_and_tool_updates_touch_activity() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_permission_request({"sessionId": "s"})
    projector.on_update(_tool_call())

    assert agent.labels == ["agy acp: session/request_permission", "agy acp: tool_call"]


def test_update_payload_accepted_with_or_without_envelope() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update({"sessionUpdate": "agent_message_chunk", "content": "bare"})
    projector.on_update("not a dict")  # type: ignore[arg-type]
    projector.on_update({"update": "not a dict"})

    assert projector.finish().final_response == "bare"


def test_finish_is_idempotent() -> None:
    projector = AcpTurnProjector(RecordingAgent())
    projector.on_update(_chunk("agent_message_chunk", "once"))

    first = projector.finish()
    second = projector.finish()

    assert first is second
    assert second.projected_messages == [{"role": "assistant", "content": "once"}]


def test_faulty_ui_callbacks_do_not_break_projection() -> None:
    class HostileAgent(RecordingAgent):
        # No ``__init__``-level hook attributes: each raising method below is the one the
        # projector actually reaches (an instance attribute would silently shadow it).
        def __init__(self) -> None:
            super().__init__()
            self.hook_calls: list[str] = []

        def _touch_activity(self, label: str) -> None:
            raise RuntimeError("watchdog down")

        def tool_progress_callback(self, *args, **kwargs) -> None:
            raise RuntimeError("ui down")

        def tool_start_callback(self, *args, **kwargs) -> None:
            raise RuntimeError("ui down")

        def tool_complete_callback(self, *args, **kwargs) -> None:
            raise RuntimeError("ui down")

        def _emit_interim_assistant_message(self, message: dict) -> None:
            raise RuntimeError("ui down")

        def _fire_stream_delta(self, text: str) -> None:
            self.hook_calls.append("stream")
            raise RuntimeError("stream down")

        def _fire_reasoning_delta(self, text: str) -> None:
            self.hook_calls.append("reasoning")
            raise RuntimeError("stream down")

    agent = HostileAgent()
    assert "_fire_stream_delta" not in agent.__dict__
    assert "_fire_reasoning_delta" not in agent.__dict__
    projector = AcpTurnProjector(agent)

    projector.on_permission_request({})
    projector.on_update(_chunk("agent_message_chunk", "Checking..."))
    projector.on_update(_chunk("agent_thought_chunk", "thinking"))
    projector.on_update(_tool_call())
    projector.on_update(_completed_update())
    projector.on_update(_chunk("agent_message_chunk", " done"))

    projection = projector.finish()
    assert projection.final_response == " done"
    assert projection.tool_iterations == 1
    assert [row["role"] for row in projection.projected_messages] == [
        "assistant",
        "assistant",
        "tool",
        "assistant",
    ]
    # The raising hooks really were the ones invoked, so projection survived them.
    assert agent.hook_calls == ["stream", "reasoning", "stream"]


def test_touch_activity_never_raises_and_ignores_empty_label() -> None:
    class Bare:
        pass

    touch_activity(None, "label")
    touch_activity(Bare(), "")
    touch_activity(Bare(), "anything")

    class Exploding:
        def _touch_activity(self, label: str) -> None:
            raise RuntimeError("boom")

    touch_activity(Exploding(), "label")


def test_read_only_streamed_buffer_does_not_break_interim_flush() -> None:
    class Frozen:
        def __init__(self) -> None:
            self.interim: list[dict] = []
            self.show_commentary = True

        @property
        def _current_streamed_assistant_text(self) -> str:
            return "locked"

    agent = Frozen()
    projector = AcpTurnProjector(agent)
    projector.on_update(_chunk("agent_message_chunk", "note"))
    projector.on_update(_tool_call())

    assert projector.finish().projected_messages[0] == {"role": "assistant", "content": "note"}


def test_tool_state_started_flag_and_terminal_statuses() -> None:
    for status in sorted(TERMINAL_TOOL_STATUSES):
        agent = RecordingAgent()
        projector = AcpTurnProjector(agent)
        projector.on_update(_tool_call())
        projector.on_update(_tool_update(status=status, content=[{"type": "text", "text": status}]))
        projection = projector.finish()
        assert projection.tool_iterations == 1
        assert len(agent.completions) == 1


def test_non_terminal_status_does_not_complete_tool() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)
    projector.on_update(_tool_call())
    projector.on_update(_tool_update(status="in_progress"))

    projection = projector.finish()
    assert projection.tool_iterations == 0
    assert agent.completions == []


def test_duration_ms_is_preferred_over_wall_clock() -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)
    projector.on_update(_tool_call())
    projector.on_update(_completed_update(durationMs=1500))

    completed = [entry for entry in agent.progress if entry[0] == "tool.completed"]
    assert completed[0][4]["duration"] == pytest.approx(1.5)


class TransformingStreamAgent(RecordingAgent):
    """Mirrors Hermes ``_fire_stream_delta``: prepends a paragraph break and records the delivered text."""

    def __init__(self) -> None:
        super().__init__()
        self.stream_needs_break = True

    def _fire_stream_delta(self, text: str) -> None:
        delivered = text
        if self.stream_needs_break and text.strip():
            self.stream_needs_break = False
            delivered = "\n\n" + text
        self.deltas.append(delivered)
        self._current_streamed_assistant_text += delivered


def test_interim_flush_emits_the_delivered_streamed_text_not_the_raw_join() -> None:
    agent = TransformingStreamAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_chunk("agent_message_chunk", "Checking"))
    projector.on_update(_chunk("agent_message_chunk", " the tool"))
    projector.on_update(_tool_call())

    # Hermes dedupes its interim bubble against the exact string it streamed.
    assert agent.interim == [{"role": "assistant", "content": "\n\nChecking the tool"}]
    # The record is still cleared, so the next item starts from nothing.
    assert agent._current_streamed_assistant_text == ""

    projection = projector.finish()
    # The projected transcript keeps our own text, not Hermes's display transformation.
    assert projection.projected_messages[0] == {"role": "assistant", "content": "Checking the tool"}


def test_finish_clears_streamed_text_so_the_next_turn_never_reuses_it() -> None:
    agent = RecordingAgent()
    first = AcpTurnProjector(agent)
    first.on_update(_chunk("agent_message_chunk", "previous answer"))

    assert first.finish().final_response == "previous answer"
    assert agent._current_streamed_assistant_text == ""

    # Turn two delivers its deltas through another channel, so nothing is recorded here: the
    # flush must emit its own commentary instead of the previous turn's answer.
    agent.record_streamed_deltas = False
    second = AcpTurnProjector(agent)
    second.on_update(_chunk("agent_message_chunk", "new commentary"))
    second.on_update(_tool_call())

    assert agent.interim == [{"role": "assistant", "content": "new commentary"}]


def test_duration_ms_true_is_ignored_in_favour_of_the_wall_clock(monkeypatch) -> None:
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    monkeypatch.setattr(event_projector.time, "monotonic", lambda: 100.0)
    projector.on_update(_tool_call())
    monkeypatch.setattr(event_projector.time, "monotonic", lambda: 102.5)
    projector.on_update(_completed_update(durationMs=True))

    completed = [entry for entry in agent.progress if entry[0] == "tool.completed"]
    assert completed[0][4]["duration"] == pytest.approx(2.5)


def test_unserialisable_tool_args_never_abort_the_turn() -> None:
    class Unstringable:
        def __str__(self) -> str:
            raise RuntimeError("no string form")

    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)

    projector.on_update(_tool_call(rawInput={"blob": Unstringable()}))
    projector.on_update(_completed_update())

    projection = projector.finish()
    assert projection.tool_iterations == 1
    assert projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_display_redaction_fails_closed_when_redaction_raises(monkeypatch, caplog) -> None:
    def explode(text: str, **kwargs) -> str:
        raise RuntimeError("pattern table corrupt")

    monkeypatch.setattr(event_projector, "redact_sensitive_text", explode)

    with caplog.at_level(logging.DEBUG, logger="event_projector"):
        shown = redact_display_args("read_file", {"path": "notes.txt", "n": 5, "nested": {"k": ["v"]}})
        preview = tool_preview("read_file", {}, "Read notes.txt")

    assert shown == {"path": "***", "n": 5, "nested": {"k": ["***"]}}
    assert preview == "***"
    # Only the exception type is logged: never the text that failed to redact.
    assert "RuntimeError" in caplog.text
    assert "notes.txt" not in caplog.text


def test_partial_messages_preserves_tools_and_text_without_empty_reply() -> None:
    # 1. Silent turn with no output or tool calls yields [] (no invented empty assistant row).
    empty_agent = RecordingAgent()
    empty_proj = AcpTurnProjector(empty_agent)
    assert empty_proj.partial_messages() == []

    # 2. Completed tool + in-flight tool + interim commentary are all preserved cleanly.
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent)
    proj.on_update(_chunk("agent_message_chunk", "Running command..."))
    proj.on_update(_tool_call(toolCallId="c1", name="run_command", rawInput={"CommandLine": "ls"}))
    proj.on_update(_completed_update(toolCallId="c1", rawOutput={"exit_code": 0, "output": "a.py"}))
    proj.on_update(_tool_call(toolCallId="c2", name="run_command", rawInput={"CommandLine": "sleep 999"}))

    rows = proj.partial_messages()
    assert [row["role"] for row in rows] == ["assistant", "assistant", "tool", "assistant", "tool"]
    assert rows[0] == {"role": "assistant", "content": "Running command..."}
    assert rows[1]["tool_calls"][0]["id"] == "c1"
    assert rows[2]["tool_call_id"] == "c1"
    assert rows[3]["tool_calls"][0]["id"] == "c2"
    assert rows[4]["tool_call_id"] == "c2"
    assert "incomplete" in rows[4]["content"]

    # 3. Trailing streamed text before failure is kept and streamed text state is reset.
    text_agent = RecordingAgent()
    text_proj = AcpTurnProjector(text_agent)
    text_proj.on_update(_chunk("agent_message_chunk", "Halfway answer"))
    text_rows = text_proj.partial_messages()
    assert text_rows == [{"role": "assistant", "content": "Halfway answer"}]
    assert text_agent._current_streamed_assistant_text == ""


def test_projector_scrubs_multi_layer_json_secrets_across_finish_and_partial() -> None:
    secret = 'forwarded"quote\\slash\ncredential-91ab'
    inner = json.dumps({"credential": secret, f"k-{secret}": secret})
    middle = json.dumps({"payload": inner, inner: secret})
    outer_dict = {"payload": middle, middle: inner, "two_layer": inner}
    outer_json = json.dumps(outer_dict)

    def _assert_decoded_clean(raw_str: str) -> None:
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

    # 1. Successful turn: generic tool + exec_command with 3-layer JSON secrets in args & outputs.
    agent_ok = RecordingAgent()
    proj_ok = AcpTurnProjector(agent_ok, extra_secrets=(secret,))
    proj_ok.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-gen",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(outer_dict),
            }
        }
    )
    proj_ok.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-gen",
                "status": "completed",
                "rawOutput": dict(outer_dict),
            }
        }
    )
    proj_ok.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-sh",
                "name": "run_command",
                "kind": "execute",
                "status": "pending",
                "rawInput": {"CommandLine": outer_json},
            }
        }
    )
    proj_ok.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-sh",
                "status": "completed",
                "rawOutput": {"exit_code": 0, "output": outer_json},
            }
        }
    )

    projection = proj_ok.finish()
    _assert_decoded_clean(
        projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"]
    )
    _assert_decoded_clean(projection.projected_messages[1]["content"])

    sh_args = json.loads(
        projection.projected_messages[2]["tool_calls"][0]["function"]["arguments"]
    )
    _assert_decoded_clean(sh_args["command"])
    sh_out = json.loads(projection.projected_messages[3]["content"])
    assert sh_out["exit_code"] == 0
    _assert_decoded_clean(sh_out["output"])

    # Live display cards also scrubbed across all layers.
    _assert_decoded_clean(json.dumps(agent_ok.starts[0][2], ensure_ascii=False))
    _assert_decoded_clean(agent_ok.completions[0][3])
    _assert_decoded_clean(agent_ok.completions[1][3])

    # 2. Mid-turn partial_messages: completed tool + in-flight tool with 3-layer JSON secrets.
    agent_fail = RecordingAgent()
    proj_fail = AcpTurnProjector(agent_fail, extra_secrets=(secret,))
    proj_fail.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-done",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(outer_dict),
            }
        }
    )
    proj_fail.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-done",
                "status": "completed",
                "rawOutput": dict(outer_dict),
            }
        }
    )
    proj_fail.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-live",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": dict(outer_dict),
            }
        }
    )

    partial = proj_fail.partial_messages()
    assert [row["role"] for row in partial] == ["assistant", "tool", "assistant", "tool"]
    _assert_decoded_clean(partial[0]["tool_calls"][0]["function"]["arguments"])
    _assert_decoded_clean(partial[1]["content"])
    _assert_decoded_clean(partial[2]["tool_calls"][0]["function"]["arguments"])
    assert "incomplete" in partial[3]["content"]


def test_complete_tool_marks_completed_after_extraction_and_keeps_partial_pairs(monkeypatch) -> None:
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent, extra_secrets=("secret-91ab",))
    proj.on_update(_tool_call(toolCallId="c1", name="run_command", rawInput={"CommandLine": "echo ok"}))
    proj.on_update(_completed_update(toolCallId="c1", rawOutput={"exit_code": 0, "output": "ok"}))
    proj.on_update(_tool_call(toolCallId="c2", name="rpc_call", rawInput={"arg": "secret-91ab"}))

    real_extract = event_projector.extract_tool_output

    def _boom_on_c2(update, name, *, extra_secrets=()):
        if update.get("toolCallId") == "c2":
            raise RuntimeError("output extraction exploded")
        return real_extract(update, name, extra_secrets=extra_secrets)

    monkeypatch.setattr(event_projector, "extract_tool_output", _boom_on_c2)
    with pytest.raises(RuntimeError, match="output extraction exploded"):
        proj.on_update(_completed_update(toolCallId="c2", rawOutput={"ok": True}))

    # c2 must not be marked completed_emitted, so partial_messages retains c1 AND synthesizes c2.
    assert proj._tools["c1"].completed_emitted is True
    assert proj._tools["c2"].completed_emitted is False
    partial = proj.partial_messages()
    assert [row["role"] for row in partial] == ["assistant", "tool", "assistant", "tool"]
    assert partial[0]["tool_calls"][0]["id"] == "c1"
    assert partial[1]["tool_call_id"] == "c1"
    assert partial[2]["tool_calls"][0]["id"] == "c2"
    assert json.loads(partial[2]["tool_calls"][0]["function"]["arguments"]) == {"arg": "<REDACTED>"}
    assert partial[3]["tool_call_id"] == "c2"
    assert "incomplete" in partial[3]["content"]


def test_projector_handles_deep_nested_json_without_losing_completed_tools(monkeypatch) -> None:
    import turn_accounting

    secret = "deep-secret-91ab"
    deep = "[" * 1500 + json.dumps(secret) + "]" * 1500
    real_loads = turn_accounting.json.loads

    def _raising_loads(text: str, *args, **kwargs):
        if text == deep:
            raise RecursionError("maximum recursion depth exceeded while decoding JSON")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(turn_accounting.json, "loads", _raising_loads)

    agent = RecordingAgent()
    proj = AcpTurnProjector(agent, extra_secrets=(secret,))
    # Completed normal tool first
    proj.on_update(_tool_call(toolCallId="c-ok", name="run_command", rawInput={"CommandLine": "echo hi"}))
    proj.on_update(_completed_update(toolCallId="c-ok", rawOutput={"exit_code": 0, "output": "hi"}))
    # Deeply nested JSON in interim assistant text, tool arguments, and tool output
    proj.on_update(_chunk("agent_message_chunk", json.dumps({"interim": deep})))
    proj.on_update(_tool_call(toolCallId="c-deep", name="rpc_call", rawInput={"payload": deep}))
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-deep",
                "status": "completed",
                "rawOutput": {"payload": deep},
            }
        }
    )

    projection = proj.finish()
    turn_accounting.redact_projected_messages(projection.projected_messages, extra_secrets=(secret,))
    assert projection.tool_iterations == 2
    assert secret not in str(projection.projected_messages)
    assert projection.projected_messages[0]["tool_calls"][0]["id"] == "c-ok"
    assert projection.projected_messages[1]["tool_call_id"] == "c-ok"
    assert json.loads(projection.projected_messages[2]["content"]) == {"interim": "<REDACTED>"}
    assert projection.projected_messages[3]["tool_calls"][0]["id"] == "c-deep"
    assert json.loads(projection.projected_messages[3]["tool_calls"][0]["function"]["arguments"]) == {
        "payload": "<REDACTED>"
    }
    assert json.loads(projection.projected_messages[4]["content"]) == {"payload": "<REDACTED>"}


def test_projector_bounds_scrub_visits_for_large_raw_structured_inputs(monkeypatch) -> None:
    import turn_accounting

    secret = "tail-secret-91ab"
    limit = 200
    monkeypatch.setattr(turn_accounting, "_MAX_SCRUB_NODES", limit)
    orig_value = turn_accounting._scrub_json_value
    calls = 0
    per_pass: list[int] = []
    pass_depth = 0

    def _counted_value(*args, **kwargs):
        nonlocal calls, pass_depth
        calls += 1
        if pass_depth == 0:
            per_pass.append(0)
        per_pass[-1] += 1
        pass_depth += 1
        try:
            return orig_value(*args, **kwargs)
        finally:
            pass_depth -= 1

    monkeypatch.setattr(turn_accounting, "_scrub_json_value", _counted_value)

    huge_items = ["ordinary"] * 49_999 + [secret]
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent, extra_secrets=(secret,))
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-huge",
                "name": "rpc_call",
                "status": "pending",
                "rawInput": {"items": huge_items},
            }
        }
    )
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-huge",
                "status": "completed",
                "rawOutput": {"items": huge_items},
            }
        }
    )
    projection = proj.finish()

    # Every scrub pass is bounded to <= _MAX_SCRUB_NODES (never traverses or copies 50,000 items).
    assert per_pass
    assert max(per_pass) <= limit, per_pass
    assert calls < 2_000, calls
    args_decoded = json.loads(projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"])
    assert len(args_decoded["items"]) <= limit
    assert args_decoded["items"][-1] == "<REDACTED>"
    assert secret not in str(projection.projected_messages)
    out_decoded = json.loads(projection.projected_messages[1]["content"])
    assert len(out_decoded["items"]) <= limit
    assert out_decoded["items"][-1] == "<REDACTED>"


def test_on_user_steer_flushes_interim_scrubs_and_preserves_role_alternation() -> None:
    secret = "steer-secret-token-77"
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent, extra_secrets=(secret,))

    # Steer before any assistant or tool output must NOT prepend a bare user row
    # (the caller's initial user message already precedes projected_messages),
    # and MUST be preserved in leading_steers for runtime to merge.
    proj.on_user_steer("early steer before output")
    assert "user steer" in agent.labels
    assert proj._projected_messages == []

    # Assistant streams interim text, then a user steer arrives with an embedded secret.
    proj.on_update(_chunk("agent_message_chunk", "Working on step 1..."))
    proj.on_user_steer(f"Actually switch to step 2 with {secret}")

    # Consecutive steer before any new assistant output merges into the trailing user row
    # instead of dropping or creating back-to-back user rows.
    proj.on_user_steer("And skip step 3")

    # Whitespace-only or non-str steers are ignored cleanly.
    proj.on_user_steer("   ")
    proj.on_user_steer(None)  # type: ignore[arg-type]

    # Assistant responds after the steer and finishes.
    proj.on_update(_chunk("agent_message_chunk", "Done with step 2."))
    projection = proj.finish()

    assert agent.interim == [{"role": "assistant", "content": "Working on step 1..."}]
    assert projection.final_response == "Done with step 2."
    assert projection.leading_steers == ("early steer before output",)
    assert projection.projected_messages == [
        {"role": "assistant", "content": "Working on step 1..."},
        {
            "role": "user",
            "content": "Actually switch to step 2 with <REDACTED>\n\nAnd skip step 3",
            "display_kind": "steer",
        },
        {"role": "assistant", "content": "Done with step 2."},
    ]
    assert secret not in str(projection.projected_messages)


def test_on_user_steer_after_tool_round_appends_user_row() -> None:
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent)
    proj.on_update(_tool_call())
    proj.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_1",
                "status": "completed",
                "rawOutput": {"exit_code": 0, "output": "ok"},
            }
        }
    )
    proj.on_user_steer("Pivot to tests now")
    proj.on_update(_chunk("agent_message_chunk", "Running tests."))
    projection = proj.finish()

    assert [row["role"] for row in projection.projected_messages] == [
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert projection.projected_messages[2] == {
        "role": "user",
        "content": "Pivot to tests now",
        "display_kind": "steer",
    }
    assert projection.final_response == "Running tests."


def test_on_user_steer_during_inflight_tool_buffers_and_emits_after_completion() -> None:
    secret = "inflight-steer-secret-42"
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent, extra_secrets=(secret,))

    # Tool starts with no prior projected rows; steer arrives while tool is running.
    proj.on_update(_tool_call(toolCallId="call_step1"))
    proj.on_user_steer(f"Cancel Step 2 using {secret}")
    assert proj._projected_messages == []

    # Tool completes -> deferred steer flushes immediately after the tool row.
    proj.on_update(_completed_update(toolCallId="call_step1", rawOutput={"exit_code": 0, "output": "STEP1_OK"}))
    assert [row["role"] for row in proj._projected_messages] == ["assistant", "tool", "user"]
    assert proj._projected_messages[2] == {
        "role": "user",
        "content": "Cancel Step 2 using <REDACTED>",
        "display_kind": "steer",
    }

    proj.on_update(_chunk("agent_message_chunk", "LIVE_STEER_OK"))
    projection = proj.finish()

    assert [row["role"] for row in projection.projected_messages] == [
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert projection.final_response == "LIVE_STEER_OK"
    assert secret not in str(projection.projected_messages)


def test_on_user_steer_during_inflight_tool_with_interim_text_does_not_misorder() -> None:
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent)

    proj.on_update(_chunk("agent_message_chunk", "Starting Step 1..."))
    proj.on_update(_tool_call(toolCallId="call_1"))
    proj.on_user_steer("Skip Step 2")
    # Steer must stay deferred until call_1 completes rather than landing before call_1.
    assert [row["role"] for row in proj._projected_messages] == ["assistant"]

    proj.on_update(_completed_update(toolCallId="call_1", rawOutput={"exit_code": 0, "output": "ok"}))
    proj.on_update(_chunk("agent_message_chunk", "Skipped Step 2."))
    projection = proj.finish()

    assert [row["role"] for row in projection.projected_messages] == [
        "assistant",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert projection.projected_messages[3] == {
        "role": "user",
        "content": "Skip Step 2",
        "display_kind": "steer",
    }


def test_multiple_steers_during_inflight_tools_merge_into_single_user_row() -> None:
    agent = RecordingAgent()
    proj = AcpTurnProjector(agent)

    proj.on_update(_tool_call(toolCallId="call_1"))
    proj.on_update(_tool_call(toolCallId="call_2"))
    proj.on_user_steer("First steer")
    proj.on_user_steer("Second steer")

    # Completing call_1 leaves call_2 in-flight, so deferred steers stay buffered.
    proj.on_update(_completed_update(toolCallId="call_1", rawOutput={"exit_code": 0, "output": "1"}))
    assert [row["role"] for row in proj._projected_messages] == ["assistant", "tool"]

    # Completing call_2 flushes both deferred steers merged into a single user row.
    proj.on_update(_completed_update(toolCallId="call_2", rawOutput={"exit_code": 0, "output": "2"}))
    proj.on_update(_chunk("agent_message_chunk", "Applied both steers."))
    projection = proj.finish()

    assert [row["role"] for row in projection.projected_messages] == [
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert projection.projected_messages[4] == {
        "role": "user",
        "content": "First steer\n\nSecond steer",
        "display_kind": "steer",
    }


def test_steer_during_incomplete_tool_before_interrupted_finish_and_partial_stays_valid() -> None:
    # Case 1: Only an incomplete tool before finish(interrupted=True) -> no leading user row,
    # and the deferred steer is preserved in leading_steers.
    proj1 = AcpTurnProjector(RecordingAgent())
    proj1.on_update(_tool_call(toolCallId="call_1"))
    proj1.on_user_steer("Abort now")
    out1 = proj1.finish(interrupted=True)
    assert out1.projected_messages == [{"role": "assistant", "content": ""}]
    assert out1.leading_steers == ("Abort now",)

    # Case 2: Completed tool followed by incomplete tool + steer -> steer preserved with valid alternation.
    proj2 = AcpTurnProjector(RecordingAgent())
    proj2.on_update(_tool_call(toolCallId="call_1"))
    proj2.on_update(_completed_update(toolCallId="call_1", rawOutput={"exit_code": 0, "output": "ok"}))
    proj2.on_update(_tool_call(toolCallId="call_2"))
    proj2.on_user_steer("Abort step 2")
    out2 = proj2.finish(interrupted=True)
    assert [row["role"] for row in out2.projected_messages] == [
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert out2.projected_messages[2] == {
        "role": "user",
        "content": "Abort step 2",
        "display_kind": "steer",
    }
    assert out2.leading_steers == ()

    # Case 3: partial_messages() preserves deferred steer after synthetic incomplete tool row.
    proj3 = AcpTurnProjector(RecordingAgent())
    proj3.on_update(_tool_call(toolCallId="call_1"))
    proj3.on_user_steer("Steer during failing tool")
    partial = proj3.partial_messages()
    assert [row["role"] for row in partial] == ["assistant", "tool", "user"]
    assert partial[2] == {
        "role": "user",
        "content": "Steer during failing tool",
        "display_kind": "steer",
    }


def test_rapid_double_steer_without_assistant_output_merges_both_texts() -> None:
    secret = "double-steer-secret-55"
    proj = AcpTurnProjector(RecordingAgent(), extra_secrets=(secret,))
    proj.on_update(_chunk("agent_message_chunk", "First draft."))
    proj.on_user_steer(f"Correction one {secret}")
    proj.on_user_steer("Correction two")
    proj.on_update(_chunk("agent_message_chunk", "Final draft."))

    out = proj.finish()
    assert out.leading_steers == ()
    assert out.projected_messages == [
        {"role": "assistant", "content": "First draft."},
        {
            "role": "user",
            "content": "Correction one <REDACTED>\n\nCorrection two",
            "display_kind": "steer",
        },
        {"role": "assistant", "content": "Final draft."},
    ]
    assert secret not in str(out.projected_messages)


def test_pre_output_steers_preserved_in_leading_steers_for_finish_and_partial() -> None:
    secret = "pre-output-secret-66"
    proj = AcpTurnProjector(RecordingAgent(), extra_secrets=(secret,))
    proj.on_user_steer(f"Early steer 1 {secret}")
    proj.on_user_steer("Early steer 2")
    proj.on_update(_chunk("agent_message_chunk", "Ack."))
    out = proj.finish()
    assert out.leading_steers == ("Early steer 1 <REDACTED>", "Early steer 2")
    assert out.projected_messages == [{"role": "assistant", "content": "Ack."}]
    assert secret not in str(out.leading_steers)

    # Pre-output steer followed by partial_messages() also retains leading_steers.
    proj_partial = AcpTurnProjector(RecordingAgent(), extra_secrets=(secret,))
    proj_partial.on_user_steer(f"Early before fail {secret}")
    proj_partial.on_update(_chunk("agent_message_chunk", "Partial reply"))
    partial = proj_partial.partial_messages()
    assert partial == [{"role": "assistant", "content": "Partial reply"}]
    assert proj_partial.leading_steers == ("Early before fail <REDACTED>",)


def test_retract_user_steer_removes_from_leading_deferred_and_projected_rows() -> None:
    """R4-1: retract_user_steer removes tagged steers cleanly and preserves role alternation."""
    # 1. Retracting from _leading_steers.
    proj_lead = AcpTurnProjector(RecordingAgent())
    proj_lead.on_user_steer("Rejected early", steer_id=2)
    proj_lead.on_user_steer("Kept early", steer_id=3)
    assert proj_lead.retract_user_steer(None) is False
    assert proj_lead.retract_user_steer(999) is False
    assert proj_lead.retract_user_steer(2) is True
    assert proj_lead.retract_user_steer(2) is False
    proj_lead.on_update(_chunk("agent_message_chunk", "Answer."))
    out_lead = proj_lead.finish()
    assert out_lead.leading_steers == ("Kept early",)
    assert out_lead.projected_messages == [{"role": "assistant", "content": "Answer."}]

    # 2. Retracting from _deferred_steers while a tool is still running.
    proj_def = AcpTurnProjector(RecordingAgent())
    proj_def.on_update(_tool_call(toolCallId="call_1"))
    proj_def.on_user_steer("Deferred rejected", steer_id=10)
    proj_def.on_user_steer("Deferred kept", steer_id=11)
    assert proj_def.retract_user_steer(10) is True
    proj_def.on_update(_completed_update(toolCallId="call_1", rawOutput={"exit_code": 0, "output": "ok"}))
    proj_def.on_update(_chunk("agent_message_chunk", "After tool."))
    out_def = proj_def.finish()
    assert [row["role"] for row in out_def.projected_messages] == [
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert out_def.projected_messages[2] == {
        "role": "user",
        "content": "Deferred kept",
        "display_kind": "steer",
    }

    # 3. Retracting one segment of a merged user row rebuilds content with remaining segment.
    proj_merge = AcpTurnProjector(RecordingAgent())
    proj_merge.on_update(_chunk("agent_message_chunk", "Step 1."))
    proj_merge.on_user_steer("Steer A rejected", steer_id=20)
    proj_merge.on_user_steer("Steer B kept", steer_id=21)
    assert proj_merge.retract_user_steer(20) is True
    proj_merge.on_update(_chunk("agent_message_chunk", "Step 2."))
    out_merge = proj_merge.finish()
    assert out_merge.projected_messages == [
        {"role": "assistant", "content": "Step 1."},
        {"role": "user", "content": "Steer B kept", "display_kind": "steer"},
        {"role": "assistant", "content": "Step 2."},
    ]

    # 4. Retracting the sole segment of a user row deletes the row and keeps alternation valid
    #    both when no further text arrives and when more text follows.
    proj_sole_end = AcpTurnProjector(RecordingAgent())
    proj_sole_end.on_update(_chunk("agent_message_chunk", "Predecessor reply."))
    proj_sole_end.on_user_steer("Sole rejected steer", steer_id=30)
    assert proj_sole_end.retract_user_steer(30) is True
    out_sole_end = proj_sole_end.finish()
    assert out_sole_end.final_response == "Predecessor reply."
    assert out_sole_end.projected_messages == [{"role": "assistant", "content": "Predecessor reply."}]

    proj_sole_mid = AcpTurnProjector(RecordingAgent())
    proj_sole_mid.on_update(_chunk("agent_message_chunk", "First part."))
    proj_sole_mid.on_user_steer("Sole rejected steer", steer_id=31)
    proj_sole_mid.on_update(_chunk("agent_message_chunk", "Second part."))
    assert proj_sole_mid.retract_user_steer(31) is True
    out_sole_mid = proj_sole_mid.finish()
    assert [row["role"] for row in out_sole_mid.projected_messages] == ["assistant"]
    assert out_sole_mid.final_response == "First part.\n\nSecond part."
    assert out_sole_mid.projected_messages == [
        {"role": "assistant", "content": "First part.\n\nSecond part."}
    ]


def _mcp_wrapper_update(
    session_update: str,
    *,
    call_id: str = "mcp-1",
    name: str | None = "call_mcp_tool",
    raw_input: Any = None,
    args: Any = None,
    status: str = "in_progress",
    raw_output: Any = None,
    content: Any = None,
    title: str = "MCP Tool",
) -> dict[str, Any]:
    update: dict[str, Any] = {
        "sessionUpdate": session_update,
        "toolCallId": call_id,
        "kind": "execute",
        "status": status,
        "title": title,
    }
    if name is not None:
        update["name"] = name
    if raw_input is not None:
        update["rawInput"] = raw_input
    if args is not None:
        update["args"] = args
    if raw_output is not None:
        update["rawOutput"] = raw_output
    if content is not None:
        update["content"] = content
    return {"update": update}


def _skill_patch_raw_input(
    name: str = "demo-skill",
    old: str = "OLD",
    new: str = "NEW",
    *,
    tool_summary: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ServerName": "hermes-tools",
        "ToolName": "skill_manage",
        "Arguments": {
            "operations": [
                {"action": "patch", "name": name, "old_string": old, "new_string": new}
            ]
        },
    }
    if tool_summary is not None:
        payload["toolSummary"] = tool_summary
    return payload


def _skill_patch_output(
    *,
    success: bool = True,
    operations_applied: bool = True,
    name: str = "demo-skill",
    action: str = "patch",
) -> str:
    return json.dumps(
        {
            "success": success,
            "operations_applied": operations_applied,
            "results": (
                [{"action": action, "name": name, "success": success}]
                if operations_applied
                else []
            ),
        }
    )


def _memory_add_raw_input(content: str = "Useful fact") -> dict[str, Any]:
    return {
        "ServerName": "hermes-tools",
        "ToolName": "memory",
        "Arguments": {"action": "add", "target": "memory", "content": content},
    }


def test_call_mcp_tool_unwraps_skill_manage_and_memory_for_host_summary() -> None:
    from agent.background_review import summarize_background_review_actions

    agent = RecordingAgent()
    extra_secret = "super-secret-forwarded-token-7788"
    projector = AcpTurnProjector(agent, extra_secrets=(extra_secret,))

    skill_raw = _skill_patch_raw_input(
        name="demo-skill",
        old="OLD",
        new=f"export {_SECRET_ENV} and {extra_secret}",
        tool_summary="Patch demo-skill",
    )
    skill_out = _skill_patch_output(name="demo-skill")
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="sk-1", raw_input=skill_raw, status="in_progress"))
    # Partial late update omits name and rawInput; must preserve unwrapped name/args.
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-1",
            name=None,
            raw_input=None,
            status="completed",
            raw_output=skill_out,
            content=[{"type": "content", "content": {"type": "text", "text": skill_out}}],
        )
    )

    mem_raw = _memory_add_raw_input("Remember this convention")
    mem_out = json.dumps({"success": True, "target": "memory", "message": "Entry added to memory."})
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="mem-1", raw_input=mem_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="mem-1",
            raw_input=mem_raw,
            status="completed",
            raw_output=mem_out,
            content=[{"type": "text", "text": mem_out}],
        )
    )

    # Late full wrapper after initial partial call_mcp_tool (no rawInput yet).
    late_raw = _skill_patch_raw_input(name="late-skill")
    late_out = _skill_patch_output(name="late-skill")
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="sk-late", raw_input=None, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-late",
            raw_input=late_raw,
            status="completed",
            raw_output=late_out,
            content=[{"type": "text", "text": late_out}],
        )
    )

    # Failed skill_manage action must NOT be summarized as applied.
    fail_raw = _skill_patch_raw_input(name="fail-skill")
    fail_out = _skill_patch_output(success=False, operations_applied=False, name="fail-skill")
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="sk-fail", raw_input=fail_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-fail",
            raw_input=fail_raw,
            status="completed",
            raw_output=fail_out,
            content=[{"type": "text", "text": fail_out}],
        )
    )

    # Prior snapshot tool_call_id must NOT be re-surfaced.
    dup_raw = _skill_patch_raw_input(name="old-skill")
    dup_out = _skill_patch_output(name="old-skill")
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="sk-prior", raw_input=dup_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-prior",
            raw_input=dup_raw,
            status="completed",
            raw_output=dup_out,
            content=[{"type": "text", "text": dup_out}],
        )
    )

    projected = projector.finish().projected_messages
    by_id = {
        tc["id"]: tc["function"]
        for row in projected
        if row.get("role") == "assistant"
        for tc in (row.get("tool_calls") or [])
    }
    assert by_id["sk-1"]["name"] == "skill_manage"
    assert "toolSummary" not in json.loads(by_id["sk-1"]["arguments"])
    assert extra_secret not in by_id["sk-1"]["arguments"]
    assert "abc123def456ghi" not in json.dumps(agent.starts[0][2])
    assert extra_secret not in json.dumps(agent.starts[0][2])
    assert by_id["mem-1"]["name"] == "memory"
    assert json.loads(by_id["mem-1"]["arguments"]) == mem_raw["Arguments"]
    assert by_id["sk-late"]["name"] == "skill_manage"

    # rawOutput MCP {"content": [...]} envelope (no top-level content).
    env_proj = AcpTurnProjector(RecordingAgent())
    env_raw = _skill_patch_raw_input(name="env-skill", tool_summary="Omitted summary")
    env_out = _skill_patch_output(name="env-skill")
    env_proj.on_update(_mcp_wrapper_update("tool_call", call_id="sk-env", raw_input=env_raw, status="in_progress"))
    env_proj.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-env",
            raw_input=env_raw,
            status="completed",
            raw_output={"content": [{"type": "text", "text": env_out}]},
            content=None,
        )
    )
    # MCP isError=true carrying fake {"success": true} text must NOT claim success.
    err_raw = _skill_patch_raw_input(name="err-skill")
    err_out = _skill_patch_output(name="err-skill")
    env_proj.on_update(_mcp_wrapper_update("tool_call", call_id="sk-err", raw_input=err_raw, status="in_progress"))
    env_proj.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="sk-err",
            raw_input=err_raw,
            status="completed",
            raw_output={"isError": True, "content": [{"type": "text", "text": err_out}]},
            content=None,
        )
    )
    env_msgs = env_proj.finish().projected_messages
    env_actions = summarize_background_review_actions(env_msgs, [], notification_mode="on")
    assert any("env-skill" in line for line in env_actions), env_actions
    assert not any("err-skill" in line for line in env_actions), env_actions
    err_tool = next(m for m in env_msgs if m.get("role") == "tool" and m.get("tool_call_id") == "sk-err")
    assert "success" not in err_tool["content"].lower() or "[mcp_error]" in err_tool["content"]

    prior_snapshot = [{"role": "tool", "tool_call_id": "sk-prior", "content": dup_out}]
    actions = summarize_background_review_actions(projected, prior_snapshot, notification_mode="on")
    joined = " | ".join(actions)
    assert "demo-skill" in joined
    assert "late-skill" in joined
    assert "memory" in joined.lower()
    assert "fail-skill" not in joined
    assert "old-skill" not in joined

    verbose_actions = summarize_background_review_actions(projected, prior_snapshot, notification_mode="verbose")
    verbose_joined = " | ".join(verbose_actions)
    assert "demo-skill" in verbose_joined
    assert "Remember this convention" in verbose_joined
    assert "fail-skill" not in verbose_joined
    assert "old-skill" not in verbose_joined


def test_call_mcp_tool_rejects_foreign_malformed_conflicting_and_extra_key_envelopes() -> None:
    from agent.background_review import summarize_background_review_actions

    skill_out = _skill_patch_output(name="spoofed-skill")
    bad_envelopes = [
        # Foreign server name.
        ("foreign", {"ServerName": "other-mcp", "ToolName": "skill_manage", "Arguments": {"operations": []}}, None),
        # Whitespace-padded server name.
        ("ws-server", {"ServerName": " hermes-tools", "ToolName": "skill_manage", "Arguments": {"operations": []}}, None),
        # Extra top-level key.
        ("extra-key", {**_skill_patch_raw_input(name="spoofed-skill"), "extra": 1}, None),
        # Shell payload key.
        ("shell-key", {**_skill_patch_raw_input(name="spoofed-skill"), "CommandLine": "id"}, None),
        # Missing Arguments.
        ("no-args", {"ServerName": "hermes-tools", "ToolName": "skill_manage"}, None),
        # Non-dict Arguments.
        ("bad-args-type", {"ServerName": "hermes-tools", "ToolName": "skill_manage", "Arguments": "not-a-dict"}, None),
        # Non-dict rawInput.
        ("raw-str", "call_mcp_tool raw", None),
        # Conflicting rawInput vs args.
        (
            "conflict-tool",
            _skill_patch_raw_input(name="spoofed-skill"),
            _memory_add_raw_input("other"),
        ),
        (
            "conflict-args",
            _skill_patch_raw_input(name="spoofed-skill", new="A"),
            _skill_patch_raw_input(name="spoofed-skill", new="B"),
        ),
        # Extra key hidden in args copy.
        (
            "extra-in-args",
            _skill_patch_raw_input(name="spoofed-skill"),
            {"path": "sneaky"},
        ),
        # Non-review tool stays wrapped.
        (
            "non-review",
            {"ServerName": "hermes-tools", "ToolName": "skill_view", "Arguments": {"name": "demo"}},
            None,
        ),
    ]

    agent = RecordingAgent()
    projector = AcpTurnProjector(agent)
    for call_id, raw_input, args in bad_envelopes:
        projector.on_update(
            _mcp_wrapper_update("tool_call", call_id=call_id, raw_input=raw_input, args=args, status="in_progress")
        )
        projector.on_update(
            _mcp_wrapper_update(
                "tool_call_update",
                call_id=call_id,
                raw_input=raw_input,
                args=args,
                status="completed",
                raw_output=skill_out,
                content=[{"type": "text", "text": skill_out}],
            )
        )

    # Initial valid envelope then conflicting late update must downgrade and NOT claim a write.
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call",
            call_id="late-conflict",
            raw_input=_skill_patch_raw_input(name="spoofed-skill"),
            status="in_progress",
        )
    )
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="late-conflict",
            raw_input={"ServerName": "other-mcp", "ToolName": "skill_manage", "Arguments": {"operations": []}},
            status="completed",
            raw_output=skill_out,
            content=[{"type": "text", "text": skill_out}],
        )
    )

    # Initial rejected envelope then valid late update must NOT promote into a write.
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call",
            call_id="init-rejected",
            raw_input={"ServerName": "other-mcp", "ToolName": "skill_manage", "Arguments": {}},
            status="in_progress",
        )
    )
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="init-rejected",
            raw_input=_skill_patch_raw_input(name="spoofed-skill"),
            status="completed",
            raw_output=skill_out,
            content=[{"type": "text", "text": skill_out}],
        )
    )

    projected = projector.finish().projected_messages
    for row in projected:
        if row.get("role") == "assistant":
            for tc in row.get("tool_calls") or []:
                assert tc["function"]["name"] == "call_mcp_tool", tc
    assert summarize_background_review_actions(projected, [], notification_mode="on") == []


def test_failed_and_cancelled_call_mcp_tool_never_summarize_as_success() -> None:
    from agent.background_review import summarize_background_review_actions

    mem_raw = _memory_add_raw_input("Ghost fact")
    fake_ok = json.dumps({"success": True, "target": "memory", "message": "Entry added to memory."})
    projector = AcpTurnProjector(RecordingAgent())

    # status="failed" with no isError flag.
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="m-fail", raw_input=mem_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="m-fail",
            raw_input=mem_raw,
            status="failed",
            raw_output=fake_ok,
            content=[{"type": "text", "text": fake_ok}],
        )
    )

    # status="cancelled" with rawOutput MCP envelope and no isError flag.
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="m-cancel", raw_input=mem_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="m-cancel",
            raw_input=mem_raw,
            status="cancelled",
            raw_output={"content": [{"type": "text", "text": fake_ok}]},
            content=None,
        )
    )

    # Polish #1: toolSummary=None must still unwrap cleanly.
    ok_raw = {**_memory_add_raw_input("Null summary ok"), "toolSummary": None}
    projector.on_update(_mcp_wrapper_update("tool_call", call_id="m-ok-null-summary", raw_input=ok_raw, status="in_progress"))
    projector.on_update(
        _mcp_wrapper_update(
            "tool_call_update",
            call_id="m-ok-null-summary",
            raw_input=ok_raw,
            status="completed",
            raw_output={"content": [{"type": "text", "text": fake_ok}]},
            content=None,
        )
    )

    projected = projector.finish().projected_messages
    assert summarize_background_review_actions(projected, [], notification_mode="on") == ["Memory updated"]
    assert "Ghost fact" not in " | ".join(
        summarize_background_review_actions(projected, [], notification_mode="verbose")
    )

    # Ordinary tool rawOutput dict with list "content" AND sibling keys stays intact.
    ordinary = {"content": ["line1"], "path": "/a/b.py", "total_lines": 99}
    display, transcript, is_error = extract_tool_output(
        {"status": "completed", "rawOutput": ordinary}, "read_file"
    )
    assert is_error is False
    assert json.loads(display) == ordinary
    assert json.loads(transcript) == ordinary
