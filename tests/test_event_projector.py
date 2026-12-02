"""ACP ``session/update`` projection: streaming, tool-card dedup, and transcript rows."""

from __future__ import annotations

import json
import logging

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


def test_extra_secrets_are_scrubbed_from_live_tool_cards_only() -> None:
    secret = "opaque-forwarded-credential"
    agent = RecordingAgent()
    projector = AcpTurnProjector(agent, extra_secrets=(secret,))

    projector.on_update(
        {
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_3",
                "name": "mcp_hermes-tools_todo_list",
                "rawInput": {"action": "list", "token": secret},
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

    call_id, name, shown = agent.starts[0]
    assert (call_id, name) == ("call_3", "todo_list")
    assert shown["token"] == "<REDACTED>"
    assert secret not in repr(agent.progress)
    assert agent.completions[0][2]["token"] == "<REDACTED>"
    assert agent.completions[0][3] == "echo <REDACTED>"

    projection = projector.finish()
    arguments = projection.projected_messages[0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments)["token"] == secret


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
    assert len(agent.progress) == 1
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

