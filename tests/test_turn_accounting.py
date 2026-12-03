"""Unit tests for ACP turn accounting, redaction, and post-turn hooks.

Every agent is a local stand-in: no agy process, no session database, no config
backend. Attributes are reached with ``getattr``/``setattr`` so the plugin lint
sees the same public-surface-only discipline in the tests as in the module.
"""

from __future__ import annotations

import copy
import json
from dataclasses import fields
from typing import cast

import pytest

import turn_accounting
from turn_accounting import (
    BillingRouteDelta,
    NormalizedUsage,
    OutputHookResult,
    PostTurnHookResult,
    TokenCountsDelta,
    UsageDeltaPayload,
    apply_output_hooks,
    chat_keeps_phone_numbers,
    consume_user_interrupt,
    map_legacy_usage,
    normalize_acp_usage,
    queue_turn_usage,
    record_turn_usage,
    redact_projected_messages,
    run_post_turn_hooks,
)

# Live `agy` numbers: inputTokens is uncached, so prompt = 4468 + 16938.
LIVE_USAGE = {
    "inputTokens": 4468,
    "cachedReadTokens": 16938,
    "cachedWriteTokens": 0,
    "outputTokens": 147,
    "thoughtTokens": 0,
    "totalTokens": 21553,
}
LIVE_PROMPT = 21406
SECRET_TOKEN = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"


class Agent:
    """Attribute bag with the handful of behaviors the hooks call."""

    def __init__(self, **attrs: object) -> None:
        self.provider = "hermes-agy"
        self.model = "agy-model"
        self.base_url = ""
        self.platform = "cli"
        self.session_id = "s-1"
        self.session_api_calls = 0
        self.persist_disabled = False
        for name, value in attrs.items():
            setattr(self, name, value)


class Call:
    """Recorded call arguments for a stand-in method."""

    def __init__(self, args: tuple, kwargs: dict) -> None:
        self.args = args
        self.kwargs = kwargs


class Recorder:
    """Callable that records every invocation."""

    def __init__(self, result: object = None) -> None:
        self.calls: list[Call] = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append(Call(args, kwargs))
        return self.result


class Compressor:
    """Context-compressor stand-in recording ``update_from_response`` payloads."""

    def __init__(self) -> None:
        self.payloads: list[dict] = []
        self.context_length = 0
        self.awaiting_real_usage_after_compression = False
        self.note_usage_less_response = Recorder()

    def update_from_response(self, payload: dict) -> None:
        self.payloads.append(payload)


class UsageRepo:
    def __init__(self, *, raises: bool = False) -> None:
        self.calls: list[tuple] = []
        self.raises = raises

    def queue_usage(self, session_id, delta) -> None:
        if self.raises:
            raise RuntimeError("writer closed")
        self.calls.append((session_id, delta))


class Persistence:
    def __init__(self, *, read_only: bool = False, raises: bool = False) -> None:
        self.read_only = read_only
        self.usage = UsageRepo(raises=raises)


class SessionDb:
    def __init__(self, *, raises: bool = False) -> None:
        self.calls: list[tuple] = []
        self.raises = raises

    def queue_token_counts(self, session_id, **kwargs) -> None:
        if self.raises:
            raise RuntimeError("db closed")
        self.calls.append((session_id, kwargs))


# --------------------------------------------------------------------------- #
# usage normalization
# --------------------------------------------------------------------------- #


def test_live_acp_usage_uses_uncached_input_math() -> None:
    usage = normalize_acp_usage(dict(LIVE_USAGE))
    assert usage is not None
    assert usage.input_tokens == 4468
    assert usage.cache_read_tokens == 16938
    assert usage.cache_write_tokens == 0
    assert usage.prompt_tokens == LIVE_PROMPT
    assert usage.completion_tokens == 147
    assert usage.total_tokens == 21553
    # Never subtract cached reads from the already-uncached inputTokens.
    assert usage.prompt_tokens - 16938 != usage.input_tokens - 16938 - 16938
    assert usage.prompt_tokens + usage.completion_tokens == usage.total_tokens


def test_cache_write_tokens_join_the_prompt_bucket() -> None:
    usage = normalize_acp_usage(
        {"inputTokens": 100, "cachedReadTokens": 200, "cachedWriteTokens": 50, "outputTokens": 7}
    )
    assert usage is not None
    assert usage.prompt_tokens == 350
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 357


def test_snake_case_usage_keys_are_accepted() -> None:
    usage = normalize_acp_usage(
        {"input_tokens": 10, "output_tokens": 4, "cache_read_tokens": 6, "reasoning_tokens": 2}
    )
    assert usage is not None
    assert (usage.input_tokens, usage.cache_read_tokens, usage.reasoning_tokens) == (10, 6, 2)
    assert usage.prompt_tokens == 16
    assert usage.total_tokens == 20


def test_unknown_or_non_mapping_usage_is_none() -> None:
    assert normalize_acp_usage(None) is None
    assert normalize_acp_usage([]) is None
    assert normalize_acp_usage("tokens") is None
    assert normalize_acp_usage({"unrelated": 5}) is None


def test_token_values_are_coerced_and_clamped() -> None:
    usage = normalize_acp_usage(
        {
            "inputTokens": True,
            "outputTokens": -9,
            "cachedReadTokens": "12",
            "cachedWriteTokens": "nope",
            "thoughtTokens": 3.9,
            "totalTokens": -1,
        }
    )
    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.cache_read_tokens == 12
    assert usage.cache_write_tokens == 0
    assert usage.reasoning_tokens == 3
    assert usage.prompt_tokens == 12
    assert usage.total_tokens == 12


def test_total_falls_back_to_prompt_plus_completion() -> None:
    usage = normalize_acp_usage({"inputTokens": 5, "outputTokens": 3})
    assert usage is not None
    assert usage.total_tokens == 8


def test_map_legacy_usage_preserves_v012_shape() -> None:
    legacy = map_legacy_usage(dict(LIVE_USAGE))
    assert legacy == {
        "input_tokens": 4468,
        "output_tokens": 147,
        "cached_read_tokens": 16938,
        "cached_write_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 21553,
    }
    assert map_legacy_usage({"input_tokens": 3}) == {"input_tokens": 3}
    assert map_legacy_usage(None) is None
    assert map_legacy_usage({}) is None
    assert map_legacy_usage({"something": 1}) is None


def test_duck_typed_payload_shapes_match_persistence_contract() -> None:
    assert [item.name for item in fields(TokenCountsDelta)] == [
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    ]
    assert [item.name for item in fields(BillingRouteDelta)] == [
        "model",
        "billing_provider",
        "billing_base_url",
        "billing_mode",
    ]
    assert [item.name for item in fields(UsageDeltaPayload)] == [
        "tokens",
        "api_call_count",
        "estimated_cost_usd",
        "actual_cost_usd",
        "cost_status",
        "cost_source",
        "pricing_version",
        "route",
        "source",
        "task",
        "prompt_cache_clock",
    ]
    delta = UsageDeltaPayload()
    assert delta.tokens == TokenCountsDelta()
    assert delta.task == ""
    assert delta.route is None


# --------------------------------------------------------------------------- #
# record_turn_usage
# --------------------------------------------------------------------------- #


def test_record_turn_usage_updates_every_session_counter() -> None:
    agent = Agent(persistence=Persistence())
    agent.session_prompt_tokens = 1
    agent.session_completion_tokens = 1
    agent.session_total_tokens = 1
    agent.session_input_tokens = 1
    agent.session_output_tokens = 1
    agent.session_cache_read_tokens = 1
    agent.session_cache_write_tokens = 1
    agent.session_reasoning_tokens = 1

    summary = record_turn_usage(agent, dict(LIVE_USAGE))

    assert getattr(agent, "session_api_calls") == 1
    assert getattr(agent, "session_prompt_tokens") == LIVE_PROMPT + 1
    assert getattr(agent, "session_completion_tokens") == 148
    assert getattr(agent, "session_total_tokens") == 21554
    assert getattr(agent, "session_input_tokens") == 4469
    assert getattr(agent, "session_output_tokens") == 148
    assert getattr(agent, "session_cache_read_tokens") == 16939
    assert getattr(agent, "session_cache_write_tokens") == 1
    assert getattr(agent, "session_reasoning_tokens") == 1
    assert getattr(agent, "session_cost_status") == "included"
    assert getattr(agent, "session_cost_source") == "subscription"
    assert summary == {
        "prompt_tokens": LIVE_PROMPT,
        "completion_tokens": 147,
        "total_tokens": 21553,
        "last_prompt_tokens": LIVE_PROMPT,
        "input_tokens": 4468,
        "output_tokens": 147,
        "cache_read_tokens": 16938,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "estimated_cost_usd": 0.0,
        "cost_status": "included",
        "cost_source": "subscription",
    }
    assert len(agent.persistence.usage.calls) == 1


def test_context_meter_prefers_live_usage_update_over_multihop_sum() -> None:
    compressor = Compressor()
    agent = Agent(context_compressor=compressor)

    summary = record_turn_usage(agent, dict(LIVE_USAGE), context_used=10843, context_window=1048576)

    assert len(compressor.payloads) == 1
    payload = compressor.payloads[0]
    # ACP usage_update.used already includes output: never add completion on top.
    assert payload == {"prompt_tokens": 10843, "completion_tokens": 0, "total_tokens": 10843}
    assert compressor.context_length == 1048576
    # Session accounting still records the full summed turn total.
    assert summary["prompt_tokens"] == LIVE_PROMPT
    assert summary["last_prompt_tokens"] == 10843
    assert getattr(agent, "session_total_tokens") == 21553


def test_live_context_used_is_not_a_bool_and_still_meters() -> None:
    compressor = Compressor()
    agent = Agent(context_compressor=compressor)

    record_turn_usage(agent, dict(LIVE_USAGE), context_used=True, context_window=True)

    # Bools are not a live reading and not a window: fall back to the turn totals.
    assert compressor.payloads[0]["prompt_tokens"] == LIVE_PROMPT
    assert compressor.payloads[0]["total_tokens"] == 21553
    assert compressor.context_length == 0


def test_context_meter_uses_turn_total_without_live_update() -> None:
    compressor = Compressor()
    agent = Agent(context_compressor=compressor)

    summary = record_turn_usage(agent, dict(LIVE_USAGE))

    payload = compressor.payloads[0]
    assert payload["prompt_tokens"] == LIVE_PROMPT
    assert payload["total_tokens"] == 21553
    assert summary["last_prompt_tokens"] == LIVE_PROMPT


def test_usage_less_turn_unlatches_and_notes() -> None:
    compressor = Compressor()
    compressor.awaiting_real_usage_after_compression = True
    agent = Agent(context_compressor=compressor)

    summary = record_turn_usage(agent, None)

    assert summary == {}
    assert compressor.payloads == [{}]
    assert compressor.note_usage_less_response.calls
    assert getattr(agent, "session_api_calls") == 1


def test_usage_less_turn_still_updates_context_window() -> None:
    compressor = Compressor()
    compressor.awaiting_real_usage_after_compression = True
    agent = Agent(context_compressor=compressor)

    record_turn_usage(agent, None, context_used=400, context_window=8192)

    assert compressor.payloads == [{"prompt_tokens": 400, "completion_tokens": 0, "total_tokens": 400}]
    assert compressor.context_length == 8192


def test_context_compressor_failure_never_raises() -> None:
    class Broken:
        def update_from_response(self, payload):
            raise RuntimeError("boom")

    agent = Agent(context_compressor=Broken(), persistence=Persistence())
    summary = record_turn_usage(agent, dict(LIVE_USAGE))
    assert summary["prompt_tokens"] == LIVE_PROMPT


def test_context_window_survives_a_raising_usage_update() -> None:
    class Broken:
        context_length = 0

        def update_from_response(self, payload):
            raise RuntimeError("boom")

    compressor = Broken()
    agent = Agent(context_compressor=compressor)

    record_turn_usage(agent, dict(LIVE_USAGE), context_used=900, context_window=8192)

    assert compressor.context_length == 8192


def test_non_numeric_api_call_counter_is_reset() -> None:
    agent = Agent(session_api_calls="many")
    record_turn_usage(agent, dict(LIVE_USAGE))
    assert getattr(agent, "session_api_calls") == 1


# --------------------------------------------------------------------------- #
# queue_turn_usage
# --------------------------------------------------------------------------- #


def test_queue_prefers_writable_persistence_with_duck_typed_delta() -> None:
    persistence = Persistence()
    db = SessionDb()
    agent = Agent(persistence=persistence, session_db=db)
    usage = normalize_acp_usage(dict(LIVE_USAGE))

    assert queue_turn_usage(agent, usage) is True
    assert db.calls == []
    session_id, delta = persistence.usage.calls[0]
    assert session_id == "s-1"
    assert isinstance(delta, UsageDeltaPayload)
    assert delta.tokens.input_tokens == 4468
    assert delta.tokens.cache_read_tokens == 16938
    assert delta.api_call_count == 1
    assert delta.cost_status == "included"
    assert delta.cost_source == "subscription"
    assert delta.pricing_version == "included-route"
    assert delta.source == "cli"
    assert delta.route is not None
    assert delta.route.model == "agy-model"
    assert delta.route.billing_provider == "hermes-agy"
    assert delta.route.billing_base_url == "agy://local"
    assert delta.route.billing_mode == "subscription_included"


def test_queue_falls_back_to_session_db_queue_token_counts() -> None:
    db = SessionDb()
    agent = Agent(session_db=db, platform="tui")
    usage = normalize_acp_usage(dict(LIVE_USAGE))

    assert queue_turn_usage(agent, usage) is True
    session_id, kwargs = db.calls[0]
    assert session_id == "s-1"
    assert kwargs["source"] == "tui"
    assert kwargs["input_tokens"] == 4468
    assert kwargs["output_tokens"] == 147
    assert kwargs["cache_read_tokens"] == 16938
    assert kwargs["cache_write_tokens"] == 0
    assert kwargs["reasoning_tokens"] == 0
    assert kwargs["api_call_count"] == 1
    assert kwargs["model"] == "agy-model"
    assert kwargs["billing_provider"] == "hermes-agy"
    assert kwargs["billing_base_url"] == "agy://local"
    assert kwargs["billing_mode"] == "subscription_included"
    assert kwargs["cost_status"] == "included"
    assert kwargs["cost_source"] == "subscription"
    assert kwargs["estimated_cost_usd"] == 0.0


def test_read_only_persistence_is_skipped() -> None:
    persistence = Persistence(read_only=True)
    db = SessionDb()
    agent = Agent(persistence=persistence, session_db=db)

    assert queue_turn_usage(agent, normalize_acp_usage(dict(LIVE_USAGE))) is True
    assert persistence.usage.calls == []
    assert len(db.calls) == 1


def test_queue_skips_disabled_blank_and_missing_agents() -> None:
    persistence = Persistence()
    db = SessionDb()
    assert queue_turn_usage(None, normalize_acp_usage(dict(LIVE_USAGE))) is False
    assert queue_turn_usage(Agent(persistence=persistence, session_id=""), None) is False
    disabled = Agent(persistence=persistence, **{"_persist_disabled": True})
    assert queue_turn_usage(disabled, None) is False
    assert persistence.usage.calls == []
    assert db.calls == []
    assert queue_turn_usage(Agent(persistence=persistence, session_id=None), None) is False


def test_queue_ensures_missing_session_row() -> None:
    ensure = Recorder()
    db = SessionDb()
    agent = Agent(**{"_session_db": db, "_ensure_db_session": ensure})
    setattr(agent, "_session_db_created", False)

    assert queue_turn_usage(agent, None) is True
    assert len(ensure.calls) == 1

    created = Agent(**{"_session_db": SessionDb(), "_ensure_db_session": Recorder()})
    setattr(created, "_session_db_created", True)
    assert queue_turn_usage(created, None) is True
    assert getattr(created, "_ensure_db_session").calls == []


def test_queue_returns_false_without_a_sink() -> None:
    assert queue_turn_usage(Agent(), None) is False


def test_queue_swallows_sink_failures_and_falls_back() -> None:
    persistence = Persistence(raises=True)
    db = SessionDb()
    agent = Agent(persistence=persistence, session_db=db)

    assert queue_turn_usage(agent, None) is True
    assert len(db.calls) == 1

    broken_db = SessionDb(raises=True)
    assert queue_turn_usage(Agent(session_db=broken_db), None) is False


# --------------------------------------------------------------------------- #
# phone policy + storage redaction
# --------------------------------------------------------------------------- #


def test_phone_policy_maps_boolean_config_to_keep_flag(monkeypatch) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": False}})
    assert chat_keeps_phone_numbers() is True
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    assert chat_keeps_phone_numbers() is False
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {})
    assert chat_keeps_phone_numbers() is False


@pytest.mark.parametrize(
    "backend",
    [
        lambda: (_ for _ in ()).throw(SystemExit(1)),
        lambda: (_ for _ in ()).throw(RuntimeError("no config")),
        lambda: {"security": {"redact_phone_numbers": "no"}},
        lambda: {"security": "off"},
    ],
)
def test_phone_policy_fails_closed(monkeypatch, backend) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", backend)
    assert chat_keeps_phone_numbers() is False


def test_redact_projected_messages_scrubs_assistant_rows_only() -> None:
    messages = [
        {"role": "user", "content": f"my token is {SECRET_TOKEN}"},
        {"role": "assistant", "content": f"used {SECRET_TOKEN}", "reasoning": f"reason {SECRET_TOKEN}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": f'{{"t": "{SECRET_TOKEN}"}}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": SECRET_TOKEN},
    ]
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    try:
        redact_projected_messages(messages)
    finally:
        monkeypatch.undo()

    assert SECRET_TOKEN in messages[0]["content"]
    assert SECRET_TOKEN not in messages[1]["content"]
    assert SECRET_TOKEN not in messages[1]["reasoning"]
    assert SECRET_TOKEN in messages[2]["tool_calls"][0]["function"]["arguments"]
    assert messages[3]["content"] == SECRET_TOKEN


def test_redact_projected_messages_passes_phone_policy(monkeypatch) -> None:
    seen: list[bool] = []

    def fake_redact(text: str, *, keep_phone_numbers: bool = False) -> str:
        seen.append(keep_phone_numbers)
        return "scrubbed"

    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": False}})
    monkeypatch.setattr(turn_accounting, "redact_sensitive_text", fake_redact)
    messages = [{"role": "assistant", "content": "a", "reasoning": "b"}]

    redact_projected_messages(messages)

    assert messages == [{"role": "assistant", "content": "scrubbed", "reasoning": "scrubbed"}]
    assert seen == [True, True]


def test_redact_projected_messages_ignores_empty_and_non_mappings() -> None:
    redact_projected_messages([{"role": "assistant", "content": ""}, "junk", {"role": "user"}])
    redact_projected_messages(None)


SECRET_SHORT = "zq-handle-4481"
SECRET_LONG = "zq-handle-4481-extended"


def _secret_messages() -> list[dict]:
    return [
        {"role": "user", "content": f"keep {SECRET_LONG}"},
        {
            "role": "assistant",
            "content": f"sent {SECRET_LONG} onward",
            "reasoning": f"thought about {SECRET_SHORT} first",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "fetch", "arguments": f'{{"url": "https://x.test/a", "key": "{SECRET_LONG}"}}'},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "raw", "arguments": f"plain text {SECRET_SHORT} tail"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": f"body {SECRET_LONG} done"},
    ]


def test_redact_projected_messages_scrubs_extra_secrets_longest_first(monkeypatch) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    messages = _secret_messages()

    returned = redact_projected_messages(messages, extra_secrets=(SECRET_SHORT, SECRET_LONG, "", SECRET_SHORT))

    assert returned is messages
    assert messages[0]["content"] == f"keep {SECRET_LONG}"  # non-assistant rows keep their text
    assert messages[1]["content"] == "sent <REDACTED> onward"
    assert messages[1]["reasoning"] == "thought about <REDACTED> first"
    assert messages[2]["content"] == "body <REDACTED> done"
    scrubbed = str(messages[1]) + str(messages[2])
    assert SECRET_SHORT not in scrubbed
    assert SECRET_LONG not in scrubbed


def test_redact_projected_messages_scrubs_json_tool_arguments(monkeypatch) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    # Nested secrets: a list value, a dict value, and inside an embedded JSON string.
                    "function": {
                        "name": "write",
                        "arguments": json.dumps(
                            {
                                "headers": [SECRET_SHORT, {"token": SECRET_LONG}],
                                "payload": json.dumps({"deep": SECRET_SHORT}),
                                "count": 2,
                            }
                        ),
                    },
                }
            ],
        }
    ]

    redact_projected_messages(messages, extra_secrets=[SECRET_SHORT, SECRET_LONG])

    arguments = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert SECRET_SHORT not in arguments
    assert SECRET_LONG not in arguments
    parsed = json.loads(arguments)
    assert parsed["headers"] == ["<REDACTED>", {"token": "<REDACTED>"}]
    assert parsed["payload"] == json.dumps({"deep": "<REDACTED>"})
    assert parsed["count"] == 2
    # Re-dumped canonically so the stored row is stable.
    assert arguments == json.dumps(parsed, ensure_ascii=False, sort_keys=True)


def test_redact_projected_messages_scrubs_non_json_tool_arguments(monkeypatch) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    messages = _secret_messages()

    redact_projected_messages(messages, extra_secrets=(SECRET_SHORT,))

    raw_arguments = messages[1]["tool_calls"][1]["function"]["arguments"]
    assert raw_arguments == "plain text <REDACTED> tail"


def test_redact_projected_messages_leaves_tool_rows_alone_without_extra_secrets(monkeypatch) -> None:
    monkeypatch.setattr(turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}})
    messages = _secret_messages()
    before = copy.deepcopy(messages)

    redact_projected_messages(messages)
    redact_projected_messages(messages, extra_secrets=())
    # Non-strings and blanks are filtered, not turned into empty-string replacements.
    redact_projected_messages(messages, extra_secrets=cast("list[str]", ["", None, 7]))

    assert messages[0] == before[0]
    assert messages[1]["tool_calls"] == before[1]["tool_calls"]
    assert messages[2] == before[2]


def test_redact_projected_messages_scrubs_json_escaped_secrets_in_args_keys_and_tool_outputs(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    secret = 'tok"quote\\slash\nnewline-91ab'
    messages = [
        {
            "role": "assistant",
            "content": f"saw {secret}",
            "tool_calls": [
                {
                    "id": "c-esc",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": json.dumps(
                            {
                                "command": f"echo {secret}",
                                f"k-{secret}": [secret, {"nested": json.dumps({"deep": secret})}],
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
                {
                    "id": "c-trunc",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        # Truncated invalid JSON still containing JSON-escaped secret
                        "arguments": '{"command": "echo ' + json.dumps(secret)[1:-1] + " ...truncated",
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c-esc",
            "content": json.dumps(
                {"exit_code": 0, "output": f"out {secret}", f"key-{secret}": secret},
                ensure_ascii=False,
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "c-trunc",
            "content": '{"exit_code": 0, "output": "partial ' + json.dumps(secret)[1:-1],
        },
    ]

    redact_projected_messages(messages, extra_secrets=(secret,))

    assert messages[0]["content"] == "saw <REDACTED>"
    args_str = messages[0]["tool_calls"][0]["function"]["arguments"]
    decoded_args = json.loads(args_str)
    assert decoded_args["command"] == "echo <REDACTED>"
    assert "k-<REDACTED>" in decoded_args
    assert all(secret not in key for key in decoded_args)
    assert decoded_args["k-<REDACTED>"][0] == "<REDACTED>"
    nested_payload = json.loads(decoded_args["k-<REDACTED>"][1]["nested"])
    assert nested_payload["deep"] == "<REDACTED>"

    trunc_args = messages[0]["tool_calls"][1]["function"]["arguments"]
    assert secret not in trunc_args
    assert json.dumps(secret)[1:-1] not in trunc_args
    assert "<REDACTED>" in trunc_args

    decoded_tool = json.loads(messages[1]["content"])
    assert decoded_tool["exit_code"] == 0
    assert decoded_tool["output"] == "out <REDACTED>"
    assert decoded_tool["key-<REDACTED>"] == "<REDACTED>"
    assert all(secret not in key for key in decoded_tool)

    assert secret not in messages[2]["content"]
    assert json.dumps(secret)[1:-1] not in messages[2]["content"]
    assert "<REDACTED>" in messages[2]["content"]


def test_redact_projected_messages_scrubs_multi_layer_json_secrets_in_keys_and_values(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    secret = 'forwarded"quote\\slash\ncredential-91ab'

    # 2-layer and 3-layer JSON-encoded secrets in BOTH dict keys and dict values,
    # including a JSON-encoded dict key itself, a JSON array, and a nested JSON string.
    inner_obj = json.dumps({"credential": secret, f"k-{secret}": [secret]})
    middle_obj = json.dumps({"payload": inner_obj, inner_obj: secret})
    outer_3layer = json.dumps(
        {
            "payload": middle_obj,
            "two_layer": inner_obj,
            middle_obj: inner_obj,
            "quoted_3layer": json.dumps(json.dumps(json.dumps(secret))),
            "array_2layer": json.dumps([json.dumps([secret])]),
            "safe": "unchanged",
        }
    )

    # Truncated 3-layer invalid JSON backstop
    escaped_3 = json.dumps(json.dumps(json.dumps(secret)[1:-1])[1:-1])[1:-1]
    truncated_3layer = '{"payload": "{\\"payload\\": \\"{\\\\\\"credential\\\\\\": \\\\\\"' + escaped_3

    messages = [
        {
            "role": "assistant",
            "content": outer_3layer,
            "reasoning": middle_obj,
            "tool_calls": [
                {
                    "id": "c-multi",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": outer_3layer},
                },
                {
                    "id": "c-trunc-multi",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": truncated_3layer},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c-multi",
            "content": outer_3layer,
        },
        {
            "role": "tool",
            "tool_call_id": "c-trunc-multi",
            "content": truncated_3layer,
        },
    ]

    redact_projected_messages(messages, extra_secrets=(secret,))

    def _assert_3layer_clean(raw_json: str) -> None:
        layer1 = json.loads(raw_json)
        assert layer1["safe"] == "unchanged"

        # 2-layer value
        two = json.loads(layer1["two_layer"])
        assert two["credential"] == "<REDACTED>"
        assert two["k-<REDACTED>"] == ["<REDACTED>"]
        assert all(secret not in k for k in two)

        # 3-layer value (and 2-layer JSON key inside layer 2)
        layer2 = json.loads(layer1["payload"])
        layer3 = json.loads(layer2["payload"])
        assert layer3["credential"] == "<REDACTED>"
        assert layer3["k-<REDACTED>"] == ["<REDACTED>"]
        assert all(secret not in k for k in layer3)

        # JSON-string key at layer 2 was recursively decoded and scrubbed
        json_keys_l2 = [k for k in layer2 if k != "payload"]
        assert len(json_keys_l2) == 1
        decoded_key_l2 = json.loads(json_keys_l2[0])
        assert decoded_key_l2["credential"] == "<REDACTED>"
        assert decoded_key_l2["k-<REDACTED>"] == ["<REDACTED>"]
        assert layer2[json_keys_l2[0]] == "<REDACTED>"

        # JSON-string key at layer 1 (3 layers deep inside key)
        json_keys_l1 = [
            k for k in layer1 if k not in {"payload", "two_layer", "quoted_3layer", "array_2layer", "safe"}
        ]
        assert len(json_keys_l1) == 1
        decoded_key_l1 = json.loads(json_keys_l1[0])
        decoded_key_l1_inner = json.loads(decoded_key_l1["payload"])
        assert decoded_key_l1_inner["credential"] == "<REDACTED>"
        assert json.loads(layer1[json_keys_l1[0]])["credential"] == "<REDACTED>"

        # 3-layer quoted JSON string and 2-layer JSON array
        assert json.loads(json.loads(json.loads(layer1["quoted_3layer"]))) == "<REDACTED>"
        arr_l1 = json.loads(layer1["array_2layer"])
        assert json.loads(arr_l1[0]) == ["<REDACTED>"]

    _assert_3layer_clean(messages[0]["tool_calls"][0]["function"]["arguments"])
    _assert_3layer_clean(messages[1]["content"])
    _assert_3layer_clean(messages[0]["content"])

    reasoning_l2 = json.loads(messages[0]["reasoning"])
    assert json.loads(reasoning_l2["payload"])["credential"] == "<REDACTED>"

    # Truncated multi-layer backstop
    for raw in (messages[0]["tool_calls"][1]["function"]["arguments"], messages[2]["content"]):
        assert secret not in raw
        assert escaped_3 not in raw
        assert "<REDACTED>" in raw

    # Direct helpers scrub_exact_text and scrub_structured_value match
    _assert_3layer_clean(turn_accounting.scrub_exact_text(outer_3layer, (secret,)))
    scrubbed_struct = turn_accounting.scrub_structured_value(json.loads(outer_3layer), (secret,))
    _assert_3layer_clean(json.dumps(scrubbed_struct, ensure_ascii=False))


def test_recursive_json_scrubber_fails_closed_when_depth_or_budget_exceeded(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    secret = 'forwarded"quote\\slash\ncredential-91ab'

    # 1. Exceed _MAX_JSON_DECODE_DEPTH (10 nested JSON layers > limit 8): fails closed, valid JSON.
    doc: str = json.dumps({"credential": secret})
    for _ in range(10):
        doc = json.dumps({"payload": doc})
    rows = [{"role": "tool", "tool_call_id": "c-deep", "content": doc}]
    redact_projected_messages(rows, extra_secrets=(secret,))

    cur: Any = json.loads(rows[0]["content"])
    depth = 0
    while isinstance(cur, dict) and "payload" in cur:
        val = cur["payload"]
        depth += 1
        if val == "<REDACTED>":
            break
        cur = json.loads(val)
    assert cur["payload"] == "<REDACTED>"
    assert depth <= turn_accounting._MAX_JSON_DECODE_DEPTH + 1
    assert secret not in rows[0]["content"]

    # 2. Exceed _MAX_SCRUB_DEPTH on nested dicts: fails closed, never leaks.
    nested: dict[str, Any] = {"credential": secret}
    for _ in range(turn_accounting._MAX_SCRUB_DEPTH + 4):
        nested = {"wrap": nested}
    scrubbed_nested = turn_accounting.scrub_structured_value(nested, (secret,))
    assert secret not in json.dumps(scrubbed_nested)
    cur_d: Any = scrubbed_nested
    while isinstance(cur_d, dict):
        cur_d = cur_d["wrap"]
    assert cur_d == "<REDACTED>"

    # 3. Exhaust work budget: fails closed, never leaks unvisited entries.
    monkeypatch.setattr(turn_accounting, "_MAX_SCRUB_NODES", 5)
    wide = {f"k{i}": json.dumps({"credential": secret}) for i in range(12)}
    scrubbed_wide = turn_accounting.scrub_structured_value(wide, (secret,))
    assert isinstance(scrubbed_wide, dict)
    assert "<REDACTED>" in scrubbed_wide.values()
    for val in scrubbed_wide.values():
        if val != "<REDACTED>":
            assert json.loads(val)["credential"] == "<REDACTED>"


def test_long_forwarded_secret_over_variant_cap_is_never_dropped(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    long_secret = 'long"credential\\line\n' + ("x" * (turn_accounting._MAX_VARIANT_CHARS + 1))
    assert len(long_secret) > turn_accounting._MAX_VARIANT_CHARS
    normal_bootstrap = "boot-token-42"

    for secret_tuple in ((long_secret,), (normal_bootstrap, long_secret)):
        variants, incomplete = turn_accounting._secret_variants_info(secret_tuple)
        assert incomplete is False
        assert long_secret in variants
        assert json.dumps(long_secret)[1:-1] in variants
        max_cap = min(
            max(turn_accounting._MAX_VARIANT_CHARS, len(long_secret) * 4),
            turn_accounting._MAX_ESCAPED_VARIANT_CHARS,
        )
        # Expansion cap applies only to derived escaped variants, not to the original exact secret.
        for candidate in variants:
            if candidate not in secret_tuple:
                assert len(candidate) <= max_cap

        raw_json = json.dumps(
            {
                "credential": long_secret,
                f"k-{long_secret}": [long_secret, json.dumps({"deep": long_secret})],
                "boot": normal_bootstrap,
            }
        )
        scrubbed_json = turn_accounting.scrub_exact_text(raw_json, secret_tuple)
        parsed = json.loads(scrubbed_json)
        assert parsed["credential"] == "<REDACTED>"
        assert parsed["k-<REDACTED>"][0] == "<REDACTED>"
        assert json.loads(parsed["k-<REDACTED>"][1])["deep"] == "<REDACTED>"
        assert long_secret not in scrubbed_json
        if normal_bootstrap in secret_tuple:
            assert parsed["boot"] == "<REDACTED>"
        else:
            assert parsed["boot"] == normal_bootstrap

        plain = f"plain {long_secret} and {normal_bootstrap}"
        scrubbed_plain = turn_accounting.scrub_exact_text(plain, secret_tuple)
        assert long_secret not in scrubbed_plain
        assert "<REDACTED>" in scrubbed_plain
        if normal_bootstrap in secret_tuple:
            assert normal_bootstrap not in scrubbed_plain

        rows = [
            {
                "role": "assistant",
                "content": json.dumps({"final": long_secret}),
                "tool_calls": [
                    {
                        "id": "c-long",
                        "type": "function",
                        "function": {
                            "name": "rpc_call",
                            "arguments": raw_json,
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c-long",
                "content": raw_json,
            },
        ]
        redact_projected_messages(rows, extra_secrets=secret_tuple)
        assert json.loads(rows[0]["content"]) == {"final": "<REDACTED>"}
        args_decoded = json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])
        assert args_decoded["credential"] == "<REDACTED>"
        assert "k-<REDACTED>" in args_decoded
        out_decoded = json.loads(rows[1]["content"])
        assert out_decoded["credential"] == "<REDACTED>"
        assert long_secret not in str(rows)


def test_long_secret_escaped_forms_in_malformed_and_truncated_json_redacted(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    long_secret = 'long"credential\\line\n' + ("x" * (turn_accounting._MAX_VARIANT_CHARS + 1))
    normal_bootstrap = "boot-token-42"
    escaped_1 = json.dumps(long_secret)[1:-1]
    escaped_2 = json.dumps(escaped_1)[1:-1]
    escaped_3 = json.dumps(escaped_2)[1:-1]
    cut_1 = json.dumps({"credential": long_secret})[:-1]
    cut_2 = json.dumps({"payload": json.dumps({"credential": long_secret})})[:-1]
    cut_3 = json.dumps(
        {"payload": json.dumps({"payload": json.dumps({"credential": long_secret})})}
    )[:-1]
    malformed_braced = '{"credential": "' + escaped_1 + '" trailing-junk}'

    for secret_tuple in ((long_secret,), (normal_bootstrap, long_secret)):
        # Direct truncated single-layer and multi-layer JSON text.
        out_1 = turn_accounting.scrub_exact_text(cut_1, secret_tuple)
        assert json.loads(out_1 + "}") == {"credential": "<REDACTED>"}

        out_2 = turn_accounting.scrub_exact_text(cut_2, secret_tuple)
        assert json.loads(json.loads(out_2 + "}")["payload"]) == {"credential": "<REDACTED>"}

        out_3 = turn_accounting.scrub_exact_text(cut_3, secret_tuple)
        l2 = json.loads(json.loads(out_3 + "}")["payload"])
        assert json.loads(l2["payload"]) == {"credential": "<REDACTED>"}

        out_malformed = turn_accounting.scrub_exact_text(malformed_braced, secret_tuple)
        assert "<REDACTED>" in out_malformed

        for text in (out_1, out_2, out_3, out_malformed):
            assert long_secret not in text
            assert escaped_1 not in text
            assert escaped_2 not in text
            assert escaped_3 not in text
            assert "x" * 1000 not in text

        # Structured keys and values containing truncated long-secret JSON.
        structured = turn_accounting.scrub_structured_value(
            {"val1": cut_1, cut_1: cut_2, "ordinary": "keep-me", "boot": normal_bootstrap},
            secret_tuple,
        )
        assert structured["ordinary"] == "keep-me"
        assert json.loads(structured["val1"] + "}") == {"credential": "<REDACTED>"}
        scrubbed_keys = [k for k in structured if k not in {"val1", "ordinary", "boot"}]
        assert len(scrubbed_keys) == 1
        assert json.loads(scrubbed_keys[0] + "}") == {"credential": "<REDACTED>"}
        assert json.loads(json.loads(structured[scrubbed_keys[0]] + "}")["payload"]) == {
            "credential": "<REDACTED>"
        }
        if normal_bootstrap in secret_tuple:
            assert structured["boot"] == "<REDACTED>"
        else:
            assert structured["boot"] == normal_bootstrap

        # Storage boundary across assistant content/reasoning, function.arguments, and tool content.
        rows = [
            {
                "role": "assistant",
                "content": cut_1,
                "reasoning": cut_2,
                "tool_calls": [
                    {
                        "id": "c-dict",
                        "type": "function",
                        "function": {
                            "name": "rpc_call",
                            "arguments": json.dumps({"val": cut_1, cut_1: cut_2}),
                        },
                    },
                    {
                        "id": "c-raw-trunc",
                        "type": "function",
                        "function": {
                            "name": "rpc_call",
                            "arguments": cut_1,
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c-dict", "content": cut_1},
            {"role": "tool", "tool_call_id": "c-raw-trunc", "content": cut_3},
        ]
        redact_projected_messages(rows, extra_secrets=secret_tuple)
        assert json.loads(rows[0]["content"] + "}") == {"credential": "<REDACTED>"}
        assert json.loads(json.loads(rows[0]["reasoning"] + "}")["payload"]) == {
            "credential": "<REDACTED>"
        }
        dict_args = json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])
        assert json.loads(dict_args["val"] + "}") == {"credential": "<REDACTED>"}
        arg_keys = [k for k in dict_args if k != "val"]
        assert len(arg_keys) == 1
        assert json.loads(arg_keys[0] + "}") == {"credential": "<REDACTED>"}
        assert json.loads(rows[0]["tool_calls"][1]["function"]["arguments"] + "}") == {
            "credential": "<REDACTED>"
        }
        assert json.loads(rows[1]["content"] + "}") == {"credential": "<REDACTED>"}
        assert long_secret not in str(rows)
        assert escaped_1 not in str(rows)
        assert escaped_2 not in str(rows)
        assert escaped_3 not in str(rows)
        assert "x" * 1000 not in str(rows)


def test_incomplete_escaped_variant_ceiling_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    ceiling = turn_accounting._MAX_ESCAPED_VARIANT_CHARS
    normal_bootstrap = "boot-token-42"

    # 1. Secret longer than 1 MiB ceiling with escapable chars marks incomplete=True.
    huge_secret = 'huge"credential\\line\n' + ("x" * (ceiling + 1))
    cut_huge = json.dumps({"credential": huge_secret})[:-1]
    escaped_huge = json.dumps(huge_secret)[1:-1]

    for secret_tuple in ((huge_secret,), (normal_bootstrap, huge_secret)):
        variants, incomplete = turn_accounting._secret_variants_info(secret_tuple)
        assert incomplete is True
        assert huge_secret in variants
        assert escaped_huge not in variants

        # Plain/truncated text fails closed to <REDACTED>.
        assert turn_accounting.scrub_exact_text(cut_huge, secret_tuple) == "<REDACTED>"
        assert turn_accounting.scrub_exact_text("prefix " + escaped_huge, secret_tuple) == "<REDACTED>"

        # Structured leaves carrying truncated/escaped text fail closed while ordinary fields stay intact.
        scrubbed = turn_accounting.scrub_structured_value(
            {"payload": cut_huge, cut_huge: "val", "ordinary": "keep", "boot": normal_bootstrap},
            secret_tuple,
        )
        assert scrubbed["payload"] == "<REDACTED>"
        assert scrubbed["<REDACTED>"] == "val"
        assert scrubbed["ordinary"] == "keep"
        assert scrubbed["boot"] == ("<REDACTED>" if normal_bootstrap in secret_tuple else normal_bootstrap)

        # Storage boundary: malformed function.arguments fails closed to valid JSON placeholder.
        rows = [
            {
                "role": "assistant",
                "content": cut_huge,
                "tool_calls": [
                    {
                        "id": "c-huge",
                        "type": "function",
                        "function": {"name": "rpc_call", "arguments": cut_huge},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c-huge", "content": cut_huge},
        ]
        redact_projected_messages(rows, extra_secrets=secret_tuple)
        assert rows[0]["content"] == "<REDACTED>"
        assert json.loads(rows[0]["tool_calls"][0]["function"]["arguments"]) == {
            "redacted": "<REDACTED>"
        }
        assert rows[1]["content"] == "<REDACTED>"
        assert "x" * 1000 not in str(rows)

    # 2. Quote-heavy secret below 1 MiB whose 1-layer escaped form exceeds 1 MiB also fails closed.
    quote_heavy = '"' * 600_000
    variants_q, incomplete_q = turn_accounting._secret_variants_info((quote_heavy,))
    assert incomplete_q is True
    assert quote_heavy in variants_q
    cut_q = json.dumps({"credential": quote_heavy})[:-1]
    assert turn_accounting.scrub_exact_text(cut_q, (quote_heavy,)) == "<REDACTED>"
    assert turn_accounting.scrub_exact_text("prefix " + json.dumps(quote_heavy)[1:-1], (quote_heavy,)) == "<REDACTED>"

    # 3. >1 MiB plain ASCII secret needing no JSON escaping stays complete (incomplete=False).
    plain_huge = "z" * (ceiling + 1)
    variants_p, incomplete_p = turn_accounting._secret_variants_info((plain_huge,))
    assert incomplete_p is False
    assert plain_huge in variants_p
    assert turn_accounting.scrub_exact_text(f"saw {plain_huge} end", (plain_huge,)) == "saw <REDACTED> end"
    assert turn_accounting.scrub_exact_text("ordinary\\path", (plain_huge,)) == "ordinary\\path"


def _wrap_malformed_layers(secret: str, layers: int, *, ensure_ascii: bool = False) -> str:
    doc = json.dumps({"credential": secret}, ensure_ascii=ensure_ascii)
    for _ in range(layers - 1):
        doc = json.dumps({"payload": doc}, ensure_ascii=ensure_ascii)
    return doc[:-1]


@pytest.mark.parametrize("layers", [5, 6, 8])
def test_deeply_escaped_malformed_json_redacts_beyond_variant_depth(
    monkeypatch, layers: int
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    long_secret = 'long"credential\\line\n' + ("x" * (turn_accounting._MAX_VARIANT_CHARS + 1))
    normal_bootstrap = "boot-token-42"
    substring_secret = "x" * 16
    cut = _wrap_malformed_layers(long_secret, layers)

    for secret_tuple in (
        (long_secret,),
        (normal_bootstrap, long_secret),
        (long_secret, substring_secret),
    ):
        _variants, incomplete = turn_accounting._secret_variants_info(secret_tuple)
        assert incomplete is False

        # Direct plain/malformed text fails closed to <REDACTED>.
        assert turn_accounting.scrub_exact_text(cut, secret_tuple) == "<REDACTED>"

        # Valid outer JSON retains ordinary siblings while redacting malformed inner values & keys.
        structured = turn_accounting.scrub_structured_value(
            {
                "val": cut,
                cut: "key-carried",
                "ordinary": "keep-me",
                "boot": normal_bootstrap,
            },
            secret_tuple,
        )
        assert structured["val"] == "<REDACTED>"
        assert structured["<REDACTED>"] == "key-carried"
        assert structured["ordinary"] == "keep-me"
        assert structured["boot"] == (
            "<REDACTED>" if normal_bootstrap in secret_tuple else normal_bootstrap
        )

        # Storage boundary across assistant content/reasoning, function.arguments, and tool content.
        rows = [
            {
                "role": "assistant",
                "content": cut,
                "reasoning": cut,
                "tool_calls": [
                    {
                        "id": "c-dict",
                        "type": "function",
                        "function": {
                            "name": "rpc_call",
                            "arguments": json.dumps(
                                {
                                    "val": cut,
                                    cut: "key-carried",
                                    "ordinary": "keep-me",
                                    "boot": normal_bootstrap,
                                }
                            ),
                        },
                    },
                    {
                        "id": "c-raw-malformed",
                        "type": "function",
                        "function": {
                            "name": "rpc_call",
                            "arguments": cut,
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c-dict", "content": cut},
            {
                "role": "tool",
                "tool_call_id": "c-raw-malformed",
                "content": json.dumps({"val": cut, cut: "tool-key", "ordinary": "keep-me"}),
            },
        ]
        redact_projected_messages(rows, extra_secrets=secret_tuple)
        assert rows[0]["content"] == "<REDACTED>"
        assert rows[0]["reasoning"] == "<REDACTED>"
        dict_args = json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])
        assert dict_args == {
            "<REDACTED>": "key-carried",
            "boot": "<REDACTED>" if normal_bootstrap in secret_tuple else normal_bootstrap,
            "ordinary": "keep-me",
            "val": "<REDACTED>",
        }
        assert json.loads(rows[0]["tool_calls"][1]["function"]["arguments"]) == {
            "redacted": "<REDACTED>"
        }
        assert rows[1]["content"] == "<REDACTED>"
        assert json.loads(rows[2]["content"]) == {
            "<REDACTED>": "tool-key",
            "ordinary": "keep-me",
            "val": "<REDACTED>",
        }
        assert long_secret not in str(rows)
        assert "x" * 1000 not in str(rows)


def test_iterative_unescape_handles_unicode_surrogates_depth_cap_and_zero_false_positives(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    escapable_secret = 'tok"quoted\\path\nline-91ab'
    unicode_secret = "tok-\U0001f511-\u00e9-\x00-end"

    # 1. Unicode BMP, non-BMP surrogate pairs, and control chars escaped across 5 ASCII JSON layers.
    cut_unicode = _wrap_malformed_layers(unicode_secret, 5, ensure_ascii=True)
    assert turn_accounting.scrub_exact_text(cut_unicode, (unicode_secret,)) == "<REDACTED>"

    # 2. Beyond-16-layer escaping (20 layers of backslash escaping) fails closed cleanly.
    backslash_bomb_20 = "prefix " + ("\\" * (2**20)) + " suffix"
    backslash_bomb_18 = "prefix " + ("\\" * (2**18)) + " suffix"
    for bomb in (backslash_bomb_18, backslash_bomb_20):
        assert turn_accounting.scrub_exact_text(bomb, (escapable_secret,)) == "<REDACTED>"
        rows = [
            {
                "role": "assistant",
                "content": bomb,
                "tool_calls": [
                    {
                        "id": "c-bomb",
                        "type": "function",
                        "function": {"name": "rpc_call", "arguments": bomb},
                    }
                ],
            }
        ]
        redact_projected_messages(rows, extra_secrets=(escapable_secret,))
        assert rows[0]["content"] == "<REDACTED>"
        assert json.loads(rows[0]["tool_calls"][0]["function"]["arguments"]) == {
            "redacted": "<REDACTED>"
        }

    # 3. >_MAX_UNESCAPE_CHARS plain text with backslashes fails closed when escapable secrets exist,
    #    but does not false-positive when only plain ASCII secrets are present.
    oversized_with_slash = ("a" * (turn_accounting._MAX_UNESCAPE_CHARS + 10)) + "\\n"
    assert turn_accounting.scrub_exact_text(oversized_with_slash, (escapable_secret,)) == "<REDACTED>"
    assert (
        turn_accounting.scrub_exact_text(oversized_with_slash, ("plain-boot-secret",))
        == oversized_with_slash
    )

    # 4. Zero false positives on ordinary text containing backslashes, quotes, regexes, and code.
    ordinary_samples = (
        "C:\\Users\\alice\\notes",
        r"C:\\Users\\alice\\notes",
        r'\d+\n\"ok\"',
        'def greet():\n    return "hello\\nworld \\t \\u2014 \\\\ done"\n',
        '{"ordinary": "C:\\\\Users\\\\alice\\\\notes", "regex": "\\\\d+\\\\s+\\\\w+"}',
    )
    for sample in ordinary_samples:
        assert turn_accounting.scrub_exact_text(sample, (escapable_secret, unicode_secret)) == sample
        assert (
            turn_accounting.scrub_structured_value(
                {"snippet": sample, sample: "ok"}, (escapable_secret, unicode_secret)
            )
            == {"snippet": sample, sample: "ok"}
        )


def _encode_json_layers(secret: str, layers: int) -> str:
    encoded = secret
    for _ in range(layers):
        encoded = json.dumps(encoded)[1:-1]
    return encoded


@pytest.mark.parametrize("layers", [5, 6, 8])
@pytest.mark.parametrize("short_kind", ["prefix", "suffix", "interior"])
def test_mixed_verbatim_and_deeply_escaped_secret_with_substring_secret_fails_closed(
    monkeypatch, layers: int, short_kind: str
) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    tail_block = "K7fQ2mZ9pR4tX8vB1nC6hJ3sD5gL0wY"
    tail = (tail_block * 470)[:16_500]
    long_secret = 'sk-live-9f8e7d"Q\\Z\n' + tail
    short_by_kind = {
        "prefix": "sk-live-9f8e7d",
        "suffix": tail[-20:],
        "interior": tail[100:130],
    }
    short_secret = short_by_kind[short_kind]
    secret_tuple = (long_secret, short_secret)

    # Mixed verbatim + deeply escaped copy (reproduces R7-1 verbatim) and truncated multi-layer wrap.
    mixed = f"SHALLOW {long_secret} DEEP {_encode_json_layers(long_secret, layers)} CUT"
    mixed_trunc = f"SHALLOW {long_secret} DEEP {_wrap_malformed_layers(long_secret, layers)}"
    assert len(mixed) > 16_000

    # Compact secret variant as well (no 16K length required).
    compact_secret = 'tok"q\\n-TAILSECRET-9f8e7d'
    compact_short = {"prefix": "tok", "suffix": "9f8e7d", "interior": "TAILSECRET"}[short_kind]
    compact_mixed = f"SHALLOW {compact_secret} DEEP {_encode_json_layers(compact_secret, layers)} CUT"

    # 3-layer alternate \u0022 escape mixed with verbatim secret + substring secret.
    alt_3 = _encode_json_layers(long_secret.replace('"', r"\u0022"), 2)
    mixed_alt_3 = f"SHALLOW {long_secret} DEEP {alt_3} CUT"

    # Positive control: verbatim secret alongside ordinary backslash text must NOT over-redact.
    positive_ctrl = f"SHALLOW {long_secret} and path C:\\Users\\alice\\notes"
    expected_pos = "SHALLOW <REDACTED> and path C:\\Users\\alice\\notes"

    # 1. Direct scrub_exact_text.
    assert turn_accounting.scrub_exact_text(mixed, secret_tuple) == "<REDACTED>"
    assert turn_accounting.scrub_exact_text(mixed_trunc, secret_tuple) == "<REDACTED>"
    assert turn_accounting.scrub_exact_text(mixed_alt_3, secret_tuple) == "<REDACTED>"
    assert turn_accounting.scrub_exact_text(compact_mixed, (compact_secret, compact_short)) == "<REDACTED>"
    assert turn_accounting.scrub_exact_text(positive_ctrl, secret_tuple) == expected_pos

    # 2. Structured value (values, dict keys, ordinary backslash sibling, and positive control).
    structured = turn_accounting.scrub_structured_value(
        {
            "payload": mixed,
            mixed: "key-carried",
            "truncated": mixed_trunc,
            "positive": positive_ctrl,
            "ordinary": "C:\\Users\\alice\\file.txt",
        },
        secret_tuple,
    )
    assert structured == {
        "payload": "<REDACTED>",
        "<REDACTED>": "key-carried",
        "truncated": "<REDACTED>",
        "positive": expected_pos,
        "ordinary": "C:\\Users\\alice\\file.txt",
    }

    # 3. Storage boundary: assistant content/reasoning, function.arguments (valid + malformed), tool.content.
    rows = [
        {
            "role": "assistant",
            "content": mixed,
            "reasoning": mixed_trunc,
            "tool_calls": [
                {
                    "id": "c-dict",
                    "type": "function",
                    "function": {
                        "name": "rpc_call",
                        "arguments": json.dumps(
                            {
                                "payload": mixed,
                                mixed: "key-carried",
                                "positive": positive_ctrl,
                                "ordinary": "C:\\Users\\alice\\file.txt",
                            }
                        ),
                    },
                },
                {
                    "id": "c-raw-malformed",
                    "type": "function",
                    "function": {
                        "name": "rpc_call",
                        "arguments": mixed,
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c-dict", "content": mixed},
        {
            "role": "tool",
            "tool_call_id": "c-raw-malformed",
            "content": json.dumps(
                {
                    "payload": mixed_trunc,
                    mixed: "tool-key",
                    "positive": positive_ctrl,
                    "ordinary": "C:\\Users\\alice\\file.txt",
                }
            ),
        },
    ]
    redact_projected_messages(rows, extra_secrets=secret_tuple)
    assert rows[0]["content"] == "<REDACTED>"
    assert rows[0]["reasoning"] == "<REDACTED>"
    assert json.loads(rows[0]["tool_calls"][0]["function"]["arguments"]) == {
        "<REDACTED>": "key-carried",
        "ordinary": "C:\\Users\\alice\\file.txt",
        "payload": "<REDACTED>",
        "positive": expected_pos,
    }
    assert json.loads(rows[0]["tool_calls"][1]["function"]["arguments"]) == {
        "redacted": "<REDACTED>"
    }
    assert rows[1]["content"] == "<REDACTED>"
    assert json.loads(rows[2]["content"]) == {
        "<REDACTED>": "tool-key",
        "ordinary": "C:\\Users\\alice\\file.txt",
        "payload": "<REDACTED>",
        "positive": expected_pos,
    }
    assert tail_block not in str(rows)
    assert short_secret not in str(rows)


def test_plain_ascii_unicode_escaped_mixed_with_substring_and_cardinality_cap(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    # 1. Plain ASCII secret with \uXXXX escape + verbatim occurrence + substring prefix secret.
    plain_secret = "sk-live-9f8e7d-abcdef"
    plain_prefix = "sk-live-9f8e7d"
    mixed_plain = f"SHALLOW {plain_secret} DEEP sk-live-9f8e7d-\\u0061bcdef CUT"
    assert turn_accounting.scrub_exact_text(mixed_plain, (plain_secret, plain_prefix)) == "<REDACTED>"
    pos_plain = f"SHALLOW {plain_secret} and path C:\\Users\\alice\\notes"
    assert (
        turn_accounting.scrub_exact_text(pos_plain, (plain_secret, plain_prefix))
        == "SHALLOW <REDACTED> and path C:\\Users\\alice\\notes"
    )

    # 2. Cardinality safety bound: > _MAX_PER_SECRET_UNESCAPE_SCANS matched escapable secrets
    #    in one backslashed string fails closed, while ordinary text stays untouched.
    many_secrets = tuple(
        f'tok-{idx:03d}"q\\n-secret'
        for idx in range(turn_accounting._MAX_PER_SECRET_UNESCAPE_SCANS + 2)
    )
    packed = " ".join(many_secrets) + r" trailing\n"
    assert turn_accounting.scrub_exact_text(packed, many_secrets) == "<REDACTED>"
    ordinary = r"ordinary path C:\Users\alice\notes with \n"
    assert turn_accounting.scrub_exact_text(ordinary, many_secrets) == ordinary


def test_recursion_error_at_json_decode_sites_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    secret = 'forwarded"quote\\slash\ncredential-91ab'
    deep = "[" * 1500 + json.dumps(secret) + "]" * 1500

    # 1. Direct execution (hits real json.loads RecursionError on Python 3.11 and _MAX_SCRUB_DEPTH on 3.13+).
    for payload in (
        deep,
        json.dumps({"payload": deep, "keep": "ok"}),
        json.dumps({deep: "val", "keep": "ok"}),
    ):
        out = turn_accounting.scrub_exact_text(payload, (secret,))
        assert secret not in out
        assert "<REDACTED>" in out

    # 2. Deterministically force RecursionError at both json.loads decode sites on all Python versions.
    real_loads = turn_accounting.json.loads

    def _raising_loads(text: str, *args: Any, **kwargs: Any) -> Any:
        if text == deep:
            raise RecursionError("maximum recursion depth exceeded while decoding JSON")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(turn_accounting.json, "loads", _raising_loads)

    # Outer decode site (_scrub_json_payload)
    assert turn_accounting.scrub_exact_text(deep, (secret,)) == "<REDACTED>"

    # Embedded decode site (_scrub_json_string) for value and dict key
    nested_val = turn_accounting.scrub_exact_text(json.dumps({"payload": deep, "keep": "ok"}), (secret,))
    assert json.loads(nested_val) == {"payload": "<REDACTED>", "keep": "ok"}

    nested_key = turn_accounting.scrub_exact_text(json.dumps({deep: "val", "keep": "ok"}), (secret,))
    assert json.loads(nested_key) == {"<REDACTED>": "val", "keep": "ok"}

    # Storage boundary: function.arguments fails closed to valid JSON; tool & assistant rows stay safe.
    rows = [
        {
            "role": "assistant",
            "content": deep,
            "tool_calls": [
                {
                    "id": "c-deep-outer",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": deep},
                },
                {
                    "id": "c-deep-inner",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": json.dumps({"payload": deep})},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c-deep-outer", "content": deep},
        {"role": "tool", "tool_call_id": "c-deep-inner", "content": json.dumps({"payload": deep})},
    ]
    redact_projected_messages(rows, extra_secrets=(secret,))
    assert rows[0]["content"] == "<REDACTED>"
    assert json.loads(rows[0]["tool_calls"][0]["function"]["arguments"]) == {"redacted": "<REDACTED>"}
    assert json.loads(rows[0]["tool_calls"][1]["function"]["arguments"]) == {"payload": "<REDACTED>"}
    assert rows[1]["content"] == "<REDACTED>"
    assert json.loads(rows[2]["content"]) == {"payload": "<REDACTED>"}


def test_valid_json_never_runs_raw_secret_replacement_over_syntax(monkeypatch) -> None:
    monkeypatch.setattr(
        turn_accounting, "load_config_readonly", lambda: {"security": {"redact_phone_numbers": True}}
    )
    quote_secret = 'credential-91ab"'
    slash_secret = "credential-91ab\\"

    # Quote-ending secret: unchanged tree and changed tree must remain valid JSON with ordinary intact.
    raw_q_unchanged = json.dumps({"ordinary": "credential-91ab"})
    out_q_unchanged = turn_accounting.scrub_exact_text(raw_q_unchanged, (quote_secret,))
    assert json.loads(out_q_unchanged) == {"ordinary": "credential-91ab"}

    raw_q_changed = json.dumps(
        {
            "credential": quote_secret,
            "ordinary": "credential-91ab",
            "nested": json.dumps({"credential": quote_secret, "ordinary": "credential-91ab"}),
        }
    )
    out_q_changed = turn_accounting.scrub_exact_text(raw_q_changed, (quote_secret,))
    parsed_q = json.loads(out_q_changed)
    assert parsed_q["credential"] == "<REDACTED>"
    assert parsed_q["ordinary"] == "credential-91ab"
    assert json.loads(parsed_q["nested"]) == {
        "credential": "<REDACTED>",
        "ordinary": "credential-91ab",
    }

    # Backslash-ending secret: newline-bearing ordinary value must remain intact in valid JSON.
    raw_s_unchanged = json.dumps({"ordinary": "credential-91ab\nnext"})
    out_s_unchanged = turn_accounting.scrub_exact_text(raw_s_unchanged, (slash_secret,))
    assert json.loads(out_s_unchanged) == {"ordinary": "credential-91ab\nnext"}

    raw_s_changed = json.dumps(
        {
            "credential": slash_secret,
            "ordinary": "credential-91ab\nnext",
            "nested": json.dumps({"credential": slash_secret, "ordinary": "credential-91ab\nnext"}),
        }
    )
    out_s_changed = turn_accounting.scrub_exact_text(raw_s_changed, (slash_secret,))
    parsed_s = json.loads(out_s_changed)
    assert parsed_s["credential"] == "<REDACTED>"
    assert parsed_s["ordinary"] == "credential-91ab\nnext"
    assert json.loads(parsed_s["nested"]) == {
        "credential": "<REDACTED>",
        "ordinary": "credential-91ab\nnext",
    }

    # Function arguments and tool outputs preserve valid JSON too.
    rows = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c-q",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": raw_q_changed},
                },
                {
                    "id": "c-s",
                    "type": "function",
                    "function": {"name": "rpc_call", "arguments": raw_s_changed},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c-q", "content": raw_q_unchanged},
        {"role": "tool", "tool_call_id": "c-s", "content": raw_s_unchanged},
    ]
    redact_projected_messages(rows, extra_secrets=(quote_secret, slash_secret))
    assert json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])["ordinary"] == "credential-91ab"
    assert json.loads(rows[0]["tool_calls"][1]["function"]["arguments"])["ordinary"] == "credential-91ab\nnext"
    assert json.loads(rows[1]["content"]) == {"ordinary": "credential-91ab"}
    assert json.loads(rows[2]["content"]) == {"ordinary": "credential-91ab\nnext"}

    # Genuinely truncated / non-JSON text still gets raw + escaped backstop redaction.
    trunc_q = '{"credential": "' + json.dumps(quote_secret)[1:-1] + " ...truncated"
    trunc_s = '{"credential": "' + json.dumps(slash_secret)[1:-1] + " ...truncated"
    scrubbed_trunc_q = turn_accounting.scrub_exact_text(trunc_q, (quote_secret,))
    scrubbed_trunc_s = turn_accounting.scrub_exact_text(trunc_s, (slash_secret,))
    assert json.dumps(quote_secret)[1:-1] not in scrubbed_trunc_q
    assert "<REDACTED>" in scrubbed_trunc_q
    assert json.dumps(slash_secret)[1:-1] not in scrubbed_trunc_s
    assert "<REDACTED>" in scrubbed_trunc_s


def test_max_scrub_nodes_bounds_visits_and_allocation_across_all_node_types(monkeypatch) -> None:
    secret = "tail-secret-91ab"
    limit = turn_accounting._MAX_SCRUB_NODES
    orig_value = turn_accounting._scrub_json_value
    orig_string = turn_accounting._scrub_json_string
    counts = {"value": 0, "string": 0}

    def _counted_value(*args: Any, **kwargs: Any) -> Any:
        counts["value"] += 1
        return orig_value(*args, **kwargs)

    def _counted_string(*args: Any, **kwargs: Any) -> Any:
        counts["string"] += 1
        return orig_string(*args, **kwargs)

    monkeypatch.setattr(turn_accounting, "_scrub_json_value", _counted_value)
    monkeypatch.setattr(turn_accounting, "_scrub_json_string", _counted_string)

    cases: list[tuple[str, Any]] = [
        ("ordinary_list", ["ordinary"] * 49_999 + [secret]),
        ("scalar_list", [1, True, None, 3.14] * 12_500),
        ("empty_str_list", [""] * 49_999 + [secret]),
        ("ordinary_tuple", tuple(["ordinary"] * 49_999 + [secret])),
    ]
    for label, payload in cases:
        counts["value"] = 0
        counts["string"] = 0
        out = turn_accounting.scrub_structured_value(payload, (secret,))
        assert isinstance(out, list), label
        assert counts["value"] <= limit, (label, counts["value"])
        assert counts["string"] <= limit, (label, counts["string"])
        assert len(out) <= limit, (label, len(out))
        assert out[-1] == "<REDACTED>", label
        assert secret not in out, label

    # Wide dict also stops iterating and allocating as soon as budget is exhausted.
    counts["value"] = 0
    counts["string"] = 0
    wide_dict = {f"k{i}": ("ordinary" if i < 49_999 else secret) for i in range(50_000)}
    out_dict = turn_accounting.scrub_structured_value(wide_dict, (secret,))
    assert isinstance(out_dict, dict)
    assert counts["value"] <= limit
    assert counts["string"] <= limit
    assert len(out_dict) < 50_000
    assert out_dict.get("<REDACTED>") == "<REDACTED>"
    assert secret not in out_dict.values()


# --------------------------------------------------------------------------- #
# output hooks
# --------------------------------------------------------------------------- #


def test_hold_stream_hides_non_final_commentary() -> None:
    messages = [
        {"role": "assistant", "content": "Checking."},
        {"role": "assistant", "content": "done", "display_kind": "already"},
        {"role": "assistant", "content": "final answer"},
        {"role": "user", "content": "next"},
    ]
    agent = Agent(_hold_stream=True)

    result = apply_output_hooks(agent, messages, "final answer")

    assert result == OutputHookResult(final_response="final answer")
    assert messages[0]["display_kind"] == "hidden"
    assert messages[1]["display_kind"] == "already"
    assert "display_kind" not in messages[2]


def test_unheld_turn_leaves_rows_untouched() -> None:
    messages = [{"role": "assistant", "content": "Checking."}, {"role": "assistant", "content": "done"}]
    result = apply_output_hooks(Agent(), messages, "done")
    assert result == OutputHookResult(final_response="done")
    assert "display_kind" not in messages[0]


def test_transform_tuple_rewrites_final_row() -> None:
    messages = [{"role": "assistant", "content": "raw"}]
    agent = Agent(_apply_llm_output_transform=Recorder(("clean", True, "raw")))

    result = apply_output_hooks(agent, messages, "raw", turn_id="t-1")

    assert result == OutputHookResult(final_response="clean", response_transformed=True, pre_transform_response="raw")
    assert messages[0]["content"] == "clean"
    assert getattr(agent, "_apply_llm_output_transform").calls[0].kwargs == {"turn_id": "t-1"}


def test_transform_string_replaces_text() -> None:
    messages = [{"role": "assistant", "content": "raw"}]
    agent = Agent(_apply_llm_output_transform=Recorder("clean"))

    result = apply_output_hooks(agent, messages, "raw")

    assert result.final_response == "clean"
    assert result.response_transformed is True
    assert result.pre_transform_response == "raw"
    assert messages[0]["content"] == "clean"


def test_held_transform_withholds_pre_transform_text() -> None:
    messages = [{"role": "assistant", "content": "commentary"}, {"role": "assistant", "content": "raw"}]
    agent = Agent(_hold_stream=True, _apply_llm_output_transform=Recorder(("clean", True, "raw")))

    result = apply_output_hooks(agent, messages, "raw")

    assert result.response_transformed is True
    assert result.pre_transform_response is None
    assert messages[0]["display_kind"] == "hidden"
    assert messages[1]["content"] == "clean"


def test_interrupted_unheld_turn_skips_transform() -> None:
    transform = Recorder("clean")
    messages = [{"role": "assistant", "content": "raw"}]
    agent = Agent(_apply_llm_output_transform=transform)

    result = apply_output_hooks(agent, messages, "raw", interrupted=True)

    assert result == OutputHookResult(final_response="raw")
    assert transform.calls == []
    assert messages[0]["content"] == "raw"


def test_interrupted_held_turn_still_transforms() -> None:
    agent = Agent(_hold_stream=True, _apply_llm_output_transform=Recorder("clean"))
    result = apply_output_hooks(agent, [{"role": "assistant", "content": "raw"}], "raw", interrupted=True)
    assert result.final_response == "clean"


def test_transform_failure_keeps_original_text() -> None:
    def boom(text, *, turn_id=None):
        raise RuntimeError("hook failed")

    result = apply_output_hooks(Agent(_apply_llm_output_transform=boom), [{"role": "assistant", "content": "raw"}], "raw")

    assert result.final_response == "raw"
    assert result.response_transformed is False


def test_empty_final_text_skips_transform() -> None:
    transform = Recorder("clean")
    result = apply_output_hooks(Agent(_apply_llm_output_transform=transform), [], "")
    assert result == OutputHookResult(final_response="")
    assert transform.calls == []


# --------------------------------------------------------------------------- #
# post-turn hooks
# --------------------------------------------------------------------------- #


def test_post_turn_hooks_increment_iters_without_nudging_below_interval() -> None:
    sync = Recorder()
    spawn = Recorder()
    agent = Agent(valid_tool_names=["skill_manage"])
    setattr(agent, "_iters_since_skill", 2)
    setattr(agent, "_skill_nudge_interval", 10)
    setattr(agent, "_sync_external_memory_for_turn", sync)
    setattr(agent, "_spawn_background_review", spawn)

    result = run_post_turn_hooks(
        agent,
        messages=[{"role": "assistant", "content": "ok"}],
        original_user_message="hi",
        final_response="ok",
        tool_iterations=3,
    )

    assert result == PostTurnHookResult(should_review_skills=False, memory_synced=True)
    assert getattr(agent, "_iters_since_skill") == 5
    assert sync.calls[0].kwargs == {
        "original_user_message": "hi",
        "final_response": "ok",
        "interrupted": False,
        "messages": [{"role": "assistant", "content": "ok"}],
    }
    assert spawn.calls == []


def test_post_turn_hooks_trigger_and_reset_skill_nudge() -> None:
    spawn = Recorder()
    agent = Agent(valid_tool_names={"skill_manage"}, _spawn_background_review=spawn)
    setattr(agent, "_iters_since_skill", 9)
    setattr(agent, "_skill_nudge_interval", 10)

    result = run_post_turn_hooks(agent, messages=[], original_user_message="hi", final_response="ok", tool_iterations=1)

    assert result.should_review_skills is True
    assert result.background_review_spawned is True
    assert getattr(agent, "_iters_since_skill") == 0
    assert spawn.calls[0].kwargs == {
        "messages_snapshot": [],
        "review_memory": False,
        "review_skills": True,
    }


def test_post_turn_hooks_need_skill_manage_tool_for_nudge() -> None:
    agent = Agent(valid_tool_names=["read_file"])
    setattr(agent, "_iters_since_skill", 0)
    setattr(agent, "_skill_nudge_interval", 1)

    result = run_post_turn_hooks(agent, messages=[], original_user_message="hi", final_response="ok", tool_iterations=5)

    assert result.should_review_skills is False
    assert getattr(agent, "_iters_since_skill") == 5


def test_post_turn_hooks_skip_memory_sync_on_interrupt_or_error() -> None:
    for kwargs in ({"interrupted": True}, {"error": "agy_exited"}):
        sync = Recorder()
        spawn = Recorder()
        agent = Agent(_sync_external_memory_for_turn=sync, _spawn_background_review=spawn)
        setattr(agent, "_iters_since_skill", 0)
        setattr(agent, "_skill_nudge_interval", 1)
        agent.valid_tool_names = ["skill_manage"]

        result = run_post_turn_hooks(
            agent,
            messages=[],
            original_user_message="hi",
            final_response="ok",
            tool_iterations=4,
            should_review_memory=True,
            **kwargs,
        )

        assert result.memory_synced is False
        assert result.background_review_spawned is False
        assert sync.calls == []
        assert spawn.calls == []


def test_post_turn_hooks_honor_skip_background_review() -> None:
    spawn = Recorder()
    agent = Agent(skip_background_review=True, _spawn_background_review=spawn)
    setattr(agent, "_iters_since_skill", 0)

    result = run_post_turn_hooks(
        agent,
        messages=[],
        original_user_message="hi",
        final_response="ok",
        should_review_memory=True,
    )

    assert result.background_review_spawned is False
    assert spawn.calls == []


def test_post_turn_hooks_need_a_final_response_to_spawn_review() -> None:
    spawn = Recorder()
    agent = Agent(_spawn_background_review=spawn)
    setattr(agent, "_iters_since_skill", 0)

    result = run_post_turn_hooks(agent, messages=[], original_user_message="hi", final_response="", should_review_memory=True)

    assert result.background_review_spawned is False
    assert spawn.calls == []


def test_post_turn_hooks_survive_failing_callbacks() -> None:
    def boom(**kwargs):
        raise RuntimeError("offline")

    agent = Agent(_sync_external_memory_for_turn=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("x")))
    setattr(agent, "_spawn_background_review", boom)
    setattr(agent, "_iters_since_skill", 0)
    setattr(agent, "_skill_nudge_interval", 1)
    agent.valid_tool_names = ["skill_manage"]

    result = run_post_turn_hooks(agent, messages=[], original_user_message="hi", final_response="ok", tool_iterations=2)

    assert result.memory_synced is False
    assert result.background_review_spawned is False
    assert result.should_review_skills is True


def test_post_turn_hooks_without_agent() -> None:
    result = run_post_turn_hooks(None, messages=[], original_user_message="hi", final_response="ok")
    assert result == PostTurnHookResult()


# --------------------------------------------------------------------------- #
# interrupt consumption
# --------------------------------------------------------------------------- #


def test_consume_interrupt_clears_via_clear_interrupt() -> None:
    clear = Recorder()
    agent = Agent(clear_interrupt=clear)
    setattr(agent, "_interrupt_requested", True)
    setattr(agent, "_interrupt_message", "stop now")

    assert consume_user_interrupt(agent) == (True, "stop now")
    assert len(clear.calls) == 1


def test_consume_interrupt_falls_back_to_attribute_reset() -> None:
    agent = Agent()
    setattr(agent, "_interrupt_requested", True)
    setattr(agent, "_interrupt_message", "go")

    assert consume_user_interrupt(agent) == (True, "go")
    assert getattr(agent, "_interrupt_requested") is False
    assert getattr(agent, "_interrupt_message") is None


def test_consume_interrupt_noop_when_idle_or_inactive() -> None:
    clear = Recorder()
    agent = Agent(clear_interrupt=clear)

    assert consume_user_interrupt(agent) == (False, None)
    assert consume_user_interrupt(None) == (False, None)

    setattr(agent, "_interrupt_requested", True)
    assert consume_user_interrupt(agent, active=False) == (False, None)
    assert clear.calls == []


def test_consume_interrupt_survives_clear_failure() -> None:
    def boom():
        raise RuntimeError("nope")

    agent = Agent(clear_interrupt=boom)
    setattr(agent, "_interrupt_requested", True)
    setattr(agent, "_interrupt_message", "halt")

    assert consume_user_interrupt(agent) == (True, "halt")
    # A raising clear_interrupt still clears the latch for the next turn.
    assert getattr(agent, "_interrupt_requested") is False
    assert getattr(agent, "_interrupt_message") is None


def test_normalized_usage_defaults_are_zero() -> None:
    usage = NormalizedUsage()
    assert usage.prompt_tokens == 0 and usage.total_tokens == 0
