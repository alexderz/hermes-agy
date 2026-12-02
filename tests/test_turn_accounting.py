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
