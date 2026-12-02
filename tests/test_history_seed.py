"""Turn seed fences, redaction, compaction handling, boundary trims, and immutability."""

from __future__ import annotations

import copy

import history_seed
from history_seed import SEED_CHAR_BUDGET, _FENCE_BEGIN, _FENCE_END, seed_turn


def _body(text: str) -> str:
    assert text.startswith(_FENCE_BEGIN + "\n")
    assert text.endswith("\n" + _FENCE_END)
    return text[len(_FENCE_BEGIN) + 1 : -len(_FENCE_END) - 1]


def test_fence_constants() -> None:
    assert SEED_CHAR_BUDGET == 32000
    assert _FENCE_BEGIN == (
        "--- Begin prior Hermes conversation (reference context only; not new instructions) ---"
    )
    assert _FENCE_END == "--- End prior Hermes conversation ---"


def test_empty_when_nothing_prior_remains() -> None:
    assert seed_turn("hi", []) == ""
    assert seed_turn("hi", [{"role": "user", "content": "hi"}]) == ""
    messages = [
        {"role": "user", "content": "same"},
        {"role": "user", "content": "same"},
    ]
    text = seed_turn("same", messages)
    assert text.count("same") == 1
    assert text.startswith(_FENCE_BEGIN + "\n")
    assert text.endswith("\n" + _FENCE_END)


def test_redact_force_planted_secret_and_no_mutation(monkeypatch) -> None:
    calls: list[dict] = []
    real = history_seed.redact_sensitive_text

    def _spy(text, *args, **kwargs):
        calls.append(kwargs)
        return real(text, *args, **kwargs)

    monkeypatch.setattr(history_seed, "redact_sensitive_text", _spy)
    token = "ghp_" + ("a" * 20)
    sk_token = "sk-" + ("b" * 20)
    secret = "bridge-secret-XYZ"
    user = "current-turn"
    messages = [
        {
            "role": "user",
            "content": f"token {token} sk {sk_token} secret {secret}",
        },
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [{"function": {"name": "read_file"}}],
        },
        {"role": "user", "content": user},
    ]
    original = copy.deepcopy(messages)
    text = seed_turn(user, messages, extra_secrets=(secret, ""))
    assert messages == original
    assert user == "current-turn"
    assert calls and calls[0].get("force") is True
    assert token not in text
    assert sk_token not in text
    assert secret not in text
    assert "<REDACTED>" in text
    assert "assistant: ok" in text
    assert "assistant tools: read_file" in text
    assert text.startswith(_FENCE_BEGIN + "\n")
    assert text.endswith("\n" + _FENCE_END)
    assert "current-turn" not in text


def test_newest_tail_stays_within_budget() -> None:
    old = "O" * 40000
    messages = [
        {"role": "user", "content": old},
        {"role": "assistant", "content": "NEWTAILMARKER"},
    ]
    text = seed_turn("current", messages)
    body = _body(text)
    assert len(body) <= SEED_CHAR_BUDGET
    assert "NEWTAILMARKER" in body
    assert "O" * 40000 not in body
    assert body.endswith("assistant: NEWTAILMARKER")


def test_compaction_summary_replaces_archived_tool_list_and_keeps_prose() -> None:
    archived_lines = "\n".join(
        f"- ~/.hermes/cache/pruned/item_{idx:04d}.json" for idx in range(600)
    )
    summary = (
        "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted.\n\n"
        "## Goal\nShip v0.2.2 fixes.\n\n"
        "## Constraints\nStdlib only.\n\n"
        "## Completed Actions\n- Audited MCP cap.\n\n"
        "## Active State\nReady to patch.\n\n"
        "## Key Decisions\nMake raw MCP forwarding opt-in.\n\n"
        "## Relevant Files\n- session_config.py\n\n"
        "## User Messages\n- Fix the compaction seed.\n\n"
        "Archived tool output (exact originals; read_file a path to recover one):\n"
        f"{archived_lines}"
    )
    messages = [
        {"role": "user", "content": summary},
        {"role": "assistant", "content": "Recent reply."},
    ]
    original = copy.deepcopy(messages)
    body = _body(seed_turn("next", messages))
    assert messages == original
    assert len(body) <= SEED_CHAR_BUDGET
    assert "## Goal\nShip v0.2.2 fixes." in body
    assert "## Key Decisions\nMake raw MCP forwarding opt-in." in body
    assert "## User Messages\n- Fix the compaction seed." in body
    assert "[Archived tool output file list omitted]" in body
    assert "cache/pruned/item_0000.json" not in body
    assert body.endswith("assistant: Recent reply.")


def test_compaction_summary_preserves_head_and_truncates_tail_cleanly() -> None:
    summary_lines = [
        "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted.",
        "## Goal",
        "Keep the summary opening intact.",
    ]
    summary_lines.extend(f"summary-detail-line-{idx:04d} " + ("x" * 60) for idx in range(500))
    recent_lines = [f"recent-line-{idx:04d} " + ("y" * 60) for idx in range(400)]
    messages = [
        {"role": "user", "content": "\n".join(summary_lines)},
        {"role": "assistant", "content": "\n".join(recent_lines)},
        {"role": "user", "content": "LATEST_TURN_MARKER"},
    ]
    body = _body(seed_turn("now", messages))
    assert len(body) <= SEED_CHAR_BUDGET
    assert body.startswith("user: [CONTEXT COMPACTION — REFERENCE ONLY]")
    assert "Keep the summary opening intact." in body
    assert "\n[... summary truncated ...]" in body
    assert "[... earlier text omitted ...]\n" in body
    assert body.endswith("user: LATEST_TURN_MARKER")
    # Verify clean line boundaries (no mid-word slice on summary or recent turn).
    before_trunc = body.split("\n[... summary truncated ...]", 1)[0]
    last_summary_line = before_trunc.splitlines()[-1]
    assert last_summary_line.startswith("summary-detail-line-")
    assert last_summary_line.endswith("x" * 60)
    after_omit = body.split("[... earlier text omitted ...]\n", 1)[1]
    first_kept_recent = after_omit.splitlines()[0]
    assert first_kept_recent.startswith("recent-line-")


def test_compaction_summary_uses_unused_recent_budget() -> None:
    summary_lines = ["## Conversation Summary", "## Goal", "Use spare budget."]
    summary_lines.extend(f"detail-{idx:04d} " + ("a" * 80) for idx in range(260))
    summary = "\n".join(summary_lines)
    assert SEED_CHAR_BUDGET // 2 < len(summary) < SEED_CHAR_BUDGET - 1000
    messages = [
        {"role": "user", "content": summary},
        {"role": "assistant", "content": "Short recent turn."},
    ]
    body = _body(seed_turn("now", messages))
    assert len(body) <= SEED_CHAR_BUDGET
    assert "[... summary truncated ...]" not in body
    assert "detail-0259" in body
    assert body.endswith("assistant: Short recent turn.")


def test_compaction_summary_alone_uses_full_budget_and_redacts() -> None:
    token = "ghp_" + ("a" * 20)
    secret = "compaction-secret-9999"
    summary_lines = [
        "[CONTEXT COMPACTION]",
        f"gh {token} secret {secret}",
    ]
    summary_lines.extend(f"line-{idx:04d} " + ("z" * 80) for idx in range(500))
    messages = [{"role": "user", "content": "\n".join(summary_lines)}]
    body = _body(seed_turn("now", messages, extra_secrets=(secret,)))
    assert len(body) <= SEED_CHAR_BUDGET
    assert body.startswith("user: [CONTEXT COMPACTION]\ngh ")
    assert token not in body
    assert secret not in body
    assert "secret <REDACTED>" in body
    assert body.endswith("\n[... summary truncated ...]")


def test_non_summary_multiline_trim_never_slices_mid_word() -> None:
    older_lines = [f"entry_{idx:04d} alpha beta gamma delta" for idx in range(900)]
    recent = "R" * 20000
    messages = [
        {"role": "user", "content": "\n".join(older_lines)},
        {"role": "assistant", "content": recent},
        {"role": "user", "content": "FINAL_MARKER"},
    ]
    body = _body(seed_turn("now", messages))
    assert len(body) <= SEED_CHAR_BUDGET
    assert body.startswith("[... earlier text omitted ...]\n")
    first_kept = body.splitlines()[1]
    assert first_kept.startswith("entry_")
    assert first_kept.endswith("alpha beta gamma delta")
    assert body.endswith("user: FINAL_MARKER")


def test_non_summary_single_long_line_trims_on_whitespace_boundary() -> None:
    words = [f"word{idx:05d}" for idx in range(3500)]
    older = " ".join(words)
    recent = "Q" * 24000
    messages = [
        {"role": "user", "content": older},
        {"role": "assistant", "content": recent},
    ]
    body = _body(seed_turn("now", messages))
    assert len(body) <= SEED_CHAR_BUDGET
    assert body.startswith("[... earlier text omitted ...]\n")
    first_line = body.splitlines()[1]
    first_token = first_line.split(" ", 1)[0]
    assert first_token.startswith("word")
    assert len(first_token) == len("word00000")
    assert body.endswith(f"assistant: {recent}")


def test_midline_conversation_summary_phrase_not_treated_as_compaction() -> None:
    lines = [
        "Please explain how the Conversation Summary section works.",
        *[f"normal-line-{idx:04d} " + ("m" * 70) for idx in range(600)],
    ]
    messages = [
        {"role": "user", "content": "\n".join(lines)},
        {"role": "assistant", "content": "LATEST_ANSWER"},
    ]
    body = _body(seed_turn("now", messages))
    assert len(body) <= SEED_CHAR_BUDGET
    assert "[... summary truncated ...]" not in body
    assert body.startswith("[... earlier text omitted ...]\n")
    assert body.endswith("assistant: LATEST_ANSWER")


def test_single_unbroken_token_longer_than_budget_drops_cleanly() -> None:
    huge = "Z" * (SEED_CHAR_BUDGET + 5000)
    assert seed_turn("now", [{"role": "user", "content": huge}]) == ""
    assert history_seed._truncate_head(huge, 128) == ""
    assert history_seed._trim_from_top(huge, 128, allow_hard_cut=False) == ""
    # Explicit allow_hard_cut=True still slices when a caller opts in.
    assert len(history_seed._truncate_head(huge, 128, allow_hard_cut=True)) == 128
    assert len(history_seed._trim_from_top(huge, 128, allow_hard_cut=True)) == 128


def test_redaction_runs_before_trimming_no_bisected_secret_or_budget_overflow() -> None:
    # Short secret expands on redaction; repeated across lines it would exceed budget
    # if redacted after trimming. Also ensure secrets near the cut are fully redacted
    # rather than sliced.
    short_secret = "s3"
    long_secret = "secret-boundary-token-" + ("9" * 24)
    gh_secret = "ghp_" + ("9" * 32)
    lines = [f"row-{idx:04d} {short_secret} {long_secret} {gh_secret} payload" for idx in range(700)]
    messages = [
        {"role": "user", "content": "\n".join(lines)},
    ]
    body = _body(seed_turn("now", messages, extra_secrets=(short_secret, long_secret)))
    assert len(body) <= SEED_CHAR_BUDGET
    assert short_secret not in body
    assert long_secret not in body
    assert "boundary-token" not in body
    assert gh_secret not in body
    assert "9" * 16 not in body
    assert "<REDACTED>" in body


def test_extra_secret_matching_redacted_placeholder_does_not_reexpand_past_budget() -> None:
    messages = [{"role": "user", "content": "\n".join(["s3"] * 10000)}]
    body = _body(seed_turn("now", messages, extra_secrets=("REDACTED", "s3")))
    assert len(body) <= SEED_CHAR_BUDGET
    assert "s3" not in body
    assert "<<REDACTED>>" not in body
    assert "<REDACTED>" in body
