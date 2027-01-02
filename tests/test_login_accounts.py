"""Selector tests: login identities, priorities, meter projection, model discovery.

All CLI interaction uses inert fakes; no real auth, provider or HOME data is read.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import login_accounts
import model_catalog
import errors
from errors import AgyAcpError
from login_accounts import (
    DEFAULT_LOGIN,
    DEFAULT_LOGIN_ID,
    InvalidAccountsConfigError,
    Login,
    LoginUnavailable,
    accounts_configured,
    pool_for_model,
    select_login,
)
from model_catalog import CatalogRow

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _cfg(accounts: object, *, nested: bool = False) -> dict:
    if nested:
        entry = {"config": {"accounts": accounts}}
    else:
        entry = {"accounts": accounts}
    return {"plugins": {"entries": {"hermes-agy": entry}}}


def _root(gemini_dir: str | Path) -> str:
    return hashlib.sha256(os.path.realpath(str(gemini_dir)).encode("utf-8")).hexdigest()


def _pool(
    *,
    health: str = "ok",
    eligible: bool = True,
    weekly_left: float | None = 80.0,
    short_left: float | None = 70.0,
    weekly_reset_at: str | None = None,
    short_reset_at: str | None = None,
    pace: float | None = 10.0,
) -> dict:
    return {
        "health": health,
        "eligible": eligible,
        "weekly_left": weekly_left,
        "short_left": short_left,
        "weekly_reset_at": weekly_reset_at,
        "short_reset_at": short_reset_at,
        "pace": pace,
    }


def _acct(
    root_id: str,
    *,
    priority: int = 0,
    label: str | None = None,
    status: str = "ok",
    observed_at: str | None = None,
    models: object = ("gemini-4-neon", "claude-opus-5-5"),
    pools: dict | None = None,
) -> dict:
    entry: dict = {
        "label": label or "acct",
        "priority": priority,
        "root_id": root_id,
        "status": status,
        "observed_at": _iso(NOW - timedelta(seconds=30)) if observed_at is None else observed_at,
    }
    if models is not None:
        entry["models"] = list(models) if not isinstance(models, str) else models
    if pools is None:
        pools = {
            "agy-gemini": _pool(),
            "agy-3p": _pool(),
        }
    entry["pools"] = pools
    return entry


def _state(accounts: dict, stale_after_s: int = 7200) -> dict:
    return {
        "agy_accounts": {
            "schema": 1,
            "stale_after_s": stale_after_s,
            "accounts": accounts,
        }
    }


def _write_state(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _select(model: str, cfg: dict, state: object, tmp_path: Path, **kwargs) -> Login:
    state_path = tmp_path / "state.json"
    if state is not None:
        _write_state(state_path, state)
    kwargs.setdefault("now", NOW)
    return select_login(model, config=cfg, state_path=state_path, **kwargs)


# ---------------------------------------------------------------------------
# Identity and argument flags
# ---------------------------------------------------------------------------


def test_unconfigured_returns_unflagged_default(tmp_path: Path) -> None:
    login = select_login("gemini-4-neon", config={}, state_path=tmp_path / "missing.json", now=NOW)
    assert login == DEFAULT_LOGIN
    assert login.id == DEFAULT_LOGIN_ID == "default"
    assert login.label == "default"
    assert login.root_id == "default"
    assert login.gemini_dir is None
    assert login.acp_args() == ()
    assert login.cli_args() == ()
    with pytest.raises(Exception):
        login.id = "other"  # frozen dataclass


def test_unconfigured_empty_variants_preserve_single_login(tmp_path: Path) -> None:
    for accounts in (None, {}, []):
        cfg = _cfg(accounts)
        assert accounts_configured(cfg) is False
        login = select_login(
            "gemini-4-neon", config=cfg, state_path=tmp_path / "missing.json", now=NOW
        )
        assert login == DEFAULT_LOGIN


def test_named_login_flags_and_root_identity(tmp_path: Path) -> None:
    root_dir = str(tmp_path / "acct-a")
    login = Login(
        id="acct_a",
        label="Account A",
        root_id=_root(root_dir),
        gemini_dir=root_dir,
    )
    assert login.acp_args() == ("--gemini-dir", root_dir)
    assert login.cli_args() == (f"--gemini_dir={root_dir}",)
    assert login.acp_args()[0] == "--gemini-dir"
    assert login.cli_args()[0].startswith("--gemini_dir=")
    assert login.root_id == hashlib.sha256(
        os.path.realpath(root_dir).encode("utf-8")
    ).hexdigest()


def test_config_parsing_defaults_and_order(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "ultra_a": {"gemini_dir": dir_a},
            "default": {"label": "Home login"},
            "backup": {"label": "Backup", "priority": 1, "gemini_dir": dir_b + "/"},
        }
    )
    assert accounts_configured(cfg) is True
    state = _state(
        {
            "ultra_a": _acct(_root(dir_a)),
            "default": _acct("default"),
            "backup": _acct(_root(dir_b), priority=1),
        }
    )
    # default is explicit with priority 0; ultra_a also priority 0 -> tie broken by order.
    login = _select("gemini-4-neon", cfg, state, tmp_path, session_id="")
    assert login.id in {"ultra_a", "default"}
    # Ask for each by name via a single-account config to assert defaults.
    cfg_one = _cfg({"ultra_a": {"gemini_dir": dir_a}})
    assert accounts_configured(cfg_one) is True
    single = _select(
        "gemini-4-neon",
        cfg_one,
        _state({"ultra_a": _acct(_root(dir_a))}),
        tmp_path,
    )
    assert single.id == "ultra_a"
    assert single.label == "ultra_a"
    assert single.gemini_dir == dir_a
    assert single.root_id == _root(dir_a)

    # Nested config/settings fallback matches the plugin's other config keys.
    nested = _cfg({"ultra_a": {"gemini_dir": dir_a}}, nested=True)
    assert accounts_configured(nested) is True
    assert _select(
        "gemini-4-neon", nested, _state({"ultra_a": _acct(_root(dir_a))}), tmp_path
    ).id == "ultra_a"


@pytest.mark.parametrize(
    "accounts",
    [
        {"Bad": {"gemini_dir": "/abs/x"}},
        {"9bad": {"gemini_dir": "/abs/x"}},
        {"has space": {"gemini_dir": "/abs/x"}},
        {"a" * 49: {"gemini_dir": "/abs/x"}},
        {"ok": "not-a-mapping"},
        {"ok": {}},
        {"ok": {"gemini_dir": "relative/path"}},
        {"ok": {"gemini_dir": ""}},
        {"ok": {"gemini_dir": 123}},
        {"ok": {"gemini_dir": "/abs/x", "priority": -1}},
        {"ok": {"gemini_dir": "/abs/x", "priority": True}},
        {"ok": {"gemini_dir": "/abs/x", "priority": 1.5}},
        {"ok": {"gemini_dir": "/abs/x", "priority": "0"}},
        {"ok": {"gemini_dir": "/abs/x", "label": ""}},
        {"ok": {"gemini_dir": "/abs/x", "label": "two\nlines"}},
        {"ok": {"gemini_dir": "/abs/x", "label": "person" + "@" + "example.com"}},
        {"ok": {"gemini_dir": "/abs/x", "label": 7}},
        {"ok": {"gemini_dir": "/abs/x", "unknown_key": 1}},
        {"default": {"gemini_dir": "/abs/x"}},
        {"a": {"gemini_dir": "/abs/same"}, "b": {"gemini_dir": "/abs/same"}},
        {"a": {"gemini_dir": "/abs/same/"}, "b": {"gemini_dir": "/abs/./same"}},
        "not-a-mapping-string",
        ["not", "a", "mapping"],
    ],
)
def test_invalid_config_fails_closed_not_default(accounts: object, tmp_path: Path) -> None:
    cfg = _cfg(accounts)
    assert accounts_configured(cfg) is True
    with pytest.raises(InvalidAccountsConfigError) as excinfo:
        select_login(
            "gemini-4-neon",
            config=cfg,
            state_path=tmp_path / "state.json",
            now=NOW,
        )
    err = excinfo.value
    assert isinstance(err, LoginUnavailable)
    assert isinstance(err, AgyAcpError)
    assert err.reason in {"signed_out", "weekly", "5h", "quota", "missing", "unknown"}
    # Even an old legacy binding must not silently fall back when config is invalid.
    with pytest.raises(InvalidAccountsConfigError):
        select_login(
            "gemini-4-neon",
            binding={"acp_session_id": "sess-old"},
            pinned=True,
            config=cfg,
            state_path=tmp_path / "state.json",
            now=NOW,
        )


@pytest.mark.parametrize(
    "cfg",
    [
        {"plugins": "oops"},
        {"plugins": {"entries": "oops"}},
        {"plugins": {"entries": {"hermes-agy": "oops"}}},
        {"plugins": {"entries": {"hermes-agy": {"config": "oops"}}}},
        {"plugins": {"entries": {"hermes-agy": {"settings": "oops"}}}},
    ],
)
def test_invalid_container_shapes_fail_closed(cfg: dict, tmp_path: Path) -> None:
    assert accounts_configured(cfg) is True
    with pytest.raises(InvalidAccountsConfigError):
        select_login(
            "gemini-4-neon",
            config=cfg,
            state_path=tmp_path / "state.json",
            now=NOW,
        )
    # Legacy pinned binding also fails closed on malformed config.
    with pytest.raises(InvalidAccountsConfigError):
        select_login(
            "gemini-4-neon",
            binding={"acp_session_id": "old"},
            pinned=True,
            config=cfg,
            state_path=tmp_path / "state.json",
            now=NOW,
        )


def test_duplicate_realpath_symlink_and_default_dir_rejected(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    real = tmp_path / "real-dir"
    real.mkdir()
    link = tmp_path / "link-dir"
    link.symlink_to(real)
    with pytest.raises(InvalidAccountsConfigError):
        select_login(
            "gemini-4-neon",
            config=_cfg({"a": {"gemini_dir": str(real)}, "b": {"gemini_dir": str(link)}}),
            state_path=tmp_path / "state.json",
            now=NOW,
        )
    # A named login must not conflate with the unflagged real-HOME ~/.gemini root.
    home_gemini = tmp_path / "home" / ".gemini"
    home_gemini.mkdir(parents=True)
    with pytest.raises(InvalidAccountsConfigError):
        select_login(
            "gemini-4-neon",
            config=_cfg({"a": {"gemini_dir": str(home_gemini)}}),
            state_path=tmp_path / "state.json",
            now=NOW,
        )


def test_default_explicit_entry_has_no_directory_and_never_implicit(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    state = _state({"ultra": _acct(_root(dir_a)), "default": _acct("default")})
    # 'default' is not configured implicitly: a default-only state reading must not win.
    login = _select("gemini-4-neon", cfg, state, tmp_path)
    assert login.id == "ultra"

    cfg_default = _cfg({"default": {"priority": 0}, "ultra": {"priority": 1, "gemini_dir": dir_a}})
    state_default_ok = _state(
        {"default": _acct("default"), "ultra": _acct(_root(dir_a), priority=1)}
    )
    login2 = _select("gemini-4-neon", cfg_default, state_default_ok, tmp_path)
    assert login2.id == "default"
    assert login2.gemini_dir is None
    assert login2.root_id == "default"
    assert login2.acp_args() == ()


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_priority_tier_dominates_health_and_headroom(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "ultra")
    dir_b = str(tmp_path / "backup")
    cfg = _cfg(
        {
            "ultra": {"priority": 0, "label": "Ultra", "gemini_dir": dir_a},
            "backup": {"priority": 1, "label": "Backup", "gemini_dir": dir_b},
        }
    )
    # Strong but low Ultra (hot, tiny remaining) still outranks healthy backup while eligible.
    state = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                priority=0,
                pools={
                    "agy-gemini": _pool(health="hot", eligible=True, weekly_left=2.0, short_left=50.0, pace=-20.0),
                    "agy-3p": _pool(),
                },
            ),
            "backup": _acct(_root(dir_b), priority=1),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "ultra"

    # Once Ultra is not eligible, backup wins.
    state_unavail = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                priority=0,
                pools={"agy-gemini": _pool(eligible=False, weekly_left=0.0), "agy-3p": _pool()},
            ),
            "backup": _acct(_root(dir_b), priority=1),
        }
    )
    assert _select("gemini-4-neon", cfg, state_unavail, tmp_path).id == "backup"


def test_equal_priority_healthy_beats_hot_then_pace_then_bottleneck(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 0, "gemini_dir": dir_b},
        }
    )
    # Same tier: healthy beats hot.
    state = _state(
        {
            "a": _acct(_root(dir_a), pools={"agy-gemini": _pool(health="hot", pace=30.0, weekly_left=90.0, short_left=90.0)}),
            "b": _acct(_root(dir_b), pools={"agy-gemini": _pool(health="ok", pace=-10.0, weekly_left=10.0, short_left=10.0)}),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "b"

    # Same health: higher weekly pace wins over larger remaining.
    state = _state(
        {
            "a": _acct(_root(dir_a), pools={"agy-gemini": _pool(health="ok", pace=5.0, weekly_left=95.0, short_left=95.0)}),
            "b": _acct(_root(dir_b), pools={"agy-gemini": _pool(health="ok", pace=15.0, weekly_left=40.0, short_left=40.0)}),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "b"

    # Same pace: higher bottleneck remaining (min of weekly/short) wins.
    state = _state(
        {
            "a": _acct(_root(dir_a), pools={"agy-gemini": _pool(health="ok", pace=10.0, weekly_left=70.0, short_left=20.0)}),
            "b": _acct(_root(dir_b), pools={"agy-gemini": _pool(health="ok", pace=10.0, weekly_left=60.0, short_left=45.0)}),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "b"


def test_three_ultra_peers_tie_spread_is_stable_per_session(tmp_path: Path) -> None:
    dirs = {name: str(tmp_path / name) for name in ("ultra_a", "ultra_b", "ultra_c")}
    cfg = _cfg(
        {name: {"priority": 0, "label": f"Ultra {name[-1].upper()}", "gemini_dir": d} for name, d in dirs.items()}
    )
    pools = {"agy-gemini": _pool(health="ok", pace=10.0, weekly_left=80.0, short_left=80.0)}
    state = _state({name: _acct(_root(d), pools=pools) for name, d in dirs.items()})

    # Empty session id: deterministic declaration order.
    assert _select("gemini-4-neon", cfg, state, tmp_path, session_id="").id == "ultra_a"

    winners = set()
    for i in range(40):
        sid = f"session-{i}"
        first = _select("gemini-4-neon", cfg, state, tmp_path, session_id=sid)
        again = _select("gemini-4-neon", cfg, state, tmp_path, session_id=sid)
        assert first.id == again.id, "tie distribution must be stable per session"
        assert first.id in dirs
        winners.add(first.id)
    assert winners == {"ultra_a", "ultra_b", "ultra_c"}, winners

    # Relative order of two equals is fixed by the pair, regardless of who else is present.
    pair_state = {
        "ultra_a": state["agy_accounts"]["accounts"]["ultra_a"],
        "ultra_b": state["agy_accounts"]["accounts"]["ultra_b"],
    }
    for i in range(40):
        sid = f"session-{i}"
        full = _select("gemini-4-neon", cfg, state, tmp_path, session_id=sid).id
        pair = _select(
            "gemini-4-neon", cfg, _state(pair_state), tmp_path, session_id=sid
        ).id
        if full in {"ultra_a", "ultra_b"}:
            assert full == pair


def test_pool_isolation_per_model_and_effort_normalization(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "gemini-rich")
    dir_b = str(tmp_path / "claude-rich")
    cfg = _cfg(
        {
            "a": {"gemini_dir": dir_a},
            "b": {"gemini_dir": dir_b},
        }
    )
    state = _state(
        {
            "a": _acct(
                _root(dir_a),
                models=["gemini-4-neon", "claude-opus-5-5"],
                pools={
                    "agy-gemini": _pool(weekly_left=95.0, short_left=95.0, pace=20.0),
                    "agy-3p": _pool(eligible=False, weekly_left=0.0, short_left=0.0, pace=-50.0),
                },
            ),
            "b": _acct(
                _root(dir_b),
                models=["gemini-4-neon", "claude-opus-5-5"],
                pools={
                    "agy-gemini": _pool(eligible=False, weekly_left=0.0, short_left=0.0, pace=-50.0),
                    "agy-3p": _pool(weekly_left=60.0, short_left=60.0, pace=10.0),
                },
            ),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "a"
    assert _select("gemini-4-neon-high", cfg, state, tmp_path).id == "a"
    assert _select("gemini-4-neon-xhigh", cfg, state, tmp_path).id == "a"
    assert _select("claude-opus-5-5", cfg, state, tmp_path).id == "b"
    assert _select("claude-opus-5-5-low", cfg, state, tmp_path).id == "b"
    assert pool_for_model("gemini-4-neon-high") == "agy-gemini"
    assert pool_for_model("claude-opus-5-5") == "agy-3p"
    assert pool_for_model("gpt-6-sol") == "agy-3p"
    assert pool_for_model("mystery-model") is None


def test_supported_models_and_unknown_models_list(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    # a does not list claude; b does.
    state = _state(
        {
            "a": _acct(_root(dir_a), models=["gemini-4-neon"]),
            "b": _acct(_root(dir_b), models=["gemini-4-neon", "claude-opus-5-5"]),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "a"
    assert _select("claude-opus-5-5", cfg, state, tmp_path).id == "b"

    # Unknown models list (omitted) is not treated as supporting the model.
    state_unknown = _state(
        {
            "a": _acct(_root(dir_a), models=None),
            "b": _acct(_root(dir_b), models=["claude-opus-5-5"]),
        }
    )
    assert _select("claude-opus-5-5", cfg, state_unknown, tmp_path).id == "b"
    with pytest.raises(LoginUnavailable):
        _select("gemini-4-neon", cfg, state_unknown, tmp_path)


def test_root_mismatch_in_meter_state_not_used(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    # State row for 'a' carries a different root_id -> must not be conflated.
    state = _state(
        {
            "a": _acct(_root(dir_b)),
            "b": _acct(_root(dir_b)),
        }
    )
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "b"


# ---------------------------------------------------------------------------
# Availability, freshness, resets
# ---------------------------------------------------------------------------


def test_new_assignment_never_chooses_known_unavailable(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
        }
    )

    def pick(a_entry: dict) -> str:
        return _select(
            "gemini-4-neon", cfg, _state({"a": a_entry, "b": _acct(_root(dir_b))}), tmp_path
        ).id

    assert pick(_acct(_root(dir_a), status="signed_out")) == "b"
    assert pick(_acct(_root(dir_a), status="failed")) == "b"
    assert pick(_acct(_root(dir_a), observed_at=_iso(NOW - timedelta(hours=5)))) == "b"
    with_stale = _acct(_root(dir_a))
    with_stale["observed_at"] = None
    assert pick(with_stale) == "b"
    assert pick(_acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, weekly_left=0.0)})) == "b"
    assert pick(_acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, short_left=0.0)})) == "b"
    assert pick(_acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, health="manual")})) == "b"
    assert pick(_acct(_root(dir_a), pools={})) == "b"
    assert pick(_acct(_root(dir_a), pools={"agy-gemini": "bad"})) == "b"

    # Near-zero remaining is not known exhaustion; still eligible when meter says so.
    near = _acct(
        _root(dir_a),
        pools={"agy-gemini": _pool(eligible=True, health="hot", weekly_left=0.0001, short_left=50.0, pace=-30.0)},
    )
    assert pick(near) == "a"


def test_reset_expiry_ignores_old_exhaustion(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"a": {"gemini_dir": dir_a}})
    past = _iso(NOW - timedelta(minutes=10))
    future = _iso(NOW + timedelta(hours=3))

    # Weekly window reset passed: old 0 remains does not mean exhaustion anymore.
    weekly_cleared = _state(
        {
            "a": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(
                        eligible=True, weekly_left=0.0, weekly_reset_at=past, short_left=60.0, short_reset_at=future
                    )
                },
            )
        }
    )
    assert _select("gemini-4-neon", cfg, weekly_cleared, tmp_path).id == "a"

    # Expired 5h bucket ignored; weekly healthy.
    short_cleared = _state(
        {
            "a": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(
                        eligible=True, weekly_left=60.0, weekly_reset_at=future, short_left=0.0, short_reset_at=past
                    )
                },
            )
        }
    )
    assert _select("gemini-4-neon", cfg, short_cleared, tmp_path).id == "a"

    # Active zero remaining is still known exhaustion even if a reader reported eligible=True.
    still_dead = _state(
        {
            "a": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(
                        eligible=True, weekly_left=0.0, weekly_reset_at=future, short_left=60.0
                    )
                },
            )
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, still_dead, tmp_path)
    assert excinfo.value.reason == "weekly"
    assert excinfo.value.login_id == "a"
    assert excinfo.value.reset_at == future


def test_no_trustworthy_data_gives_actionable_refresh_instructions(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"a": {"gemini_dir": dir_a}})
    cases = [
        None,
        {},
        {"agy_accounts": {"schema": 2, "stale_after_s": 7200, "accounts": {"a": _acct(_root(dir_a))}}},
        {"agy_accounts": {"schema": True, "stale_after_s": 7200, "accounts": {"a": _acct(_root(dir_a))}}},
        {"agy_accounts": {"schema": 1, "stale_after_s": "bad", "accounts": {"a": _acct(_root(dir_a))}}},
        {"agy_accounts": {"schema": 1, "stale_after_s": 7200, "accounts": {}}},
        {"agy_accounts": "bad"},
    ]
    for state in cases:
        with pytest.raises(LoginUnavailable) as excinfo:
            _select("gemini-4-neon", cfg, state, tmp_path)
        err = excinfo.value
        assert err.reason == "unknown"
        assert "hermes model-routing collect" in str(err)
        assert "refresh" in str(err).lower()

    # Stale-only data is not trustworthy either.
    old_state = _state({"a": _acct(_root(dir_a), observed_at=_iso(NOW - timedelta(hours=6)))})
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, old_state, tmp_path)
    assert excinfo.value.reason == "unknown"
    assert "hermes model-routing collect" in str(excinfo.value)

    # Malformed JSON never crashes.
    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LoginUnavailable) as excinfo:
        select_login("gemini-4-neon", config=cfg, state_path=bad_path, now=NOW)
    assert excinfo.value.reason == "unknown"


def test_unavailable_reason_mapping(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    dir_c = str(tmp_path / "c")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
            "c": {"priority": 2, "gemini_dir": dir_c},
        }
    )
    future_soon = _iso(NOW + timedelta(hours=2))
    future_late = _iso(NOW + timedelta(days=2))

    signed = _state(
        {
            "a": _acct(_root(dir_a), status="signed_out"),
            "b": _acct(_root(dir_b), status="signed_out"),
            "c": _acct(_root(dir_c), status="signed_out"),
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, signed, tmp_path)
    assert excinfo.value.reason == "signed_out"
    assert excinfo.value.login_id == "a"

    weekly = _state(
        {
            "a": _acct(
                _root(dir_a),
                pools={"agy-gemini": _pool(eligible=False, health="exhausted", weekly_left=0.0, weekly_reset_at=future_late)},
            ),
            "b": _acct(
                _root(dir_b),
                pools={"agy-gemini": _pool(eligible=False, health="benched", short_left=0.0, short_reset_at=future_soon)},
            ),
            "c": _acct(_root(dir_c), pools={"agy-gemini": _pool(eligible=False, health="manual")}),
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, weekly, tmp_path)
    err = excinfo.value
    assert err.reason in {"weekly", "5h"}
    assert err.reset_at in {future_soon, future_late}
    assert err.login_id in {"a", "b"}
    # The earliest reset is the most actionable.
    assert err.reason == "5h"
    assert err.login_id == "b"
    assert err.reset_at == future_soon

    quota_only = _state(
        {
            "a": _acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, health="manual")}),
            "b": _acct(_root(dir_b), pools={"agy-gemini": _pool(eligible=False, health="paused")}),
            "c": _acct(_root(dir_c), pools={"agy-gemini": _pool(eligible=False, health="ok")}),
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, quota_only, tmp_path)
    assert excinfo.value.reason in {"quota", "unknown"}
    assert excinfo.value.login_id


def test_login_label_lookup_is_safe_and_never_raises(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg(
        {
            "ultra_a": {"label": "Ultra A", "gemini_dir": dir_a},
            "default": {"label": "Original"},
        }
    )
    assert login_accounts.login_label("ultra_a", cfg) == "Ultra A"
    assert login_accounts.login_label("default", cfg) == "Original"
    assert login_accounts.login_label("missing", cfg) == ""
    assert login_accounts.login_label("", cfg) == ""
    assert login_accounts.login_label(" ultra_a ", cfg) == "Ultra A"
    # Legacy login is known even when multi-login config does not list it.
    assert login_accounts.login_label("default", _cfg({"ultra_a": {"gemini_dir": dir_a}})) == "default"
    # Single-login/unconfigured mode: only legacy default is known.
    assert login_accounts.login_label("default", {}) == "default"
    assert login_accounts.login_label("ultra_a", {}) == ""
    # Invalid configuration returns "" rather than raising or leaking details.
    assert login_accounts.login_label("ultra_a", _cfg({"Bad": {"gemini_dir": "/abs/x"}})) == ""
    assert login_accounts.login_label("default", _cfg({"Bad": {"gemini_dir": "/abs/x"}})) == ""


def test_login_unavailable_is_agy_error_with_attrs() -> None:
    err = LoginUnavailable("weekly", login_id="a", reset_at="2027-01-02T15:51:00+00:00")
    assert isinstance(err, AgyAcpError)
    assert err.reason == "weekly"
    assert err.login_id == "a"
    assert err.reset_at == "2027-01-02T15:51:00+00:00"
    assert "2027-01-02" in str(err) or "week" in str(err).lower()
    default = LoginUnavailable("unknown")
    assert default.login_id == ""
    assert default.reset_at is None


# ---------------------------------------------------------------------------
# Pinned bindings
# ---------------------------------------------------------------------------


def test_pinned_legacy_binding_stays_default_even_in_multi_mode(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"priority": 0, "gemini_dir": dir_a}})
    state = _state({"ultra": _acct(_root(dir_a)), "default": _acct("default")})
    for binding in ({}, {"acp_session_id": "old"}, None, {"login_id": "", "login_root_id": ""}):
        login = _select("gemini-4-neon", cfg, state, tmp_path, binding=binding, pinned=True)
        assert login == DEFAULT_LOGIN

    # An explicit default entry's configured alias rides on pinned legacy/default resolution.
    cfg_named_default = _cfg(
        {"ultra": {"priority": 0, "gemini_dir": dir_a}, "default": {"label": "Original", "priority": 1}}
    )
    pinned_legacy = _select(
        "gemini-4-neon", cfg_named_default, state, tmp_path, binding={"acp_session_id": "old"}, pinned=True
    )
    assert pinned_legacy.id == "default"
    assert pinned_legacy.label == "Original"
    assert pinned_legacy.gemini_dir is None
    pinned_named_default = _select(
        "gemini-4-neon",
        cfg_named_default,
        state,
        tmp_path,
        binding={"login_id": "default", "login_root_id": "default"},
        pinned=True,
    )
    assert pinned_named_default.label == "Original"


def test_pinned_named_login_resolves_exact_identity_never_ranks(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "ultra": {"priority": 5, "label": "Ultra", "gemini_dir": dir_a},
            "backup": {"priority": 0, "label": "Backup", "gemini_dir": dir_b},
        }
    )
    state = _state(
        {
            "ultra": _acct(_root(dir_a), priority=5),
            "backup": _acct(_root(dir_b), priority=0),
        }
    )
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "ultra",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    login = _select("gemini-4-neon", cfg, state, tmp_path, binding=binding, pinned=True)
    assert login.id == "ultra"
    assert login.label == "Ultra"
    assert login.gemini_dir == dir_a
    assert login.root_id == _root(dir_a)


def test_pinned_stale_or_missing_meter_does_not_block(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "ultra",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    # Missing state file / missing account / stale / failed / pool error / manual policy.
    stale = _acct(_root(dir_a), observed_at=_iso(NOW - timedelta(hours=8)))
    failed = _acct(_root(dir_a), status="failed")
    error_pool = _acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, health="error")})
    manual_pool = _acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, health="manual")})
    paused_pool = _acct(_root(dir_a), pools={"agy-gemini": _pool(eligible=False, health="paused")})
    no_pool = _acct(_root(dir_a), pools={})
    unknown_model = _acct(_root(dir_a), models=None)
    missing_obs = _acct(_root(dir_a))
    missing_obs["observed_at"] = None
    for state in (
        None,
        _state({}),
        _state({"ultra": stale}),
        _state({"ultra": failed}),
        _state({"ultra": error_pool}),
        _state({"ultra": manual_pool}),
        _state({"ultra": paused_pool}),
        _state({"ultra": no_pool}),
        _state({"ultra": unknown_model}),
        _state({"ultra": missing_obs}),
        # Wrong root in state data: not this login's reading.
        _state({"ultra": _acct(_root(str(tmp_path / "other")))}),
    ):
        login = _select("gemini-4-neon", cfg, state, tmp_path, binding=binding, pinned=True)
        assert login.id == "ultra"
        assert login.gemini_dir == dir_a


def test_pinned_known_exhaustion_and_signed_out_fail(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "ultra",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    future = _iso(NOW + timedelta(hours=4))

    signed = _state({"ultra": _acct(_root(dir_a), status="signed_out")})
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, signed, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "signed_out"
    assert excinfo.value.login_id == "ultra"

    weekly = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(
                        eligible=False, health="exhausted", weekly_left=0.0, weekly_reset_at=future
                    )
                },
            )
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, weekly, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "weekly"
    assert excinfo.value.reset_at == future
    assert excinfo.value.login_id == "ultra"

    short = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(
                        eligible=False, health="benched", weekly_left=80.0,
                        weekly_reset_at=future, short_left=0.0, short_reset_at=future,
                    )
                },
            )
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, short, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "5h"
    assert excinfo.value.reset_at == future

    # Different pool: an exhausted agy-3p does not block a gemini request.
    other_pool = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(weekly_left=80.0, short_left=80.0),
                    "agy-3p": _pool(eligible=False, health="exhausted", weekly_left=0.0, weekly_reset_at=future),
                },
            )
        }
    )
    assert _select(
        "gemini-4-neon", cfg, other_pool, tmp_path, binding=binding, pinned=True
    ).id == "ultra"

    # Stale exhaustion reading does not block.
    stale_dead = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                observed_at=_iso(NOW - timedelta(hours=8)),
                pools={"agy-gemini": _pool(eligible=False, weekly_left=0.0, weekly_reset_at=future)},
            )
        }
    )
    assert _select(
        "gemini-4-neon", cfg, stale_dead, tmp_path, binding=binding, pinned=True
    ).id == "ultra"


def test_zero_remaining_without_reset_time_is_still_exhaustion(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "ultra",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    weekly = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={"agy-gemini": _pool(eligible=True, weekly_left=0.0, weekly_reset_at=None, short_left=50.0)},
            )
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, weekly, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "weekly"
    assert excinfo.value.reset_at is None
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, weekly, tmp_path)
    assert excinfo.value.reason == "weekly"

    short = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={"agy-gemini": _pool(eligible=True, weekly_left=80.0, short_left=0.0, short_reset_at=None)},
            )
        }
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, short, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "5h"
    assert excinfo.value.reset_at is None


def test_pinned_identity_does_not_depend_on_requested_model_pool(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "ultra",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    future = _iso(NOW + timedelta(hours=3))
    state = _state(
        {
            "ultra": _acct(
                _root(dir_a),
                pools={
                    "agy-gemini": _pool(weekly_left=80.0, short_left=80.0),
                    "agy-3p": _pool(eligible=False, health="exhausted", weekly_left=0.0, weekly_reset_at=future),
                },
            )
        }
    )
    # Same login identity; the requested model's own pool decides quota failure.
    assert _select("gemini-4-neon", cfg, state, tmp_path, binding=binding, pinned=True).id == "ultra"
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("claude-opus-5-5", cfg, state, tmp_path, binding=binding, pinned=True)
    assert excinfo.value.reason == "weekly"
    assert excinfo.value.login_id == "ultra"


def test_binding_removed_login_or_root_remap_fails_closed(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    state = _state({"ultra": _acct(_root(dir_a))})

    removed = {
        "acp_session_id": "s",
        "login_id": "gone",
        "login_root_id": "0" * 64,
    }
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, state, tmp_path, binding=removed, pinned=True)
    assert excinfo.value.reason == "missing"
    assert excinfo.value.login_id == "gone"

    remapped = {
        "acp_session_id": "s",
        "login_id": "ultra",
        "login_root_id": _root(dir_b),
    }
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, state, tmp_path, binding=remapped, pinned=True)
    assert excinfo.value.reason == "missing"
    assert excinfo.value.login_id == "ultra"

    # Named login_id with no stored root id cannot prove identity.
    partial = {"acp_session_id": "s", "login_id": "ultra"}
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, state, tmp_path, binding=partial, pinned=True)
    assert excinfo.value.reason == "missing"

    # Removed named login wins over a disabled/empty accounts config: no legacy fallback.
    for empty_cfg in ({}, _cfg({})):
        with pytest.raises(LoginUnavailable) as excinfo:
            _select("gemini-4-neon", empty_cfg, state, tmp_path, binding=removed, pinned=True)
        assert excinfo.value.reason == "missing"
        assert excinfo.value.login_id == "gone"

    # Explicit default named in a binding resolves the unflagged default login.
    default_binding = {
        "acp_session_id": "s",
        "login_id": "default",
        "login_root_id": "default",
    }
    login = _select("gemini-4-neon", cfg, state, tmp_path, binding=default_binding, pinned=True)
    assert login == DEFAULT_LOGIN
    mismatched_default = {"login_id": "default", "login_root_id": _root(dir_a)}
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", cfg, state, tmp_path, binding=mismatched_default, pinned=True)
    assert excinfo.value.reason == "missing"


def test_default_state_path_uses_hermes_home(monkeypatch, tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    home = tmp_path / "hermes-home"
    state_path = home / "plugin-data" / "model-routing" / "state.json"
    _write_state(state_path, _state({"ultra": _acct(_root(dir_a))}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    login = select_login("gemini-4-neon", config=cfg, now=NOW)
    assert login.id == "ultra"


def test_default_config_loads_readonly_config(monkeypatch, tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    state_path = tmp_path / "state.json"
    _write_state(state_path, _state({"ultra": _acct(_root(dir_a))}))
    cfg = _cfg({"ultra": {"gemini_dir": dir_a}})
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    login = select_login("gemini-4-neon", state_path=state_path, now=NOW)
    assert login.id == "ultra"


# ---------------------------------------------------------------------------
# Account-specific model discovery
# ---------------------------------------------------------------------------


def _fake_cli(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    script.chmod(0o755)
    return script


def test_list_models_account_flag_and_no_default_fallback(tmp_path: Path) -> None:
    log = tmp_path / "invocations.txt"
    script = _fake_cli(
        tmp_path,
        "agy",
        "import sys\n"
        f"open({str(log)!r}, 'a', encoding='utf-8').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "if args and args[0].startswith('--gemini_dir='):\n"
        "    root = args[0].split('=', 1)[1]\n"
        "    if root == '/abs/unsupported':\n"
        "        sys.stderr.write('flags provided but not defined: gemini_dir\\n')\n"
        "        raise SystemExit(2)\n"
        "    if root == '/abs/named':\n"
        "        sys.stdout.write('gemini-4-neon-high\\tGemini 4 Neon (High)\\nclaude-opus-5-5\\tClaude Opus 5.5\\n')\n"
        "        raise SystemExit(0)\n"
        "sys.stdout.write('legacy-only\\tLegacy Only\\n')\n",
    )
    rows = model_catalog.list_models(agy_bin=str(script), timeout=10, gemini_dir="/abs/named")
    assert [r.model_id for r in rows] == ["gemini-4-neon-high", "claude-opus-5-5"]
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines == ["--gemini_dir=/abs/named models"]

    # Unsupported flag produces no rows and never a legacy invocation.
    rows_bad = model_catalog.list_models(agy_bin=str(script), timeout=10, gemini_dir="/abs/unsupported")
    assert rows_bad == []
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[-1] == "--gemini_dir=/abs/unsupported models"
    assert all("--gemini_dir=" in line for line in lines)

    # Legacy call stays byte-identical (no flag).
    rows_legacy = model_catalog.list_models(agy_bin=str(script), timeout=10)
    assert [r.model_id for r in rows_legacy] == ["legacy-only"]
    assert log.read_text(encoding="utf-8").splitlines()[-1] == "models"

    with pytest.raises(ValueError):
        model_catalog.list_models(agy_bin=str(script), timeout=10, gemini_dir="relative/dir")


def test_fetch_picker_models_cache_is_per_account_no_bleed(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    monkeypatch.setattr(model_catalog, "_ACCOUNT_FAMILY_EFFORTS_CACHES", {})

    calls: list[dict] = []

    def rows(**kwargs):
        calls.append(kwargs)
        gemini_dir = kwargs.get("gemini_dir")
        if gemini_dir == "/abs/a":
            return [
                CatalogRow("gemini-4-neon-high", "Gemini 4 Neon (High)", "gemini-4-neon", "high"),
                CatalogRow("gemini-4-neon-low", "Gemini 4 Neon (Low)", "gemini-4-neon", "low"),
            ]
        if gemini_dir == "/abs/b":
            return [
                CatalogRow("claude-opus-5-5-high", "Claude Opus 5.5 (High)", "claude-opus-5-5", "high"),
            ]
        return [CatalogRow("legacy-model-high", "Legacy High", "legacy-model", "high")]

    monkeypatch.setattr(model_catalog, "list_models", rows)

    # Default/legacy account cache.
    assert model_catalog.fetch_picker_models() == ["legacy-model"]
    # Named account a.
    assert model_catalog.fetch_picker_models(gemini_dir="/abs/a") == ["gemini-4-neon"]
    # Named account b.
    assert model_catalog.fetch_picker_models(gemini_dir="/abs/b") == ["claude-opus-5-5"]

    key_a = model_catalog.root_id_for_gemini_dir("/abs/a")
    key_b = model_catalog.root_id_for_gemini_dir("/abs/b")
    assert key_a == hashlib.sha256(os.path.realpath("/abs/a").encode("utf-8")).hexdigest()
    assert key_b != key_a

    assert model_catalog.supported_reasoning_efforts("gemini-4-neon") is None
    assert model_catalog.supported_reasoning_efforts("legacy-model") == ("high",)
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon", account_key=key_a) == ("low", "high")
    assert model_catalog.supported_reasoning_efforts("claude-opus-5-5", account_key=key_b) == ("high",)
    # No bleed across directories.
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon", account_key=key_b) is None
    assert model_catalog.supported_reasoning_efforts("claude-opus-5-5", account_key=key_a) is None
    assert model_catalog.supported_reasoning_efforts("legacy-model", account_key=key_a) is None

    # Args: legacy omits gemini_dir; named passes it.
    assert calls[0] == {"timeout": 15.0}
    assert calls[1] == {"timeout": 15.0, "gemini_dir": "/abs/a"}
    assert calls[2] == {"timeout": 15.0, "gemini_dir": "/abs/b"}


def test_base_model_id_normalizes_effort_suffixes() -> None:
    assert model_catalog.base_model_id("gemini-4-neon-high") == "gemini-4-neon"
    assert model_catalog.base_model_id("gemini-4-neon-xhigh") == "gemini-4-neon"
    assert model_catalog.base_model_id("claude-opus-5-5-low") == "claude-opus-5-5"
    assert model_catalog.base_model_id("gemini-pro-orchestrator") == "gemini-pro-orchestrator"
    assert model_catalog.base_model_id("  Gemini-4-Neon-HIGH ") == "Gemini-4-Neon"
    assert model_catalog.base_model_id("") == ""
    assert model_catalog.base_model_id("-high") == "-high"


# ---------------------------------------------------------------------------
# Corrections: benched is not exhaustion, future readings, single exception
# ---------------------------------------------------------------------------


def _real_iso(delta_s: float = 0.0) -> str:
    return (datetime.now(UTC) + timedelta(seconds=delta_s)).isoformat()


def test_benched_positive_balance_preserves_pin_and_is_not_called_exhausted(
    tmp_path: Path,
) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    future = _iso(NOW + timedelta(hours=2))
    benched_positive = _acct(
        _root(dir_a),
        pools={
            "agy-gemini": _pool(
                health="benched",
                eligible=False,
                weekly_left=15.0,
                short_left=1.0,
                weekly_reset_at=future,
                short_reset_at=future,
            )
        },
    )
    state = _state({"a": benched_positive, "b": _acct(_root(dir_b))})
    # New work prefers the healthy backup while a is benched at 1%.
    assert _select("gemini-4-neon", cfg, state, tmp_path).id == "b"
    # Pinned keeps the 1% login: benched is new-work policy, not exhaustion.
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "a",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    assert (
        _select("gemini-4-neon", cfg, state, tmp_path, binding=binding, pinned=True).id
        == "a"
    )
    # With no backup, new work fails as quota (never "exhausted" for a positive balance).
    single_cfg = _cfg({"a": {"gemini_dir": dir_a}})
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", single_cfg, _state({"a": benched_positive}), tmp_path)
    err = excinfo.value
    assert err.reason == "quota"
    assert "exhausted" not in str(err).lower()
    assert err.reset_at == future

    # A policy label with a positive weekly balance is also not exhaustion.
    exhausted_label_positive = _acct(
        _root(dir_a),
        pools={
            "agy-gemini": _pool(
                health="exhausted",
                eligible=False,
                weekly_left=5.0,
                short_left=40.0,
                weekly_reset_at=future,
                short_reset_at=future,
            )
        },
    )
    assert (
        _select(
            "gemini-4-neon",
            single_cfg,
            _state({"a": exhausted_label_positive}),
            tmp_path,
            binding=binding,
            pinned=True,
        ).id
        == "a"
    )
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", single_cfg, _state({"a": exhausted_label_positive}), tmp_path)
    assert excinfo.value.reason == "quota"
    assert "exhausted" not in str(excinfo.value).lower()


def test_future_dated_readings_beyond_300s_are_rejected(tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "a": {"priority": 0, "gemini_dir": dir_a},
            "b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    binding = {
        "acp_session_id": "sess-1",
        "login_id": "a",
        "login_root_id": _root(dir_a),
        "login_model": "gemini-4-neon",
    }
    future_301 = _acct(_root(dir_a), observed_at=_iso(NOW + timedelta(seconds=301)))
    # New work skips the future-dated reading and uses the fresh backup.
    assert (
        _select(
            "gemini-4-neon",
            cfg,
            _state({"a": future_301, "b": _acct(_root(dir_b))}),
            tmp_path,
        ).id
        == "b"
    )
    # Future-dated only data is unknown, not trusted.
    single_cfg = _cfg({"a": {"gemini_dir": dir_a}})
    with pytest.raises(LoginUnavailable) as excinfo:
        _select("gemini-4-neon", single_cfg, _state({"a": future_301}), tmp_path)
    assert excinfo.value.reason == "unknown"
    # Pinned ignores future-dated readings entirely (no interruption, even signed_out/zero).
    future_signed_out = _acct(
        _root(dir_a), status="signed_out", observed_at=_iso(NOW + timedelta(seconds=301))
    )
    assert (
        _select(
            "gemini-4-neon",
            single_cfg,
            _state({"a": future_signed_out}),
            tmp_path,
            binding=binding,
            pinned=True,
        ).id
        == "a"
    )
    future_zero = _acct(
        _root(dir_a),
        observed_at=_iso(NOW + timedelta(seconds=301)),
        pools={"agy-gemini": _pool(eligible=False, weekly_left=0.0, short_left=0.0)},
    )
    assert (
        _select(
            "gemini-4-neon",
            single_cfg,
            _state({"a": future_zero}),
            tmp_path,
            binding=binding,
            pinned=True,
        ).id
        == "a"
    )
    # Exactly 300s in the future is still accepted as fresh.
    future_300 = _acct(_root(dir_a), observed_at=_iso(NOW + timedelta(seconds=300)))
    assert (
        _select("gemini-4-neon", single_cfg, _state({"a": future_300}), tmp_path).id
        == "a"
    )
    assert login_accounts.MAX_FUTURE_SKEW_S == 300.0


def test_login_unavailable_is_the_single_errors_class() -> None:
    assert login_accounts.LoginUnavailable is errors.LoginUnavailable
    assert issubclass(InvalidAccountsConfigError, errors.LoginUnavailable)
    assert issubclass(errors.LoginUnavailable, AgyAcpError)


# ---------------------------------------------------------------------------
# No-argument picker_catalog entry point with configured named accounts
# ---------------------------------------------------------------------------


def _write_monitor_state(monkeypatch, tmp_path: Path, state: object) -> Path:
    home = tmp_path / "hermes-home"
    path = home / "plugin-data" / "model-routing" / "state.json"
    _write_state(path, state)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return path


def test_picker_named_only_uses_fresh_monitor_inventory_without_default(
    monkeypatch, tmp_path: Path
) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "ultra_a": {"priority": 0, "gemini_dir": dir_a},
            "pro_b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    _write_monitor_state(
        monkeypatch,
        tmp_path,
        _state(
            {
                "ultra_a": _acct(
                    _root(dir_a),
                    models=["gemini-4-neon", "gemini-4-helium"],
                    observed_at=_real_iso(-5),
                ),
                "pro_b": _acct(
                    _root(dir_b),
                    models=["claude-opus-5-5"],
                    observed_at=_real_iso(-5),
                ),
            }
        ),
    )
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("agy models spawned")),
    )
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    monkeypatch.setattr(model_catalog, "_ACCOUNT_FAMILY_EFFORTS_CACHES", {})

    result = model_catalog.fetch_picker_models(False)
    assert result == ["gemini-4-neon", "gemini-4-helium", "claude-opus-5-5"]
    # Monitor inventory has no effort ladders; no default or cross-root cache was touched.
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon") is None
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon", account_key=_root(dir_a)) is None
    assert model_catalog._ACCOUNT_FAMILY_EFFORTS_CACHES == {}


def test_picker_named_only_discovers_per_account_without_legacy_default(
    monkeypatch, tmp_path: Path
) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "ultra_a": {"priority": 0, "gemini_dir": dir_a},
            "pro_b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "empty-home"))
    calls: list[dict] = []

    def rows(**kwargs):
        calls.append(kwargs)
        gemini_dir = kwargs.get("gemini_dir")
        if gemini_dir is None:
            raise AssertionError("legacy unflagged discovery invoked")
        if gemini_dir == dir_a:
            return [
                CatalogRow("gemini-4-neon-high", "Gemini 4 Neon (High)", "gemini-4-neon", "high"),
                CatalogRow("gemini-4-neon-low", "Gemini 4 Neon (Low)", "gemini-4-neon", "low"),
            ]
        return [
            CatalogRow("claude-opus-5-5-high", "Claude Opus 5.5 (High)", "claude-opus-5-5", "high"),
        ]

    monkeypatch.setattr(model_catalog, "list_models", rows)
    monkeypatch.setattr(model_catalog, "_FAMILY_EFFORTS_CACHE", None)
    monkeypatch.setattr(model_catalog, "_ACCOUNT_FAMILY_EFFORTS_CACHES", {})

    assert model_catalog.fetch_picker_models(False) == ["gemini-4-neon", "claude-opus-5-5"]
    assert calls == [
        {"timeout": 15.0, "gemini_dir": dir_a},
        {"timeout": 15.0, "gemini_dir": dir_b},
    ]
    key_a = _root(dir_a)
    key_b = _root(dir_b)
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon", account_key=key_a) == ("low", "high")
    assert model_catalog.supported_reasoning_efforts("claude-opus-5-5", account_key=key_b) == ("high",)
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon", account_key=key_b) is None
    assert model_catalog.supported_reasoning_efforts("gemini-4-neon") is None
    assert model_catalog._FAMILY_EFFORTS_CACHE is None


def test_picker_skips_fresh_signed_out_account_and_never_falls_back(
    monkeypatch, tmp_path: Path
) -> None:
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    cfg = _cfg(
        {
            "ultra_a": {"priority": 0, "gemini_dir": dir_a},
            "pro_b": {"priority": 1, "gemini_dir": dir_b},
        }
    )
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    _write_monitor_state(
        monkeypatch,
        tmp_path,
        _state(
            {
                "ultra_a": _acct(
                    _root(dir_a), status="signed_out", observed_at=_real_iso(-5), models=None, pools={}
                ),
                "pro_b": _acct(
                    _root(dir_b), models=["claude-opus-5-5"], observed_at=_real_iso(-5)
                ),
            }
        ),
    )
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("agy models spawned")),
    )
    assert model_catalog.fetch_picker_models(False) == ["claude-opus-5-5"]


def test_picker_invalid_multi_config_returns_none_not_default(
    monkeypatch, tmp_path: Path
) -> None:
    dir_a = str(tmp_path / "a")
    bad_cfg = _cfg({"a": {"gemini_dir": dir_a}, "b": {"gemini_dir": dir_a}})
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: bad_cfg)
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("agy models spawned")),
    )
    assert model_catalog.fetch_picker_models(False) is None
    malformed = {"plugins": {"entries": {"hermes-agy": "oops"}}}
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: malformed)
    assert model_catalog.fetch_picker_models(False) is None


def test_picker_multi_no_models_returns_none_not_default_only(
    monkeypatch, tmp_path: Path
) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"ultra_a": {"gemini_dir": dir_a}})
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "empty-home"))

    def rows(**kwargs):
        if kwargs.get("gemini_dir") is None:
            raise AssertionError("legacy unflagged discovery invoked")
        raise model_catalog.AgyNotFoundError()

    monkeypatch.setattr(model_catalog, "list_models", rows)
    assert model_catalog.fetch_picker_models(False) is None


def test_picker_multi_explicit_default_uses_its_inventory(monkeypatch, tmp_path: Path) -> None:
    dir_a = str(tmp_path / "a")
    cfg = _cfg({"default": {"priority": 1}, "ultra_a": {"priority": 0, "gemini_dir": dir_a}})
    monkeypatch.setattr(login_accounts, "load_config_readonly", lambda: cfg)
    _write_monitor_state(
        monkeypatch,
        tmp_path,
        _state(
            {
                "default": _acct("default", models=["gemini-4-neon"], observed_at=_real_iso(-5)),
                "ultra_a": _acct(
                    _root(dir_a), models=["claude-opus-5-5"], observed_at=_real_iso(-5)
                ),
            }
        ),
    )
    monkeypatch.setattr(
        model_catalog,
        "list_models",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("agy models spawned")),
    )
    assert model_catalog.fetch_picker_models(False) == ["gemini-4-neon", "claude-opus-5-5"]
