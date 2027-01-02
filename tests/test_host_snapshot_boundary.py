"""Cross-boundary evidence: host detached-fork snapshot -> Binding identity resolution."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import run_agent
import session_proc
from agent.background_review import build_cache_parity_fork
from agent.delegated_runtime import (
    DelegatedRuntimeSpec, register_delegated_runtime, unregister_delegated_runtime,
)
from login_accounts import LoginUnavailable
from tests.agent.test_background_review_cache_parity import _make_agent_stub, _make_recorder_class


@pytest.fixture
def host_agy_runtime():
    async def run_turn(agent, **kwargs):
        raise AssertionError('never runs')

    spec = DelegatedRuntimeSpec(
        api_mode='agy_acp_delegated', run_turn=run_turn,
        route_assignment=lambda **kwargs: None, route_assignment_key='hermes_agy_acp',
    )
    register_delegated_runtime(spec, replace=True)
    try:
        yield spec
    finally:
        unregister_delegated_runtime('agy_acp_delegated', expected=spec)


def _fork_from(parent):
    with patch.object(run_agent, 'AIAgent', _make_recorder_class()):
        fork, _rt, _routed = build_cache_parity_fork(parent, {}, max_iterations=3)
    return fork


def _parent(api_mode, getter):
    agent = _make_agent_stub(run_agent.AIAgent)
    agent.api_mode = api_mode
    agent.persistence = SimpleNamespace(sessions=SimpleNamespace(get=getter))
    return agent


def test_readable_named_pin_crosses_host_to_binding_without_unrelated_fields(host_agy_runtime):
    binding = {
        'login_id': 'acct-a', 'login_root_id': 'root-a', 'login_model': 'model-a',
        'session_id': 'acp-thread-1', 'cwd': '/tmp/work',
    }
    record = SimpleNamespace(model_config={'provider': 'x', 'private_note': {'a': 1}, 'hermes_agy_acp': binding})
    parent = _parent('agy_acp_delegated', lambda sid: record)
    fork = _fork_from(parent)
    assert fork._inherited_model_config == {'hermes_agy_acp': binding}
    assert not getattr(fork, '_inherited_model_config_error', False)
    resolved = session_proc._session_identity_binding(
        fork, review_attempt=False, review_parent_binding=None, cand=None, configured=True,
    )
    assert resolved == binding


def test_failed_parent_lookup_refuses_before_spawn_instead_of_default(host_agy_runtime):
    def broken_get(sid):
        raise OSError('state store unavailable')

    parent = _parent('agy_acp_delegated', broken_get)
    fork = _fork_from(parent)
    assert fork._inherited_model_config == {}
    assert fork._inherited_model_config_error is True
    with pytest.raises(LoginUnavailable) as refused:
        session_proc._session_identity_binding(
            fork, review_attempt=False, review_parent_binding=None, cand=None, configured=True,
        )
    assert refused.value.reason == 'unknown'
    assert 'could not be read' in str(refused.value)
    assert 'default' in str(refused.value)


def test_readable_legacy_parent_stays_legacy_default_without_error(host_agy_runtime):
    record = SimpleNamespace(model_config={'provider': 'x'})
    parent = _parent('agy_acp_delegated', lambda sid: record)
    fork = _fork_from(parent)
    assert fork._inherited_model_config == {}
    assert not getattr(fork, '_inherited_model_config_error', False)
    assert session_proc._session_identity_binding(
        fork, review_attempt=False, review_parent_binding=None, cand=None, configured=False,
    ) is None
