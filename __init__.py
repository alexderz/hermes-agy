"""hermes-agy plugin entry. Register does not start ``agy``."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from agent.delegated_runtime import DelegatedRuntimeSpec
import providers as _providers
from providers import register_provider
from providers.base import ProviderProfile

unregister_provider = getattr(_providers, "unregister_provider", None)

try:
    from .approval_policy import set_surface_fn
except ImportError:
    from approval_policy import set_surface_fn

try:
    from .model_catalog import (
        _LazyModelCapabilities,
        agy_account_status,
        fetch_picker_models,
        supported_reasoning_efforts,
    )
except ImportError:
    from model_catalog import (
        _LazyModelCapabilities,
        agy_account_status,
        fetch_picker_models,
        supported_reasoning_efforts,
    )

try:
    from .runtime import (
        activate_fallback,
        close_session as runtime_close_session,
        compact_session,
        fork_session,
        list_commands,
        run_turn,
    )
except ImportError:
    from runtime import (
        activate_fallback,
        close_session as runtime_close_session,
        compact_session,
        fork_session,
        list_commands,
        run_turn,
    )

try:
    from .session_proc import clear_viewer_prompts, close_all, note_viewer_prompt_opened, note_viewer_prompt_settled
except ImportError:
    from session_proc import clear_viewer_prompts, close_all, note_viewer_prompt_opened, note_viewer_prompt_settled

__all__ = ["AGY_ACCOUNT_CARD", "classify_api_error", "compact_session", "register"]

AGY_ACCOUNT_CARD = {
    "name": "Antigravity (ACP)",
    "flow": "external",
    "cli_command": "agy acp --login",
}

_PROFILE: ProviderProfile | None = None


class _AgyProviderProfile(ProviderProfile):
    """Provider profile exposing cached per-model effort vocabularies."""

    def supported_reasoning_efforts(
        self, model: str | None
    ) -> tuple[str, ...] | None:
        return supported_reasoning_efforts(model)


def classify_api_error(
    error: Any,
    *,
    status_code: Any = None,
    error_code: Any = None,
    message: str = "",
    body: Any = "",
    model: str = "",
) -> dict[str, Any] | None:
    """Return a billing fallback verdict for the exact billing token.

    Hermes converts that plain reason string into its billing fallback.
    Every other message stays on the built-in classifier.
    """
    del status_code, error_code, body, model
    if _is_exact_billing(message) or _is_exact_billing(error):
        return {"reason": "billing", "should_fallback": True}
    return None


def _is_exact_billing(value: Any) -> bool:
    if isinstance(value, str):
        text = value
    elif value is None:
        return False
    else:
        text = str(value)
    return text.strip().lower() == "billing"


def _unregister_provider(name: str, *, expected: Any = None) -> None:
    if callable(unregister_provider):
        unregister_provider(name, expected=expected)


def _on_viewer_prompt_opened(**kwargs: Any) -> None:
    """Pause this session's prompt idle timeout while a person-answered prompt is open."""
    session_id = kwargs.get("session_id")
    prompt_id = kwargs.get("prompt_id")
    kind = kwargs.get("kind")
    if not isinstance(session_id, str) or not isinstance(prompt_id, str):
        return
    note_viewer_prompt_opened(session_id, prompt_id, kind if isinstance(kind, str) else None)


def _on_viewer_prompt_settled(**kwargs: Any) -> None:
    """Release the idle pause for one settled viewer prompt."""
    session_id = kwargs.get("session_id")
    prompt_id = kwargs.get("prompt_id")
    if not isinstance(session_id, str) or not isinstance(prompt_id, str):
        return
    note_viewer_prompt_settled(session_id, prompt_id)


def _register_viewer_prompt_hooks(ctx: Any) -> None:
    """Register viewer-prompt observers when the host context can host hooks."""
    register_hook = getattr(ctx, "register_hook", None)
    if not callable(register_hook):
        return
    register_hook("on_session_prompt", _on_viewer_prompt_opened)
    register_hook("on_session_prompt_settled", _on_viewer_prompt_settled)


def register(ctx: Any) -> None:
    """Publish the provider and delegated runtime when the capability is granted.

    The capability check returns before ``register_provider``. Registration
    fails up front when ``providers.unregister_provider`` is absent so unload
    and rollback can never leak a live provider profile. ``session_surface``
    is stored and not called. Unload reaps children and unregisters this profile.
    """
    global _PROFILE
    granted = ctx.has_capability("delegated_runtime")
    # A capability probe exposes register_hook but a no-op has_capability that
    # returns None. Record the observer hooks there so validation sees them,
    # without publishing a provider. An explicit False still skips hooks.
    if granted is None:
        _register_viewer_prompt_hooks(ctx)
        return
    if not granted:
        return
    if not callable(unregister_provider):
        raise RuntimeError(
            "hermes-agy requires providers.unregister_provider for reversible "
            "provider registration; upgrade Hermes Agent to a compatible build."
        )
    set_surface_fn(ctx.session_surface)
    extras: dict[str, Any] = {}
    profile_fields = {item.name for item in fields(ProviderProfile)}
    if "supports_vision" in profile_fields:
        extras["supports_vision"] = True
    if "models_dev_id" in profile_fields:
        extras["models_dev_id"] = "google"
    if "model_capabilities" in profile_fields:
        extras["model_capabilities"] = _LazyModelCapabilities()
    if "setup_reasoning_efforts" in profile_fields:
        extras["setup_reasoning_efforts"] = supported_reasoning_efforts
    profile = _AgyProviderProfile(
        name="hermes-agy",
        api_mode="agy_acp_delegated",
        display_name="Antigravity (ACP)",
        description="Delegated Antigravity CLI provider over local ACP stdio",
        auth_type="oauth_external",
        base_url="agy://local",
        aliases=(),
        env_vars=(),
        process_command="agy",
        process_args=("acp",),
        supports_streaming=True,
        supports_health_check=False,
        supports_model_listing=True,
        account_card=dict(AGY_ACCOUNT_CARD),
        account_status=agy_account_status,
        picker_catalog=fetch_picker_models,
        classify_api_error=classify_api_error,
        **extras,
    )
    register_provider(profile)
    _PROFILE = profile
    try:
        spec_kwargs: dict[str, Any] = {
            "api_mode": "agy_acp_delegated",
            "run_turn": run_turn,
            "activate_fallback": activate_fallback,
            "owns_authoritative_thread": True,
            "supports_hermes_compaction": False,
            "refuses_checkpoint_required": True,
            "background_review_fallback_mode": None,
            "lease_host_id": None,
            "close_session": runtime_close_session,
        }
        spec_fields = {item.name for item in fields(DelegatedRuntimeSpec)}
        if "compact_session" in spec_fields:
            spec_kwargs["compact_session"] = compact_session
        if "fork_session" in spec_fields:
            spec_kwargs["fork_session"] = fork_session
        if "list_commands" in spec_fields:
            spec_kwargs["list_commands"] = list_commands
        if "supports_forked_background_review" in spec_fields:
            spec_kwargs["supports_forked_background_review"] = True
        ctx.register_delegated_runtime(DelegatedRuntimeSpec(**spec_kwargs))
        ctx.on_unload(_unload)
        _register_viewer_prompt_hooks(ctx)
    except Exception:
        _unregister_provider("hermes-agy", expected=profile)
        _PROFILE = None
        set_surface_fn(None)
        raise


def _unload() -> None:
    global _PROFILE
    clear_viewer_prompts()
    close_all(defer_active=True)
    set_surface_fn(None)
    profile = _PROFILE
    _PROFILE = None
    if profile is not None:
        _unregister_provider("hermes-agy", expected=profile)
