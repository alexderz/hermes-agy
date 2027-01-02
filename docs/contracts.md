# Contracts — hermes-agy

- Slug: agy-acp-plugin
- HLD: docs/hld.md
- LLD: docs/lld.md
- Date: 2026-12-01

Every contract below has a provider and at least one consumer. Arrows are one-way. No contract is consumed by its own provider. Startup order is the register path only: Hermes loads the plugin, `register` publishes the profile and the `DelegatedRuntimeSpec`, and returns. No contract runs `agy` at import or at register time. The first `run_turn` is the first process start. That keeps startup, build, and bootstrap acyclic.

Hermes loads this standalone plugin from the repo root, the same layout as `plugins/t3-provider/` and `antigravity-subscription-directsdk`: `plugin.yaml` and `__init__.py` sit side by side. Modules import with the dual shim `try: from .X import ... except ImportError: from X import ...` so both a package import and the Hermes loader import succeed.

`docs/poc/poc.md` is frozen. Trial 3 listed the first eight missing `plugin_api.json` symbols. This Spec adds `bridge_path`, `tools.approval:check_all_command_guards`, `tools.thread_context:propagate_context_to_thread`, and `gateway.session_finite:finite_turn_required`. The fork companion is twelve symbols in six groups. The PoC file is not edited to match.

Dependency kinds: `runtime` (a live turn), `startup` (plugin load), `data` (a stored shape), `deploy` (a fork or catalog ship).

## Contract table

| Contract | Provider | Consumers | Needs answered | Kind |
| --- | --- | --- | --- | --- |
| Capability check | `PluginContext.has_capability("delegated_runtime") -> bool` | `__init__.register` | Checked before `register_provider`. An ungranted plugin returns without registering a profile | startup |
| Session surface | `PluginContext.session_surface` callable (already public) | `__init__.register` | Callable stored at register and not called there. v0.1.1 admission does not refuse on surface. `LOCAL_SURFACES` includes `local` and `web` | startup |
| `ProviderProfile` publish | `providers.register_provider` (Hermes, already public) | `__init__.register` | Profile `name="hermes-agy"`, `api_mode="agy_acp_delegated"`, `display_name="Antigravity (ACP)"`, `description="Delegated Antigravity CLI provider over local ACP stdio"`, `auth_type="oauth_external"`, `base_url="agy://local"`, `aliases=()`, `env_vars=()`, `supports_streaming=True`, `supports_health_check=False`, `supports_model_listing=True`, `account_card`, `account_status=agy_account_status`, `picker_catalog=fetch_picker_models`, no `catalog_credential_files`. Register passes the callables and does not invoke them | startup |
| Provider unpublish | `providers.unregister_provider("hermes-agy", expected=profile)` | `__init__` unload | Same profile object that was registered. Does not unload DirectSDK | startup |
| Delegated runtime registration | `ctx.register_delegated_runtime(DelegatedRuntimeSpec)` | `__init__.register` | Spec fields in the LLD. Tracks and unregisters the runtime on unload. Raises `PermissionError` if `delegated_runtime` is not granted. The grant lives in `<HERMES_HOME>/config.yaml` at `plugins.entries.hermes-agy.granted_capabilities`, not in `plugin.yaml` | startup |
| Turn envelope | Hermes `_delegated_runtime_turn` | `runtime.run_turn` | Calls `run_turn(agent, user_message, original_user_message, messages, effective_task_id, should_review_memory, turn_id)`. Issues and revokes the 256-bit lease around the call. Reads `error`, `interrupted`, and `messages` for the epilogue | runtime |
| Fallback predicate | `agent.turn_recovery.activate_delegated_runtime_fallback` (already public) | Hermes core, after `run_turn` | True only when `classify_api_error` yields a `_RATE_LIMIT_REASONS` value: `rate_limit`, `billing`, `upstream_rate_limit`. `overloaded` is a transport reason and does not activate fallback unless the text itself classifies as one of those three. Plugin refusal strings stay outside that set and do not contain `429`, `rate`, `quota`, `billing`, or `overloaded` | runtime |
| Interrupt hooks | `agent.interrupt_control.register_delegated_interrupt_hooks(agent, *, request_interrupt=None, request_steer=None) -> disposer` (already public) | `runtime.run_turn` | `request_interrupt` cancels the ACP prompt. `request_steer` steers an active prompt via a concurrent `session/prompt` request and falls back to Hermes requeue when no steerable prompt is in flight. Disposer runs in `finally`. No `session/steer` RPC | runtime |
| Caller kind | `agent.delegated_mcp_scope.derive_caller_kind(agent) -> str` (fork symbol) | `approval_policy.is_ephemeral_turn` | Closed set `operator`, `subagent`, `fork`, `cron`, `oneshot`. Probe errors are `oneshot`. `admit` accepts every single-user kind and surface. `oneshot`, `fork`, and `cron` are ephemeral | runtime |
| Ephemeral turn | `approval_policy.is_ephemeral_turn(agent) -> bool` | `runtime.run_turn` | True for a blank session id, `_persist_disabled`, `_oneshot_session`, `HERMES_SINGLE_QUERY_SESSION`, `finite_turn_required() is True`, or caller kind `oneshot`/`fork`/`cron`. `run_turn` then reaps `agy acp` in `finally`. A subagent with a real session id stays live until Hermes closes it | runtime |
| Listener | `agent.transports.delegated_mcp_uds.acquire_listener() -> bool`, `release_listener()` (fork symbols) | `mcp_attach` | Matched 1:1. `False` means degraded attach: still one `mcpServers[0]` entry, env has `HERMES_HOME` and `PYTHONPATH` only, no bridge vars, no `register_child`. Each `True` is released once, including when `register_child` raises | runtime |
| Bridge path | `agent.transports.delegated_mcp_uds.bridge_path() -> path` (fork symbol) | `mcp_attach` | Socket path used only as `HERMES_DELEGATED_MCP_SOCKET` when the listener was acquired | runtime |
| Child bootstrap | `register_child(agent) -> str`, `unregister_child(agent)` (fork symbols) | `mcp_attach`, `session_proc.close_session` | Called only when `acquire_listener()` is true. Secret is process-local. Never logged or stored in the binding. Fork review should scope `register_child` to `delegated_runtime`-granted callers | runtime |
| MCP server name | `agent.transports.hermes_tools_mcp_server.HERMES_TOOLS_MCP_SERVER_NAME` (fork symbol) | `mcp_attach` | Value `hermes-tools`. Entry `name` matches it in both full and degraded mode | runtime |
| Hermes home | `hermes_constants.get_hermes_home` (already public) | `mcp_attach`, `project_dirs`, `session_proc` | Profile directory. Map key is `os.path.realpath(str(get_hermes_home()))`. Do not import `hermes_home_key` | runtime |
| Session cwd | `agent.runtime_cwd.resolve_agent_cwd` (already public) | `session_proc` | Real session cwd for snapshot selection and spawn | runtime |
| Redaction | `agent.redact.redact_sensitive_text(text) -> str` (already public) | `history_seed`, `approval_policy` | Pure regex and token redactor. Zero credential-file reads | runtime |
| Approval read | `tools.approval.is_approval_bypass_active() -> bool` (fork symbol) | `approval_policy.decide` for non-shell tools only | True selects `allow_once`. Never consulted before `check_all_command_guards` on an execute or `CommandLine` request | runtime |
| Approval request | `tools.approval.request_tool_approval(tool_name, reason, *, rule_key="", approval_callback=None) -> dict` (fork symbol) | `approval_policy.decide`, on a context-propagated worker, non-shell tools only | `rule_key` is always `""` so the allowlist hashes `(tool_name, reason)`. `reason` is redacted canonical JSON of `rawInput`. `{"approved": bool, ...}` | runtime |
| Command guards | `tools.approval.check_all_command_guards(command, "local", approval_callback=None, has_host_access=True) -> dict` (fork symbol) | `approval_policy.decide` for execute / `CommandLine` / `command` | Hardline floor runs before yolo or bypass. Shows the real command. `{"approved": bool, ...}` | runtime |
| Thread context | `tools.thread_context.propagate_context_to_thread(fn) -> fn` (fork symbol) | `runtime` / `session_proc` before starting the permission worker | Snapshots `contextvars` (including `HERMES_SESSION_KEY`) and the per-thread CLI approval callbacks. Installs them for the worker lifetime and clears them on exit | runtime |
| ACP byte stream | `acp_client.AcpClient` | `session_proc` | NDJSON request/notify/iter. Integer `protocolVersion`. One lock claims each permission id before a single response write. Does not spawn and does not read credentials | runtime |
| MCP entry | `mcp_attach.attachment(agent) -> Attachment` | `session_proc.ensure` | `{degraded, entry, add_dirs_argv, listener_acquired}`. `entry` is always the `hermes-tools` object. Env is `[{name, value}]` with no `type`. Degraded env omits both bridge variables | runtime |
| Directory list | `project_dirs.additional_directories(cwd) -> list[str]` | `session_proc.ensure` | Read-only snapshot of the single project that owns `cwd`, using `Path.relative_to`. Drops `""`, ancestors, `/`, and `$HOME`. Cap 128 | runtime |
| Turn-1 seed | `history_seed.seed_turn(user_message, messages) -> str` | `runtime.run_turn` only when `session_proc` marks a new ACP session | Fenced transcript, ≤ 32,000 chars, `redact_sensitive_text` plus live secret replacement. Drops a trailing copy of `user_message`. Returns `""` when no prior turns remain. Does not mutate inputs or `state.db` | runtime |
| Model rows | `model_catalog.list_models() -> list[CatalogRow]` | `fetch_picker_models`, `session_proc` selection | `agy models` with `env = os.environ.copy()` then the three pops. Parent `os.environ` is not mutated. Zero ACP. Zero credential reads | runtime |
| Account status | `model_catalog.agy_account_status() -> dict` | `ProviderProfile.account_status` | Subprocess-free and network-free. `shutil.which("agy")` only. Found: `logged_in=True`, `source="agy_cli"`, `source_label="agy CLI (local)"`, empty `token_preview`. Missing: `logged_in=False` and the `agy acp --login` install error. No home directory in the label | runtime |
| Picker catalog | `model_catalog.fetch_picker_models(force_refresh=False) -> list[str] \| None` | `ProviderProfile.picker_catalog` | Ignores `force_refresh`. `list_models(timeout=15.0)`. Model ids, or `None` on `AgyNotFoundError`, `OSError`, `SubprocessError`, or an empty listing | runtime |
| Process owner | `session_proc` | `runtime.run_turn`, `runtime.close_session`, unload, `atexit` | Sole writer of the process map and of `model_config["hermes_agy_acp"]` via public session-store methods. Spawn uses a copied env. Ephemeral turns are reaped from `run_turn`'s `finally` | runtime, data |
| Binding record | `sessions.model_config["hermes_agy_acp"]` | `session_proc` (read and write) | `{session_id, cwd, dirs_fingerprint, agy_version}`. No secrets. Survives `close_session` for a persistent session. Never written when the Hermes session id is blank or `_persist_disabled` is true. A detached `_persist_disabled` fork never writes or resumes a parent session and never uses the parent's native thread: it resolves parent identity from the host's trusted `_inherited_model_config` snapshot when supplied (no shared-store read; an explicit empty legacy snapshot retains only in-process live identity/history protections), or, when that carrier is absent, by a read-only identity-only lookup of the same logical/physical parent binding in the shared profile store (cold and live-parent paths); an unreadable or corrupt parent record refuses instead of falling back to a default login. `session_id` is a bearer handle inside the shared OS `HOME` store: not an info-log field, and resume accepts only an id read from this profile's binding. Read with `get_model_config_value` / `get_session_model_config_value`. Write with `patch_model_config` / `patch_session_model_config` | data |
| Process map | in-memory `(realpath(get_hermes_home()), session_id) -> Proc` | `session_proc` only | One `agy acp` per Hermes session per profile. A blank session id keys `ephemeral:<id(agent)>` so concurrent oneshots do not share `(home, "")`. Per-key `RLock`. Closing an ephemeral key drops it from `_LOCKS` when no holder remains. `Proc.listener_acquired` tracks a 1:1 release | runtime |
| Plugin manifest | `plugin.yaml` | Hermes plugin loader, `hermes plugins validate` | `manifest_version: 2`, `kind: standalone`, `capabilities: [delegated_runtime]`, `external_dependencies: [{command: agy}]`. No token env. No `granted_capabilities` key | deploy |
| Catalog metadata | `catalog-entry.yaml` | `scripts/validate_plugin_catalog.py` | Schema keys in the LLD. `tier: community`, `category: models`. Disclosure covers official `agy`, personal OAuth terms, zero token access, and the local stdio bridge | deploy |
| Fork public API | `hermes_cli/data/plugin_api.json` twelve entries | `hermes plugins validate` Rule 9 | The six groups listed below. No other fork edit in this chunk | deploy |

## Frozen signatures

```python
# providers.base — already public
ProviderProfile(
    name: str,                  # "hermes-agy"
    api_mode: str,              # "agy_acp_delegated"
    display_name: str,          # "Antigravity (ACP)"
    description: str,           # "Delegated Antigravity CLI provider over local ACP stdio"
    auth_type: str,             # "oauth_external"
    base_url: str,              # "agy://local"
    aliases: tuple[str, ...],   # ()
    env_vars: tuple[str, ...],  # ()
    supports_streaming: bool,   # True
    supports_health_check: bool,# False
    supports_model_listing: bool,  # True
    account_card: dict,         # name, flow="external", cli_command="agy acp --login"
    account_status: Callable[[], dict],       # agy_account_status
    picker_catalog: Callable[[bool], list | None],  # fetch_picker_models
    # catalog_credential_files is omitted or empty. Never an Antigravity token path.
)

# providers — already public
def register_provider(profile: ProviderProfile) -> None: ...
def unregister_provider(name: str, *, expected: ProviderProfile) -> None: ...

# PluginContext — session_surface is already public
def has_capability(self, name: str) -> bool: ...
def session_surface(self) -> str: ...
def register_delegated_runtime(self, spec: DelegatedRuntimeSpec) -> None: ...
# Tracks the spec and unregisters it on unload.
# Raises PermissionError when delegated_runtime is not granted.

# agent.delegated_runtime — already public
@dataclass
class DelegatedRuntimeSpec:
    api_mode: str
    run_turn: Callable[..., dict]
    activate_fallback: Callable[..., bool]
    owns_authoritative_thread: bool          # True
    supports_hermes_compaction: bool         # False
    refuses_checkpoint_required: bool        # True
    background_review_fallback_mode: None
    lease_host_id: str | None                # None
    close_session: Callable[[Any], None]

# agent.interrupt_control — already public
def register_delegated_interrupt_hooks(
    agent: Any,
    *,
    request_interrupt: Callable[[], Any] | None = None,
    request_steer: Callable[[str], Any] | None = None,
) -> Callable[[], None]: ...

# hermes_constants — already public
def get_hermes_home() -> str: ...

# agent.runtime_cwd — already public
def resolve_agent_cwd(agent: Any) -> str: ...

# agent.redact — already public. Does not open credential files.
def redact_sensitive_text(text: str) -> str: ...

# fork symbols (plugin_api.json) — twelve names, six groups
def acquire_listener() -> bool: ...
def release_listener() -> None: ...
def register_child(agent: Any) -> str: ...
def unregister_child(agent: Any) -> None: ...
def bridge_path() -> str: ...
def derive_caller_kind(agent: Any) -> str: ...
HERMES_TOOLS_MCP_SERVER_NAME: str          # "hermes-tools"

def is_approval_bypass_active() -> bool: ...
def request_tool_approval(
    tool_name: str,
    reason: str,
    *,
    rule_key: str = "",
    approval_callback: Callable[..., Any] | None = None,
) -> dict: ...   # {"approved": bool, ...}
def check_all_command_guards(
    command: str,
    env_label: str,             # this plugin passes "local"
    approval_callback: Callable[..., Any] | None = None,
    has_host_access: bool = True,
) -> dict: ...   # {"approved": bool, ...}

def propagate_context_to_thread(func: Callable[..., Any]) -> Callable[..., Any]: ...
def finite_turn_required() -> bool | None: ...

# public session store — no private _ methods
def get_model_config_value(session, key: str) -> Any: ...
def get_session_model_config_value(db, session_id: str, key: str) -> Any: ...
def patch_model_config(session, patch: dict) -> None: ...
def patch_session_model_config(db, session_id: str, patch: dict) -> None: ...

# plugin
def admit(agent: Any, *, on_refuse_close: Callable[[Any], None] | None = None) -> None: ...
# Admits every single-user caller. Does not raise. on_refuse_close is for a
# monkeypatched admit that still wants to reap before CallerKindRefusedError.
def is_ephemeral_turn(agent: Any) -> bool: ...
def agy_account_status() -> dict: ...
def fetch_picker_models(force_refresh: bool = False) -> list[str] | None: ...
def decide(
    tool_name: str,
    reason: str,
    options: list[dict],
    *,
    kind: str,
    command: str | None,
    cancel: threading.Event,
) -> str: ...    # "allow" or "deny"

def additional_directories(cwd: str) -> list[str]: ...
def seed_turn(user_message: str, messages: list) -> str: ...
def list_models() -> list[CatalogRow]: ...

def run_turn(
    agent: Any,
    *,
    user_message: str,
    original_user_message: str,
    messages: list,
    effective_task_id: str | None,
    should_review_memory: bool,
    turn_id: str,
) -> dict: ...
# success keys: final_response, messages, api_calls, interrupted, completed, partial, error, usage
# messages: the caller's list with the assistant reply appended in place.
# completed is true unless the turn was interrupted. partial is the opposite.
# error is None on success. agent_persisted is set when the session flush returns true.
# Calls admit(agent, on_refuse_close=close_proc) before spawn.
# Computes is_ephemeral_turn at start. finally: dispose(); if ephemeral, close_proc
# (teardown errors suppressed so they do not mask the turn).
# A monkeypatched admit may still return before spawn:
#   error="caller_kind_refused:<kind>", api_calls=0, interrupted=False
# rate-limit keys: error in {rate_limit, billing, upstream_rate_limit}, api_calls=1

def close_session(agent: Any) -> None: ...
```

`run_turn` return `usage` uses Hermes snake_case copied from ACP camelCase: `input_tokens`, `output_tokens`, `cached_read_tokens`, `cached_write_tokens`, `thought_tokens`, `total_tokens`. These are the turn-stream counters. They are not a `/usage` quota poll. Absent usage omits the key rather than inventing zeros.

`seed_turn` drops a trailing message whose text equals the current `user_message`, returns `""` when nothing remains, and the caller joins a non-empty seed as `seed + "\n\n" + user_message`. The seed body is wrapped in the transcript fence named in the LLD.

Spawn and `agy models` take `env = os.environ.copy()` and then pop `HERMES_DELEGATED_MCP_SOCKET`, `HERMES_DELEGATED_MCP_BOOTSTRAP`, and `HERMES_HOME` on that copy. `os.environ` itself is not mutated.

## Fork `plugin_api.json` entries (deploy contract)

Twelve symbols, six groups. Spellings are `module:Name`.

| Group | Entries |
| --- | --- |
| `agent.transports.delegated_mcp_uds` | `acquire_listener`, `release_listener`, `register_child`, `unregister_child`, `bridge_path` |
| `agent.delegated_mcp_scope` | `derive_caller_kind` |
| `agent.transports.hermes_tools_mcp_server` | `HERMES_TOOLS_MCP_SERVER_NAME` |
| `tools.approval` | `is_approval_bypass_active`, `request_tool_approval`, `check_all_command_guards` |
| `tools.thread_context` | `propagate_context_to_thread` |
| `gateway.session_finite` | `finite_turn_required` |

Already public, not part of this fork edit: `providers`, `providers.base` (`ProviderProfile`), `agent.delegated_runtime:DelegatedRuntimeSpec`, `agent.turn_recovery:activate_delegated_runtime_fallback`, `agent.interrupt_control:register_delegated_interrupt_hooks`, `hermes_constants` (`get_hermes_home`), `agent.runtime_cwd:resolve_agent_cwd`, `agent.redact:redact_sensitive_text`, `PluginContext.session_surface`. v0.1.1 does not import `hermes_cli.plugin_session:session_source`.

Not imported: `hermes_cli.providers`, `tools.approval_context`, `hermes_home_key`.

`register_child` together with `bridge_path` lets another plugin in the same process impersonate an operator lease. Fork review should scope `register_child` to callers that hold `delegated_runtime`, or record that limit as a follow-up. `request_tool_approval` is called only with `rule_key=""`. `check_all_command_guards` is the only path for execute and `CommandLine` requests, and bypass does not run before it.

## Wire contracts the ACP client must speak

Provider of the wire is unmodified `agy acp` 1.5.x (observed 1.5.21). Consumer is `acp_client`.

| RPC | Direction | Params | Result |
| --- | --- | --- | --- |
| `initialize` | client request | `protocolVersion: 1` (int), `clientCapabilities: {}`, `clientInfo` `{name: hermes-agy, version: 0.2.20}` | `protocolVersion`, `agentInfo`, `agentCapabilities`, `authMethods` |
| `session/new` | client request | `cwd`, `mcpServers` list (always one `hermes-tools` entry), optional `additionalDirectories` | `sessionId`, `models`, `modes`, `configOptions`, `_meta` |
| `session/resume` | client request | `sessionId`, `cwd`, `mcpServers` | same result keys as `session/new` |
| `session/load` | client request | same as resume | same. Sent only after resume fails |
| `session/set_model` | client request | `sessionId`, `modelId` | `{}` |
| `session/set_config_option` | client request | `sessionId`, `configId`, `value` | `{configOptions}` |
| `session/prompt` | client request | `sessionId`, `prompt: [{type: "text", text}]` | `{stopReason, usage}` |
| `session/cancel` | client notification | `sessionId` | none |
| `session/update` | server notification | `sessionId`, `update.sessionUpdate` | none |
| `session/request_permission` | server request | `sessionId`, `toolCall`, `options` | one result: selected `allow` or `deny`, or `cancelled` |

`session/steer`, `newSession`, and `session/create` are not contracts. Trial showed `-32601`. Mid-turn steering uses a concurrent `session/prompt` request on the same `sessionId`.

A single `threading.Lock` guards the set of claimed permission ids and the stdin-closed flag. Exactly one writer emits the JSON-RPC result for a given id.

`mcpServers[0]` when the listener is held:

```json
{
  "name": "hermes-tools",
  "command": "<HERMES_PYTHON>",
  "args": ["-m", "agent.transports.hermes_tools_mcp_server"],
  "env": [
    {"name": "HERMES_DELEGATED_MCP_SOCKET", "value": "<bridge_path()>"},
    {"name": "HERMES_DELEGATED_MCP_BOOTSTRAP", "value": "<process-local secret>"},
    {"name": "HERMES_HOME", "value": "<HERMES_HOME>"},
    {"name": "PYTHONPATH", "value": "<HERMES_AGENT_ROOT>"}
  ]
}
```

`mcpServers[0]` when `acquire_listener()` is false (degraded, still attached):

```json
{
  "name": "hermes-tools",
  "command": "<HERMES_PYTHON>",
  "args": ["-m", "agent.transports.hermes_tools_mcp_server"],
  "env": [
    {"name": "HERMES_HOME", "value": "<HERMES_HOME>"},
    {"name": "PYTHONPATH", "value": "<HERMES_AGENT_ROOT>"}
  ]
}
```

No `type` field in either shape. Degraded mode does not call `register_child`. The MCP server then serves the 19 stateless `EXPOSED_TOOLS` and omits the 11 session tools.

Permission `options[].kind` is `allow_once` or `reject_once` when agy sends the Trial shape. If the chosen kind is missing, the plugin does not select `allow_always`, `allow_session`, or `options[0]`. It uses `reject_once` when that option exists, otherwise `{"outcome":{"outcome":"cancelled"}}`.

## Cycle check

- `register` depends on Hermes provider and delegated-runtime APIs. Those APIs do not import this plugin.
- `runtime` depends on `session_proc`, `approval_policy`, `history_seed`, and interrupt hooks. None of those import `runtime.run_turn` at module level. `session_proc` calls `approval_policy.decide`, `mcp_attach`, `project_dirs`, `acp_client`, and `model_catalog`. Those do not import `session_proc`. `admit` does not call `session_proc`. `run_turn` calls `close_proc` after an ephemeral turn, which does not re-enter `admit`.
- `approval_policy` depends on fork approval, `derive_caller_kind`, `finite_turn_required`, and `redact_sensitive_text`. It does not start `agy` and it does not read session source.
- `mcp_attach` depends on the UDS module, including `bridge_path`. The UDS module does not import the plugin. `release_listener` is paired with each successful `acquire_listener`.
- `project_dirs` depends on the filesystem, SQLite, and `get_hermes_home`.
- `history_seed` depends on its arguments and `redact_sensitive_text`.
- `model_catalog.list_models` and `fetch_picker_models` may start a short-lived `agy models` process from a copied env. `agy_account_status` does not spawn, and it does not read a token or a home path. Neither opens an ACP session or calls `session_proc`. `register` does not call either helper.
- The fork JSON is a deploy-time list. It does not load the plugin.
- Core lease issue/revoke wraps `run_turn` and does not call back into `mcp_attach`.

No build step generates a contract another build step consumes. No import-time spawn. No unload path that re-enters `register`.
