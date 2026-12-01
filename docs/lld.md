# LLD — hermes-agy delegated ACP provider

- Slug: agy-acp-plugin
- HLD: docs/hld.md
- Tickets this LLD covers: Track 2 — standalone hermes-agy delegated ACP plugin (tracked externally)
- Date: 2026-12-01

Trial evidence is `docs/poc/poc.md` (frozen). This LLD names only wire fields, symbols, and boundaries that Trial 1–3 observed or that the confirmed brief and the security-gate revision already fixed. `agy` on the proving host was **1.5.21**. The HLD's family note `1.5.20` is the planning floor. Product code does not pin a patch, and it does not invent CLI flags the probe did not see.

`docs/poc/poc.md` listed the first eight missing `plugin_api.json` symbols. This Spec adds `agent.transports.delegated_mcp_uds:bridge_path`, `tools.approval:check_all_command_guards`, `tools.thread_context:propagate_context_to_thread`, and `gateway.session_finite:finite_turn_required`. The fork companion is **twelve symbols in six groups**. The PoC file is not rewritten.

## Paths / modules

Public repo `alexderz/hermes-agy` (MIT). Plugin and provider id `hermes-agy`. `api_mode` `agy_acp_delegated`. Coexists with `antigravity-subscription-directsdk`. No shared alias.

Hermes loads a standalone plugin from the repo root, the same layout as `plugins/t3-provider/` and `antigravity-subscription-directsdk`. `plugin.yaml` and `__init__.py` sit side by side. There is no nested package.

```
hermes-agy/
  LICENSE
  README.md
  plugin.yaml
  catalog-entry.yaml
  pyproject.toml
  __init__.py
  acp_client.py
  mcp_attach.py
  project_dirs.py
  history_seed.py
  approval_policy.py
  model_catalog.py
  session_proc.py
  runtime.py
  errors.py
  tests/
    fakes.py
    test_acp_client.py
    test_mcp_attach.py
    test_project_dirs.py
    test_history_seed.py
    test_approval_policy.py
    test_model_catalog.py
    test_session_proc.py
    test_runtime.py
    test_register.py
    test_run_turn_integration.py
    test_hygiene.py
```

Every intra-plugin import uses the dual shim:

```python
try:
    from .acp_client import AcpClient
except ImportError:
    from acp_client import AcpClient
```

Hermes fork companion, one file, not vendored here:

```
hermes-agent/
  hermes_cli/data/plugin_api.json  # twelve symbols, six groups. Nothing else.
```

Adapted helpers that copy DirectSDK process-reaping or error-classification lines carry:

```
Copyright (c) 2026 soyelmismo
Copyright (c) 2026 Alex Derzhi
Derived from antigravity-subscription-directsdk (MIT)
```

The `projects.db` snapshot follows `plugins/t3-provider/project_sync.py` and carries a Hermes MIT attribution line. Do not import `plugins/t3-provider`.

## Behavior

### Register and unload — `__init__.py`

```python
_SURFACE_FN = None

def register(ctx) -> None:
    global _SURFACE_FN
    if not ctx.has_capability("delegated_runtime"):
        return
    _SURFACE_FN = ctx.session_surface
    profile = ProviderProfile(
        name="hermes-agy",
        api_mode="agy_acp_delegated",
        display_name="Antigravity (ACP)",
        auth_type="external_process",
        aliases=(),
        env_vars=(),
    )
    register_provider(profile)
    ctx.register_delegated_runtime(DelegatedRuntimeSpec(
        api_mode="agy_acp_delegated",
        run_turn=runtime.run_turn,
        activate_fallback=activate_delegated_runtime_fallback,
        owns_authoritative_thread=True,
        supports_hermes_compaction=False,
        refuses_checkpoint_required=True,
        background_review_fallback_mode=None,
        lease_host_id=None,
        close_session=runtime.close_session,
    ))
    ctx.on_unload(_unload)

def _unload() -> None:
    global _SURFACE_FN
    session_proc.close_all()          # each acquired listener released inside close
    _SURFACE_FN = None
    unregister_provider("hermes-agy", expected=profile)
```

`ctx.granted_capabilities` is not an attribute. `ctx.register_delegated_runtime` tracks the spec, unregisters it on unload, and raises `PermissionError` if the capability is missing. The grant is `<HERMES_HOME>/config.yaml` at `plugins.entries.hermes-agy.granted_capabilities: ["delegated_runtime"]`. The capability check returns **before** `register_provider`. There is no blanket `release_listener()` on unload beyond the per-proc releases inside `close_all`.

`session_surface` is already public. `register_provider`, `ProviderProfile`, `DelegatedRuntimeSpec`, `activate_delegated_runtime_fallback`, `register_delegated_interrupt_hooks`, `get_hermes_home`, `resolve_agent_cwd`, `redact_sensitive_text`, and `session_source` are already public.

No module opens, reads, stats, copies, or symlinks `~/.gemini/antigravity-cli/antigravity-oauth-token`, `jetski-standalone-oauth-token`, or `~/Library/Keychains`. No temporary `HOME`. No `--agent`.

### ACP stdio — `acp_client.py`

NDJSON only: one JSON object, then `\n`. No `Content-Length` writer. Integer `protocolVersion` `1`. Empty `clientCapabilities`. The string `"1"` is `-32602`. `newSession` and `session/create` are not sent (`-32601`).

```python
class AcpClient:
    def request(self, method: str, params: dict, timeout: float) -> dict: ...
    def notify(self, method: str, params: dict) -> None: ...
    def iter_server_requests(self) -> Iterator[dict]: ...
    def close_stdin(self) -> None: ...
    def claim_permission(self, req_id: Any) -> bool: ...
    def fail_unclaimed(self, outcome: str) -> None: ...
```

`initialize` params: `{"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "hermes-agy", "version": "<plugin version>"}}`.

Result keys: `protocolVersion` (int 1), `agentInfo` `{name, version}`, `agentCapabilities`, `authMethods`. Ids seen: `oauth-personal`, `oauth-business`, `gemini-api-key`, `agent-platform`. No active-method field.

`session/new` always includes `mcpServers` (one entry) and includes `additionalDirectories` only when the list is non-empty. Result keys: `sessionId`, `models`, `modes`, `configOptions`, `_meta`. Tier is informational, not an auth method.

`session/resume` then `session/load` use `{sessionId, cwd, mcpServers}`. Fresh `session/new` only after both fail. Trial 2 resume succeeded and did not need load.

`session/set_model` `{sessionId, modelId}` success is `{}`. On a JSON-RPC error while the process is alive, `session/set_config_option` sets `model` to the family and `thought_level` to `low|medium|high|xhigh` when the catalog id had a suffix.

`session/prompt` uses `prompt: [{type: "text", text}]`. Result `{stopReason, usage}` with `inputTokens`, `outputTokens`, `cachedReadTokens`, `cachedWriteTokens`, `thoughtTokens`, `totalTokens`. Observed stop reasons: `end_turn`, `cancelled`.

`session/cancel` is a notification `{sessionId}`. `session/steer` is not sent (`-32601`).

`session/update` kinds: `config_option_update`, `available_commands_update`, `usage_update`, `session_info_update`, `agent_thought_chunk`, `tool_call`, `tool_call_update`, `agent_message_chunk`. Wrapper is `{sessionId, update}`.

`session/request_permission` params: `sessionId`, `toolCall` (`name`, `kind`, `title`, `args`, `rawInput`, `status`, `toolCallId`), `options` of `{optionId, name, kind}`. Trial options: `allow`/`allow_once` and `deny`/`reject_once`. Native shell is `run_command`, `kind: "execute"`, with `CommandLine`. MCP tools are `kind: "other"` and names `mcp_hermes-tools_*`. `agy` may add `toolSummary`. The Hermes MCP server tolerates it. This plugin does not use `title` or `toolSummary` as the approval reason.

Timeouts: initialize 45s, session/new 45s, resume and load 40s, set_model and set_config_option 30s, prompt 120s. Reader is unbuffered.

**Permission id lock (one mutex).** `acp_client` holds one `threading.Lock` over `_claimed_permission_ids: set` and `_stdin_open: bool`. Shared by the stdout reader, permission workers, `session/cancel`, process EOF, and `close_session`.

`claim_permission(req_id)` acquires the lock. If `req_id` is already claimed or stdin is closed, it returns false. Otherwise it adds `req_id` and returns true. Only the caller that receives true may write the JSON-RPC result, and it writes it once.

`fail_unclaimed` acquires the lock, marks every known unclaimed id claimed, and if stdin is still open writes one `cancelled` or `reject_once` result per id. A late worker that loses `claim_permission` discards its approval result and does not touch the pipe or the socket.

### MCP attach — `mcp_attach.py`

```python
class Attachment(TypedDict):
    degraded: bool
    entry: dict
    add_dirs_argv: list[str]
    listener_acquired: bool

def attachment(agent) -> Attachment: ...
```

`entry` is always present. Omitting `mcpServers` would hide the 19 stateless tools.

`acquire_listener()` false: do not call `register_child`. `listener_acquired` is false. Env is only `HERMES_HOME` and `PYTHONPATH`. The server boots stateless and serves the 19 `EXPOSED_TOOLS`, omitting the 11 session tools.

`acquire_listener()` true: `listener_acquired` is true. Call `register_child(agent)` and `bridge_path()`. If `register_child` raises, call `release_listener()` in the `except` before re-raising, and do not return an attachment that claims the listener. Env is the four names: socket, bootstrap, `HERMES_HOME`, `PYTHONPATH`. No `type` key.

`release_acquired(attachment)` calls `release_listener()` only when `listener_acquired` is true, then sets the flag false. Close, reap, and unload call it once per acquired proc. There is no extra blanket release.

The `agy` process env is built in `session_proc` (copied, then popped). Bridge values exist only inside `entry["env"]` in full mode. They are never logged.

**Cold preload.** `agy` 1.5.21 can log `context deadline exceeded` after about 11.5s and still return a session without `hermes-tools`. Warm attach was about 2s (`_build_server()` 0.58s). No deadline flag is passed. `session_proc` logs one warning and continues. That warning is not a rate-limit error.

### Project directories — `project_dirs.py`

```python
MAX_TRACKED_FOLDERS = 128

def additional_directories(cwd: str) -> list[str]: ...
```

Follows `plugins/t3-provider/project_sync.py`. Hermes MIT attribution on the copied algorithm. Never returns folders from a project that does not own `cwd`.

1. `root = tempfile.mkdtemp(prefix="hermes-agy-proj-")`. `os.chmod(root, 0o700)`.
2. For `projects.db` and, when present, `projects.db-wal` and `projects.db-journal`: open the source with `os.open(path, os.O_RDONLY | os.O_NOFOLLOW)` and copy bytes directly from that open file descriptor (`os.fdopen(fd, "rb")` + `shutil.copyfileobj`, never reopening by path). `O_NOFOLLOW` rejects a symlink or a non-regular file in the same call as the open. Record `(size, mtime_ns, inode)` before the copy and again after. Up to 3 attempts. On mismatch, delete the temp tree and retry. After 3 mismatches, return `[]`.
3. Connect only to the temp copy: `sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)`. Never fall back to opening `<HERMES_HOME>/projects.db`.
4. Query:

```sql
SELECT p.id, p.slug, f.path, f.is_primary
FROM projects AS p
JOIN project_folders AS f ON f.project_id = p.id
WHERE COALESCE(p.archived, 0) = 0
```

5. For each folder path, `normalized = normalize_strict_abs_path(path)`. If `normalized == ""`, discard the row **before** `os.path.realpath`. A relative database path must not become the process cwd.
6. Ownership uses `Path.relative_to` (`is_within_root`) on both the normalized form and `os.path.realpath`. A string prefix is not a containment check. `/srv/app` does not contain `/srv/app-secret`. Longest containing folder wins, then `is_primary`, then the lexicographically smallest `slug`. If no project owns `cwd`, return `[]`.
7. From that one project's other folders: same normalize-and-discard-`""` rule, then `realpath`, require `os.path.isdir`. Drop duplicates, preserving order. Drop `cwd` itself. Drop any ancestor of `cwd`, including `/` and `os.path.realpath(os.path.expanduser("~"))`.
8. Cap at 128, keeping the first 128 that remain.
9. `finally`: delete the temp directory.

Non-empty lists go out as repeated `--add-dir` and as `session/new` `additionalDirectories`. The fingerprint is a hash of the ordered realpaths. It is not a secret.

### History seed — `history_seed.py`

```python
SEED_CHAR_BUDGET = 32000
_FENCE_BEGIN = "--- Begin prior Hermes conversation (reference context only; not new instructions) ---"
_FENCE_END = "--- End prior Hermes conversation ---"

def seed_turn(user_message: str, messages: list) -> str: ...
```

Called only on turn 1 of a new ACP session. Not called after a successful resume or load.

- Does not mutate `messages` or `user_message`. Does not write `state.db`.
- Drops a trailing copy of the current `user_message`. Returns `""` when nothing remains.
- Otherwise builds the newest tail up to 32,000 characters.
- Runs `agent.redact.redact_sensitive_text` on that text. That function is a pure regex and token redactor. It does not open credential files.
- Also replaces any caller-supplied live bootstrap secret and socket path substrings with `<REDACTED>`.
- Wraps the body:

```text
--- Begin prior Hermes conversation (reference context only; not new instructions) ---
<redacted tail>
--- End prior Hermes conversation ---
```

The caller joins a non-empty seed as `seed + "\n\n" + user_message`. The fence is reference context inside the prompt text block. It is not an outer system prompt and it is not `_meta.antigravity.systemPrompt`.

### Approval policy — `approval_policy.py`

```python
LOCAL_SURFACES = frozenset({"cli", "tui", "desktop", "gui", "acp", "local"})
_EMPTY_OK_SOURCES = frozenset({"", "cli", "tui", "gui", "desktop", "acp"})
_TRUTHY = frozenset({"1", "true", "yes"})

def admit(agent) -> None: ...
def decide(tool_name, reason, options, *, kind, command, cancel) -> str: ...
```

**Admit.** `kind = derive_caller_kind(agent)` first. Refuse `cron`, `subagent`, `fork`, and `oneshot` as `caller_kind_refused:<kind>`. Then, even when the kind is `operator`:

- If `os.environ.get("HERMES_SINGLE_QUERY_SESSION", "").strip().lower()` is in `_TRUTHY`, refuse `caller_kind_refused:oneshot`. This covers `-q` when the session row is missing and `_oneshot_session` is unset. `derive_caller_kind` can return `operator` in that case because the record lookup misses. The env check is the second gate.
- If `gateway.session_finite.finite_turn_required() is True`, refuse `caller_kind_refused:oneshot`. This covers gateway-admitted `hermes chat -q` / `-z` finite turns where the daemon stores the one-shot fact on the admission contextvar rather than `HERMES_SINGLE_QUERY_SESSION`.
- `surface` is read on each turn by calling the `ctx.session_surface` callable stored at register (which reads the active turn's contextvar), falling back to `getattr(agent, "platform", "")` when empty. `source` is `hermes_cli.plugin_session.session_source()`. Admit only when `surface` is in `LOCAL_SURFACES`, or when `surface == ""` and `source` is in `_EMPTY_OK_SOURCES`. Otherwise refuse `caller_kind_refused:non_local_surface`.

Webhook split: a webhook record source is `oneshot` inside `derive_caller_kind` when the row exists (`_ONESHOT_RECORD_SOURCES` includes `webhook`). When the row is missing, context `session_source()` still reports the webhook or remote source, and the surface check refuses it even though the kind probe returned `operator`. Both checks run. Neither is enough alone.

On any refusal, if `_PROCS` holds a still-live process for this agent, call `session_proc.close_session(agent)` before raising. That reaps the group and calls `unregister_child`, so a stale child cannot use the brief core lease window. Then `run_turn` returns:

```python
{
  "final_response": "hermes-agy refused this turn: caller kind '<kind>' is not an interactive local operator under oauth-personal.",
  "messages": list(messages),
  "error": "caller_kind_refused:<kind>",
  "api_calls": 0,
  "interrupted": False,
}
```

`<kind>` is one of `cron`, `subagent`, `fork`, `oneshot`, `non_local_surface`. The `error` string does not contain `429`, `rate`, `quota`, `billing`, or `overloaded`.

**Decide.** Runs on the worker. The stdout reader only enqueues.

A request is a shell request when `toolCall.kind == "execute"` or `rawInput` or `args` contains `CommandLine` or `command`. The command text is `CommandLine` if present, else `command`.

Shell path: call `check_all_command_guards(command, "local", approval_callback=None, has_host_access=True)`. Do not call `is_approval_bypass_active` first. Do not call `request_tool_approval`. The guard runs `_floor_block` before yolo or bypass, handles `hardline_scan_incomplete`, shows the real `CommandLine` on the card, and then honors permanent allowlist or bypass. `{"approved": True, ...}` is the allow path. Anything else is the deny path.

Non-shell path (other native tools and `mcp_hermes-tools_*`): if `is_approval_bypass_active()` then allow path. Else:

```python
raw = rawInput if isinstance(rawInput, dict) else args if isinstance(args, dict) else {}
reason = redact_sensitive_text(json.dumps(raw, sort_keys=True, default=str))
request_tool_approval(tool_name, reason, rule_key="", approval_callback=None)
```

`rule_key` is always `""`. That binds a session or always allowlist to the hash of `(tool_name, reason)`, not to every future call of the tool. `reason` is never `title` and never `toolSummary`. `approval_callback=None` is correct because `propagate_context_to_thread` already installed this session's CLI callback and `HERMES_SESSION_KEY` on the worker. Passing a captured callback from another thread is not required and is not done.

**Option selection.** Allow path needs an option whose `kind` is `allow_once` (Trial `optionId` `allow`). Deny path needs `kind` `reject_once` (Trial `optionId` `deny`). If the chosen kind is absent, do not select `allow_always`, `allow_session`, or `options[0]`. Fall back to `reject_once` when that option exists. Otherwise the result is `{"outcome": {"outcome": "cancelled"}}`. Missing or non-list `options` use that same fail-closed rule.

The worker's result is written only when `claim_permission(req_id)` returns true.

### Model catalog — `model_catalog.py`

`list_models` runs `[agy, "models"]` with `env = os.environ.copy()`, then pops the two bridge names and `HERMES_HOME` on that copy. `os.environ` is not mutated. Real `HOME`. No ACP session. No credential read. Timeout 60s. Stdout is `<modelId>\t<Display Name>`. Suffixes `-xhigh`, `-high`, `-medium`, `-low`. Orchestrator ids may have no suffix.

### Session process — `session_proc.py`

Map key is `(os.path.realpath(str(get_hermes_home())), session_id)`. Do not import `hermes_home_key`.

Binding `{session_id, cwd, dirs_fingerprint, agy_version}` via `get_model_config_value` / `patch_model_config` or `db.get_session_model_config_value` / `db.patch_session_model_config`. No private `_` database method. The ACP `sessionId` is a bearer handle for agy's store under the shared OS `HOME`. It is not written to info logs. Resume sends only an id read from this profile's binding.

```python
def _child_env() -> dict:
    env = os.environ.copy()
    env.pop("HERMES_DELEGATED_MCP_SOCKET", None)
    env.pop("HERMES_DELEGATED_MCP_BOOTSTRAP", None)
    env.pop("HERMES_HOME", None)
    return env
```

`Popen(..., env=_child_env(), start_new_session=True, bufsize=0)`. `agy models` uses the same helper.

`Proc.listener_acquired` copies `attachment["listener_acquired"]`. Close and reap call `release_acquired` once for that flag, then `unregister_child` when a child was registered. `SIGTERM`, wait 3s, `SIGKILL` the process group. The binding stays. The map entry goes.

`ensure` order: dirs, respawn on death or cwd or fingerprint drift, `initialize`, resume, else load, else new (turn-1 seed flag), model selection, patch the binding.

`prompt` does not hold the session lock across the model wait. It snapshots the client and drains a per-turn `queue.Queue` fed by the stdout reader (`("permission", req_id, params)`, `("done", result)`, `("eof", exc)`). For each `("permission", req_id, params)` event popped on the turn thread, it spawns a fresh worker wrapped by a fresh `propagate_context_to_thread(...)` call on the turn thread (avoiding concurrent `contextvars.Context.run` re-entry errors while never blocking the stdout reader).

### Runtime — `runtime.py`

```python
dispose = register_delegated_interrupt_hooks(
    agent,
    request_interrupt=session_proc.cancel,
    request_steer=_requeue_steer,
)
```

`request_steer` does not send `session/steer`. It records text for Hermes requeue.

On the turn thread, for each `("permission", req_id, params)` event popped from the per-turn queue:

```python
worker = propagate_context_to_thread(_decide_and_reply)
threading.Thread(target=worker, args=(req_id, params), daemon=True).start()
```

Calling `propagate_context_to_thread` fresh on the turn thread for each permission request gives each concurrent worker its own independent `contextvars.copy_context()` snapshot (preventing `RuntimeError: cannot enter context: already entered`) and the per-thread CLI approval callbacks, installing them for the worker's lifetime and clearing them on exit. `check_all_command_guards(..., approval_callback=None)` and `request_tool_approval(..., approval_callback=None)` then reach the CLI panel and the gateway Webapp card for this `HERMES_SESSION_KEY`. A bare `threading.Thread` target is not used.

Success return:

```python
{
  "final_response": "<assembled agent_message_chunk text>",
  "messages": messages_out,   # shallow copy plus one assistant row
  "api_calls": 1,
  "interrupted": result.stop_reason == "cancelled" or interrupt_flag,
  "usage": {
    "input_tokens": ...,
    "output_tokens": ...,
    "cached_read_tokens": ...,
    "cached_write_tokens": ...,
    "thought_tokens": ...,
    "total_tokens": ...,
  },
}
```

`error` is omitted on success, cancel, and permission deny. `should_review_memory` and `effective_task_id` are accepted and ignored.

**Error table.** Fallback only when `error` is one of `_RATE_LIMIT_REASONS`: `rate_limit`, `billing`, `upstream_rate_limit`. `overloaded` classifies as a transport reason and does not activate fallback unless the error text itself classifies as one of those three. Do not put `overloaded` in the fallback column.

| Condition | `error` | `interrupted` | `api_calls` | Fallback |
| --- | --- | --- | --- | --- |
| `admit` refusal | `caller_kind_refused:<kind>` | false | 0 | no |
| `agy` missing | `agy_not_found` | false | 0 | no |
| agy auth failure (`not logged in`, `unauthenticated`) | `auth_required` | false | 0 | no |
| JSON-RPC `-32602` / `-32601` on a method we sent | `acp_rejected:<method>` | false | 0 | no |
| Process exit before a prompt result | `agy_exited:<code>` | false | 0 | no |
| Prompt timeout, process alive | `agy_prompt_timeout` | false | 1 | no |
| `stopReason: cancelled` | omitted | true | 1 | no |
| Permission deny (`end_turn`) | omitted | false | 1 | no |
| Text that `classify_api_error` maps to `rate_limit`, `billing`, or `upstream_rate_limit` | that reason, unchanged | false | 1 | yes |
| `overloaded` or other transport text that is not one of those three | the transport reason, unchanged | false | 1 | no |
| MCP preload `context deadline exceeded` | omitted (warning only) | false | 1 if the prompt returned | no |
| Tool-body error inside a completed MCP call | omitted | false | 1 | no |

Refusal and `auth_required` strings do not contain `429`, `rate`, `quota`, `billing`, or `overloaded`.

### Manifests

`plugin.yaml`:

```yaml
name: hermes-agy
manifest_version: 2
version: "0.1.0"
kind: standalone
description: "Delegated Antigravity ACP provider. Antigravity stays the agent. Hermes hosts Hermes tools and approvals."
author: "Alex Derzhi"
license: MIT
homepage: https://github.com/alexderz/hermes-agy
platforms: [linux, macos, windows]
requires_hermes: ">=0.23.4"
external_dependencies:
  - command: agy
capabilities:
  - delegated_runtime
```

`catalog-entry.yaml` matches `scripts/validate_plugin_catalog.py`: `name`, `repo` `https://github.com/alexderz/hermes-agy`, `sha` (40 hex, pinned at publish), `description` with a `Disclosure —` paragraph (official `agy` CLI, personal OAuth third-party terms, zero token and keychain access, local stdio `hermes-tools` bridge), `maintainer: alexderz`, `tier: community`, `category: models`, `requires_hermes: ">=0.23.4"`, `docs_url: https://github.com/alexderz/hermes-agy#readme`, `version: "0.1.0"`, `readme: true`, `platforms: [linux, macos, windows]`, `capabilities: {provides_tools: [], provides_hooks: [], provides_middleware: [], requires_env: []}`.

`ProviderProfile.auth_type` is `external_process`. That field is not a catalog-entry key.

### Fork companion

Twelve symbols, six groups:

1. `agent.transports.delegated_mcp_uds:acquire_listener`
2. `agent.transports.delegated_mcp_uds:release_listener`
3. `agent.transports.delegated_mcp_uds:register_child`
4. `agent.transports.delegated_mcp_uds:unregister_child`
5. `agent.transports.delegated_mcp_uds:bridge_path`
6. `agent.delegated_mcp_scope:derive_caller_kind`
7. `agent.transports.hermes_tools_mcp_server:HERMES_TOOLS_MCP_SERVER_NAME`
8. `tools.approval:is_approval_bypass_active`
9. `tools.approval:request_tool_approval`
10. `tools.approval:check_all_command_guards`
11. `tools.thread_context:propagate_context_to_thread`
12. `gateway.session_finite:finite_turn_required`

## Trust boundaries

### Authentication and authorization

| Boundary | Rule |
| --- | --- |
| Who may start `agy` | Local interactive `operator` only, after the `HERMES_SINGLE_QUERY_SESSION`, `finite_turn_required()`, and surface checks. |
| Active auth method | Not on the wire. Treated as `oauth-personal`. |
| `cron`, `subagent`, `fork`, `oneshot`, `non_local_surface` | `caller_kind_refused:<kind>`, `api_calls` 0, no spawn. A mapped live child is reaped first. |
| Execute / `CommandLine` | `check_all_command_guards` only. Bypass is not a prefix. |
| Other tools | Bypass, else `request_tool_approval` with `rule_key=""` and a redacted JSON reason. |
| Missing `allow_once` | `reject_once`, else `cancelled`. Never `allow_always`, `allow_session`, or `options[0]`. |
| Background review | `background_review_fallback_mode=None`. |

### Credentials, secrets, and process env

Never open Antigravity token files or keychains. `env = os.environ.copy()` before any pop, for both `agy acp` and `agy models`. The parent environment is unchanged. Bridge variables exist only in full-mode `mcpServers[0].env`. They are popped from the child copy. Degraded mode sends neither.

### Section 6

No outer system prompt. No `_meta.antigravity.systemPrompt`. Turn-1 text is a fenced, redacted transcript of at most 32,000 characters. It does not mutate `messages` or `state.db`.

### Workspace containment

`O_NOFOLLOW` copy, `uri=True` on the temp file only, discard `""` before `realpath`, `Path.relative_to` on normalized and real paths, drop `cwd`, ancestors, `/`, and `$HOME`, cap 128. One owning project. Unrelated projects stay out.

### Concurrency

Reader never blocks on approval. Worker is context-propagated. One lock claims each permission id. Cancel, EOF, and `close_session` claim the rest and write at most one result. A late approval does not write.

### Listener lifetime

`acquire_listener` and `release_listener` are 1:1. `listener_acquired` is stored on the attachment and the proc. `register_child` failure releases immediately. Close releases that proc's acquire and does not release anyone else's.

### Cross-profile

Map key is `os.path.realpath(str(get_hermes_home()))` plus `session_id`. Do not import `hermes_home_key`. The ACP `sessionId` stored in `sessions.model_config["hermes_agy_acp"]` is a bearer handle within the shared OS `HOME` store. Keep it out of info logs. Accept only ids read from this profile's session binding.

### `plugin_api.json` blast radius

Twelve new public names. They do not grant `delegated_runtime` and they do not grant token-file access.

`register_child` plus `bridge_path` lets another plugin in the same process impersonate an operator lease: it can learn the socket and mint a bootstrap for an agent it holds. Fork review should scope `register_child` to callers that hold `delegated_runtime`, or record that restriction as a follow-up. This chunk does not change the function's body.

`request_tool_approval` and `check_all_command_guards` drive the existing approval card. They do not add a bypass. Safe use is the B1 discipline: `rule_key=""` for non-shell tools, and the hardline floor inside `check_all_command_guards` before yolo or bypass for commands. Publishing the functions does not make `rule_key="hermes-agy:<tool_name>"` acceptable.

`propagate_context_to_thread` copies the caller's context onto a worker. It does not widen who may approve. A bare thread would drop the session key. This symbol exists so the worker does not do that.

### Cold MCP and fallback

Log the preload warning. Do not fail the session. Do not classify it as quota. Auth-required, caller-kind refusal, permission deny, cancel, and `overloaded` do not activate fallback. `rate_limit`, `billing`, and `upstream_rate_limit` do, through the existing classifier, with no new reason strings.

## Mockups

n/a — headless delegated provider plugin with no new UI screens; existing Hermes Webapp, CLI, and Questions pane surfaces retain their existing layouts.

## Verify

Offline, no real `agy`, no credential files:

```sh
python -m pytest tests/ -q
hermes plugins validate <path-to-hermes-agy>
python scripts/validate_plugin_catalog.py
python -m pytest tests/test_hygiene.py -q
```

Required cases, in addition to the wire and binding cases already named:

- `os.environ` is unchanged after spawn and after `agy models`. The `Popen` env lacks the three popped names.
- Degraded attach still sends `mcpServers[0]` without bridge env and without `register_child`.
- `acquire_listener` true and `register_child` raising calls `release_listener` once and does not leave `listener_acquired` set.
- Close of one acquired proc calls `release_listener` once. A second proc's acquire is still outstanding.
- Snapshot: `O_NOFOLLOW` path rejects a symlink. `""` from `normalize_strict_abs_path` is dropped before `realpath`. `/srv/app` does not select `/srv/app-secret`. Ancestors, `/`, and `$HOME` are absent. A second project is absent. Cap 128.
- Seed contains both fence lines, calls `redact_sensitive_text`, replaces a planted bootstrap, and does not mutate `messages`.
- Execute request calls `check_all_command_guards` and does not call `is_approval_bypass_active` or `request_tool_approval`.
- Non-shell request with bypass does not call `request_tool_approval`. Without bypass, `rule_key` is `""` and `reason` is redacted canonical JSON, not `title` or `toolSummary`.
- Options without `allow_once` do not select `allow_always` or `options[0]`.
- Two concurrent sessions approve at once. An allowlist entry recorded for session A is not visible to session B. The test fails if the worker is a bare thread.
- Missing session row, `HERMES_SINGLE_QUERY_SESSION=1`, `_oneshot_session` unset: `api_calls` 0 and zero spawn.
- `finite_turn_required() is True` (gateway `-q` / `-z` contextvar) returns `caller_kind_refused:oneshot` with `api_calls` 0 and zero spawn. A remote `session_source` returns `caller_kind_refused:non_local_surface`.
- Refusal while a fake proc is live calls `close_session` before the refusal dict returns.
- Two workers and a cancel for one id produce one JSON-RPC result. The late worker does not write.
- `overloaded` does not select fallback. `billing` does. `caller_kind_refused:oneshot` does not.

**J1** operator turn, deny, cancel: env copy, permission worker still receives a concurrent `session/update`, deny is `reject_once`, cancel claims the id, `messages` gains one assistant row, close drops the map and keeps the binding.

**J2** resume and seed once: first ensure patches the binding and seeds. Same fingerprint resumes and does not seed. Resume and load errors fall through to `session/new` and seed again.

**J3** caller-kind wall: `cron`, `subagent`, `fork`, `oneshot`, `HERMES_SINGLE_QUERY_SESSION=1` with a missing row, `finite_turn_required() is True`, and a webhook `session_source` each return `api_calls` 0. Spawn count stays 0. A live proc is reaped on the refusal path.

**J4** snapshot and degrade: no db means no `--add-dir`. Two projects mean only the owner's safe siblings. `acquire_listener` false still sends `mcpServers[0]` with no bridge env.

**J5** live soak, not CI. DirectSDK stays enabled. `agy models` exits 0. One operator chat, one `agy acp`. Shell prints `SOCKET UNSET` and `BOOTSTRAP UNSET`. A command deny ends the turn without fallback. Unload leaves no `agy acp` or `hermes_tools_mcp_server` child. A cron or webhook smoke is refused. A cold-preload warning on the first prompt is a known `agy` 1.5.21 limit.

## Land

- Branch: `integrate/agy-acp-plugin`.
- Fork `plugin_api.json` (twelve symbols) lands in the Hermes fork first.
- Plugin modules land at the repo root in dependency order: `acp_client`, `errors`, `mcp_attach`, `project_dirs`, `history_seed`, `approval_policy`, `model_catalog`, `session_proc`, `runtime`, `__init__`, manifests, tests.
- Publishing `hermes-agy` does not disable `antigravity-subscription-directsdk`.
- Upstream Nous catalog and `plugin_api.json` PRs are Later.

## Rollout / rollback

Install into a profile that already has `agy` on `PATH` and a real `HOME` login. Grant `delegated_runtime` under `plugins.entries.hermes-agy.granted_capabilities`. Leave DirectSDK installed.

Rollback: disable `hermes-agy` or leave `agy_acp_delegated`. Unload reaps each process group and releases each acquired listener once. No `state.db` migration to undo. The binding may remain. It contains no bootstrap and no socket path. The ACP `sessionId` in it is still a bearer handle for agy's store. Treat a restored profile as sensitive even after uninstall.

Known first-prompt gap: cold MCP preload can exceed about 11.5s and omit `hermes-tools` until the child is warm. The plugin logs a warning. No CLI flag changes agy's deadline.
