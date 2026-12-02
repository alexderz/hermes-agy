# Chunk — agy-acp-plugin

- Type: Epic
- Slug: agy-acp-plugin
- HLD: docs/hld.md
- LLD: docs/lld.md
- PoC: docs/poc/poc.md
- Date: 2026-12-01
- Land path: integrate/agy-acp-plugin (serialized local merge-and-delete item lands)

This file is the chunk index. Item bodies live in the HLD and the LLD. Upstream Nous PRs are Later. `docs/poc/poc.md` is the frozen Trial 3 record. It listed the first eight missing `plugin_api.json` symbols. Spec later added `bridge_path`, `check_all_command_guards`, `propagate_context_to_thread`, and `finite_turn_required`. The fork companion is twelve symbols in six groups.

## Why this slice, why now

Hermes can hand a whole turn to an external runtime, and Track 1 already provides the stdio lease and the `hermes-tools` UDS bridge. Operators still have no catalog-ready provider that runs unmodified `agy acp` as the agent while Hermes keeps Hermes tools, approvals, and the interactive single-user boundary. The two existing Antigravity plugins take the other roads: one stages credential files into a temporary `HOME`, and the other refuses Antigravity's native tools. Trial 1–3 on `agy` 1.5.21 closed the wire questions. Spec can lock the plugin.

## Done

- `docs/comparables.md`, `docs/hld.md`, `docs/chunk.md` (Plan).
- `docs/poc/` frozen Trial record, including `docs/poc/poc.md`. Conclusion `proceed`.
- `docs/lld.md` and `docs/contracts.md` (Spec).

Done means the design is accepted and the land below is merged. Writing this file does not mark the code items done.

## Children

| Id | What | Notes |
| --- | --- | --- |
| `plugin-root` | Repo-root layout | `plugin.yaml` beside `__init__.py`. Same shape as `plugins/t3-provider/` and `antigravity-subscription-directsdk`. Dual import shim `try: from .X import ... except ImportError: from X import ...`. |
| `acp-stdio` | NDJSON JSON-RPC client | Integer `protocolVersion: 1`. Empty `clientCapabilities`. No `Content-Length` writer. No Hermes imports. One lock claims each `session/request_permission` id before a single response is written. |
| `mcp-attach` | Listener ref counted 1:1 with each successful `acquire_listener()` | `mcpServers[0]` is always sent. Full env is `[{name, value}]` including the two bridge vars and `bridge_path()`, no `type`. Degraded (`acquire_listener()` false): same entry with only `HERMES_HOME` and `PYTHONPATH`. No `register_child`. Stateless 19 tools still load. `release_listener()` once per acquired attachment, including when `register_child` raises. |
| `project-dirs` | Read-only `projects.db` snapshot of the one owning project | Copy db plus regular `-wal` and `-journal` with `os.O_NOFOLLOW`. Pre/post `stat`, up to 3 attempts. SQLite `sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)` on the temp copy only. Discard `normalize_strict_abs_path` results that are `""` before `realpath`. Ownership uses `Path.relative_to`, not string prefix. Drop `cwd`, ancestors of `cwd` (including `/` and `$HOME`), and non-directories. Cap `MAX_TRACKED_FOLDERS = 128`. Pass `--add-dir` and `additionalDirectories`. |
| `history-seed` | Turn-1 conversation text | 32,000 characters. `agent.redact.redact_sensitive_text` plus live bootstrap/socket replacement. Transcript fence, then `\n\n` and the user message. Drop a trailing copy of the current `user_message`. Return `""` when nothing prior remains. No system prompt. No `_meta.antigravity.systemPrompt`. Does not mutate `messages` or `state.db`. Skipped after a successful resume or load. |
| `approval-policy` | Admit and `session/request_permission` | Fail closed as `oauth-personal`. Admit only a local interactive `operator`. Refuse `cron`, `subagent`, `fork`, `oneshot` (including `HERMES_SINGLE_QUERY_SESSION` and `finite_turn_required()`), and `non_local_surface`. A refusal reaps a still-live child for that agent before returning. Execute/`CommandLine` requests call `check_all_command_guards` and are never skipped by bypass. Other tools use `is_approval_bypass_active` then `request_tool_approval(..., rule_key="", approval_callback=None)` with a redacted canonical JSON `reason`. Permission worker is wrapped in `propagate_context_to_thread`. |
| `model-catalog` | `agy models` | Real `HOME`. `os.environ.copy()` then pop bridge vars. Parent `os.environ` is not mutated. Zero ACP. Zero credential reads. Effort suffixes `-low`, `-medium`, `-high`, `-xhigh`. Turn-stream `usage` is forwarded. `/usage` quota polling stays out of scope. |
| `session-proc` | Sole writer of the process map and `sessions.model_config["hermes_agy_acp"]` | Map key is `os.path.realpath(str(get_hermes_home()))` plus `session_id`. Do not import `hermes_home_key`. Binding `{session_id, cwd, dirs_fingerprint, agy_version}` via `get_model_config_value` / `patch_model_config` (or the `db.get_session_model_config_value` / `db.patch_session_model_config` pair). No private `_` db calls. The ACP `sessionId` is a bearer handle inside the shared OS `HOME` store: keep it out of info logs and resume only an id read from this profile's binding. Resume, then load, then new. `session/cancel`. Idempotent `close_session`. Spawn env is a copy of `os.environ` with the three names popped. |
| `runtime` | `DelegatedRuntimeSpec.run_turn` and `close_session` | Return dict includes `messages` (the caller's list plus the assistant reply), `completed`, `partial`, and `error` (`None` on success). Hooks use `request_interrupt` and `request_steer`. No `session/steer`. Fallback only for `rate_limit`, `billing`, and `upstream_rate_limit`. |
| `manifests` | `plugin.yaml`, `catalog-entry.yaml`, `LICENSE` | `plugin.yaml` is manifest_version 2, `kind: standalone`, `capabilities: [delegated_runtime]`. The grant lives in `<HERMES_HOME>/config.yaml` at `plugins.entries.hermes-agy.granted_capabilities`. Catalog entry matches `scripts/validate_plugin_catalog.py`. MIT. Attribution on adapted DirectSDK and snapshot lines. DirectSDK stays enabled. `ProviderProfile.auth_type` is `external_process`. |
| `fork-plugin-api` | Hermes fork `hermes_cli/data/plugin_api.json` only | Twelve symbols in six groups. Not vendored in this repo. See the row below. |
| `tests` | Fake-backed unit tests plus one `run_turn` integration | J1–J4 offline. J5 is live soak, not CI. Includes the two-session allowlist isolation test and the `-q` env refusal test. |

### `fork-plugin-api`

Add these entries and no others. Twelve symbols, six groups:

1. `agent.transports.delegated_mcp_uds`: `acquire_listener`, `release_listener`, `register_child`, `unregister_child`, `bridge_path`
2. `agent.delegated_mcp_scope:derive_caller_kind`
3. `agent.transports.hermes_tools_mcp_server:HERMES_TOOLS_MCP_SERVER_NAME`
4. `tools.approval`: `is_approval_bypass_active`, `request_tool_approval`, `check_all_command_guards`
5. `tools.thread_context:propagate_context_to_thread`
6. `gateway.session_finite:finite_turn_required`

Already public, so they are not this row: `providers` (`register_provider`, `unregister_provider`), `providers.base` (`ProviderProfile`), `agent.delegated_runtime:DelegatedRuntimeSpec`, `agent.turn_recovery:activate_delegated_runtime_fallback`, `agent.interrupt_control:register_delegated_interrupt_hooks`, `hermes_constants` (`get_hermes_home`), `agent.runtime_cwd:resolve_agent_cwd`, `agent.redact:redact_sensitive_text`, `hermes_cli.plugin_session:session_source`, and `PluginContext.session_surface`.

Do not publish `hermes_cli.providers` or `tools.approval_context`. Product code uses `providers` / `providers.base` and `tools.approval`. Shell and execute requests go through `check_all_command_guards`. Other tools use `request_tool_approval` with `rule_key=""`.

`register(ctx)` calls `ctx.has_capability("delegated_runtime")` and returns before `register_provider` when that is false. `ctx.register_delegated_runtime` tracks the spec, unregisters it on unload, and raises `PermissionError` if the capability is missing. `register` also stores the `ctx.session_surface` callable so `admit` invokes it per turn for the local-surface check.

Publishing `register_child` and `bridge_path` lets another plugin in the same process impersonate an operator lease if it calls them. Fork review should scope `register_child` to `delegated_runtime`-granted callers, or track that as a follow-up. `request_tool_approval` and `check_all_command_guards` stay safe only with `rule_key=""` and the hardline floor. Bypass must not run before `check_all_command_guards` on a command.

## Wave view

One wave of design (this Spec), then serialized item lands on `integrate/agy-acp-plugin`. The fork JSON lands before `hermes plugins validate` is expected to be Rule 9 clean. Plugin items follow the LLD land order. No parallel writers of the binding key.

## Blocked by

- Track 1 local stdio delegated-MCP UDS bridge (`DelegatedRuntimeSpec`, lease, `hermes_tools_mcp_server`). Those modules exist. This chunk does not reimplement them.
- Operator has unmodified `agy` on `PATH` and an existing login under the real `HOME`. Verified family is `agy` 1.5.21. The plugin does not pin a patch and does not read token files.
- Operator grant `plugins.entries.hermes-agy.granted_capabilities: ["delegated_runtime"]` in `<HERMES_HOME>/config.yaml`.

## Blocks

- A later Nous catalog PR and a later upstream `plugin_api.json` PR. Both are out of this chunk.
- Any product work that assumed `session/steer`, string `protocolVersion`, `Content-Length` framing, a `type: stdio` MCP field, an active `authMethod` id on the ACP wire, a dump of every folder in `projects.db`, or `rule_key="hermes-agy:<tool_name>"`.

## Risks

- Cold MCP preload. `agy` 1.5.21 can log `context deadline exceeded` after about 11.5s on a cold child, open the session anyway, and omit `hermes-tools` on that first prompt. Warm attach observed at about 2s. The plugin logs a warning and does not invent a deadline flag. Spec detail is in `docs/lld.md`.
- Rule 9. Until the twelve fork symbols land, `hermes plugins validate` warns. The plugin still must not import `tools.approval_context` or `hermes_cli.providers`.
- Caller kind. Active auth method is not on the wire. Every session is treated as `oauth-personal`. `oneshot`, unattended, and non-local surfaces stay refused. This Spec does not relax that.
- Workspace leak. String-prefix matching and ancestor paths would hand Antigravity the wrong trees, including `/` and `$HOME`. The snapshot uses `Path.relative_to`, drops ancestors, and returns siblings of the single project that owns `cwd`, or nothing.
- Alias clash with DirectSDK. Provider id `hermes-agy`, `api_mode` `agy_acp_delegated`. Soak keeps DirectSDK enabled.
- Same-process lease impersonation. `register_child` plus `bridge_path` are powerful. Fork review should restrict `register_child` to `delegated_runtime`-granted callers.
- Command bypass. A yolo flag must not skip the hardline floor. Execute requests always call `check_all_command_guards` first.

UX: n/a — headless delegated provider plugin with no new UI screens; existing Hermes Webapp, CLI, and Questions pane surfaces retain their existing layouts.
