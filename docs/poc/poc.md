# PoC — agy 1.5.21 ACP wire, bridge, workspace resume, and Rule 9

- Date: `2026-12-01`
- HLD: `../hld.md`
- Ticket: `n/a — tracked in external project tracker`

Rules for this folder are in [`README.md`](README.md). In short: this is a frozen record, not product code, and nothing here is imported into or merged with product paths.

## Question

The HLD left these wire and policy facts open. Trial had to prove them on live `agy` before Spec locks fields:

1. **Session wire and the bridge.** Exact `initialize` and `session/new` framing, including `mcpServers` env shape. List and invoke one stateless `hermes-tools` tool and one session tool across the UDS bridge. Show `HERMES_DELEGATED_MCP_SOCKET` and `HERMES_DELEGATED_MCP_BOOTSTRAP` are absent from the environment Antigravity's shell observes. Capture `session/request_permission` and the allow response. Capture model and effort selection. Capture `session/update` frames. After the turn, show lease revocation fails closed. Note whether any ACP method accepts a user message while a turn is in flight.
2. **Workspace, resume, cancel, reaping.** `--add-dir` versus `session/new` `additionalDirectories`. `session/resume` (and `session/load` if resume fails) across a process restart with a fresh `mcpServers` attachment and conversation continuity without a Hermes re-seed. Permission deny. `session/cancel`. Process-group reap leaves no `agy` or `hermes_tools_mcp_server` orphan.
3. **Auth observation, model table, validate.** Observe auth without opening credential files. Parse `agy models`, including effort suffixes. Run Hermes plugin validation against current `plugin_api.json` and record every Rule 9 symbol still missing. Classify `derive_caller_kind` for `operator`, `subagent`, `fork`, `cron`, `oneshot`, and a probe error.

## Setup

- Live binary: `agy` **1.5.21** (`agy acp` agent info `Antigravity ACP Server` `1.5.21`). The HLD named family `1.5.20`. This record uses the version the binary printed.
- Client framing sent by the trial scripts: **NDJSON only** (one JSON object, then a newline). `initialize` `protocolVersion` is the integer `1`. Empty `clientCapabilities`. Client info name `agy-acp-trial`.
- Spawn argv for a normal session: `[<AGY_BIN>, acp]`. No `--agent`, no temporary `HOME`, no `--dangerously-skip-permissions`, no `--process-per-session`. `HOME` stayed the operator's real home. `HERMES_HOME` was a disposable scratch profile. Bridge env vars were popped from the `agy` process environment and placed only on the `mcpServers` child.
- MCP child shape that `session/new` accepted: a JSON array of `{name, command, args, env}`. `env` is an array of `{name, value}`. No `type` field. `name` is `hermes-tools`. `command` is `<HERMES_PYTHON>`. `args` are `["-m", "agent.transports.hermes_tools_mcp_server"]`. Env names are `HERMES_DELEGATED_MCP_SOCKET`, `HERMES_DELEGATED_MCP_BOOTSTRAP`, `HERMES_HOME`, `PYTHONPATH`.
- Each `agy acp` process was started in its own session and reaped with the process group. Trial 3 spawned no `agy acp` process and spent no inference turn.
- Commands (placeholders only):

```sh
export HERMES_AGENT_ROOT=<HERMES_AGENT_ROOT>
export HERMES_PY=<HERMES_PYTHON>
export AGY_BIN=<AGY_BIN>
export TRIAL_SCRATCH=<SCRATCH_DIR>
export HERMES_HOME=<SCRATCH_DIR>/hermes-home
# HOME stays the operator's real HOME.

"$HERMES_PY" docs/poc/trial_1_wire_and_bridge.py
"$HERMES_PY" docs/poc/trial_2_workspace_resume_reap.py
"$HERMES_PY" docs/poc/trial_3_auth_models_validate.py
```

Pass counts: Trial 1 exit 0, `ok: true` (warm run, about 18s). Trial 2 exit 0, `ok: true`. Trial 3 exit 0, `ok: true`, `agy_acp_spawned: false`, `inference_turns: 0`, `credential_files_opened: false`.

## Evidence

### Trial 1 — wire and bridge

`agy --version` reported `1.5.21`. Summary fields: `framing: ndjson`, `initialize_request_protocolVersion: 1` (type `int`), `agy_process_env_has_bridge_vars: false`, `agy_argv: ["<AGY_BIN>", "acp"]`, `reap: "sigterm"`, `orphan_pids: []`.

A diagnostic process earlier the same day sent `protocolVersion` as the string `"1"` and received JSON-RPC `-32602` with message `json: cannot unmarshal string into Go struct field InitializeParams.protocolVersion of type int`. The same diagnostic process showed `newSession` and `session/create` are `-32601` `Method not found`. The passing client did not retry those methods.

**Cold MCP preload (Spec).** On the first cold `<HERMES_HOME>`, `agy 1.5.21` logged `Failed to preload the session's MCP servers: context deadline exceeded` after about 11.5s and still created the session without attaching `hermes-tools`. The model then reported `skills_list` and `todo_list` as unavailable (not declared). The child was connected by SIGTERM (`MCP server connection closed unexpectedly for hermes-tools: signal: terminated`). On the warm run below, server build took 0.58s and `session/new` attached the tools in about 2s. The product cannot raise agy's preload deadline. A cold child can miss the first prompt even though a later connection succeeds.

**`initialize` result keys:** `agentCapabilities`, `agentInfo`, `authMethods`, `protocolVersion`.

`protocolVersion` is integer `1`. `agentInfo` is `{name: "Antigravity ACP Server", version: "1.5.21"}`.

`agentCapabilities` (both spellings where noted):

- `loadSession: true`, `load_session: true`
- `promptCapabilities`: `image: true`, `audio: false`, `embeddedContext: true`
- `sessionCapabilities` and `session_capabilities`: `resume`, `close`, `load`, `list`, `additionalDirectories` (each `{}`)
- `auth.logout: {}`
- `_meta.antigravity.tier: true`, `_meta.antigravity.systemPrompt.append: true`

`authMethods` (4), ids only for the active-method question:

| id | name |
| --- | --- |
| `oauth-personal` | Log in with Google |
| `oauth-business` | Log in with Gemini Enterprise |
| `gemini-api-key` | Gemini API key |
| `agent-platform` | Gemini Enterprise Agent Platform |

No credential file was opened. The result does not include an active `authMethod` id.

**`session/new` params that succeeded:**

```json
{
  "cwd": "<SCRATCH_DIR>/t1_cwd",
  "mcpServers": [
    {
      "name": "hermes-tools",
      "command": "<HERMES_PYTHON>",
      "args": ["-m", "agent.transports.hermes_tools_mcp_server"],
      "env": [
        {"name": "HERMES_DELEGATED_MCP_SOCKET", "value": "<BRIDGE_SOCK>"},
        {"name": "HERMES_DELEGATED_MCP_BOOTSTRAP", "value": "<REDACTED>"},
        {"name": "HERMES_HOME", "value": "<HERMES_HOME>"},
        {"name": "PYTHONPATH", "value": "<HERMES_AGENT_ROOT>"}
      ]
    }
  ]
}
```

Result keys: `_meta`, `configOptions`, `models`, `modes`, `sessionId`. `sessionId` is `<ACP_SESSION_ID>` in this record.

`models.currentModelId` on open was `gemini-4-neon-high`. `availableModels[]` items are `{modelId, name}`. Observed `modelId`s (20):

- `gemini-4-neon-high`, `gemini-4-neon-xhigh`, `gemini-4-neon-medium`, `gemini-4-neon-low`
- `gemini-4-carbon-medium`, `gemini-4-carbon-high`, `gemini-4-carbon-low`
- `gemini-4-hydrogen-high`, `gemini-4-hydrogen-xhigh`, `gemini-4-hydrogen-medium`, `gemini-4-hydrogen-low`
- `gemini-pro-orchestrator-neon`, `gemini-pro-orchestrator`, `gemini-pro-orchestrator-argon`
- `claude-opus-5-5-low`, `claude-opus-5-5-medium`, `claude-opus-5-5-high`
- `claude-sonnet-5-5-low`, `claude-sonnet-5-5-medium`, `claude-sonnet-5-5-high`

`modes`: `currentModeId: "default"`. `availableModes[]` of `{id, name, description}`: `default`, `accept-edits`, `auto`, `plan`.

`configOptions` (3), each `{id, name, category, type: "select", currentValue, options}`:

| id | category | currentValue on open | option values |
| --- | --- | --- | --- |
| `model` | `model` | `gemini-4-neon` | `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-pro-orchestrator-neon`, `gemini-pro-orchestrator`, `gemini-pro-orchestrator-argon`, `claude-opus-5-5`, `claude-sonnet-5-5` |
| `thought_level` | `thought_level` | `high` | `low`, `medium`, `high`, `xhigh` |
| `mode` | `mode` | `default` | `default`, `accept-edits`, `auto`, `plan` |

Model-option values are families. Effort lives on `availableModels[].modelId` suffixes and on `thought_level`, not on the `model` select values.

`_meta.antigravity.tier`: `{"name": "Google AI Ultra", "id": "g1-ultra-tier", "upgradeUri": ""}`. That is a plan tier, not an auth-method id.

**Model selection.** `session/set_model` params `{sessionId, modelId: "gemini-4-hydrogen-low"}` returned result `{}`, `error: null`. Then `session/set_config_option` params `{sessionId, configId, value}`:

- `configId: "model"`, `value: "gemini-4-hydrogen"` → result `{configOptions: [...]}` with `model.currentValue` `gemini-4-hydrogen`, `error: null`
- `configId: "thought_level"`, `value: "low"` → `thought_level.currentValue` `low`, `error: null`

The model-option response already showed `thought_level.currentValue` `low` before the second call. Both calls succeeded.

**Prompt.** Content blocks, not a bare string: `prompt: [{"type": "text", "text": "..."}]`. Warm-run result:

```json
{
  "stopReason": "end_turn",
  "usage": {
    "inputTokens": 25377,
    "outputTokens": 558,
    "cachedReadTokens": 37301,
    "cachedWriteTokens": 0,
    "thoughtTokens": 221,
    "totalTokens": 63236
  }
}
```

**`session/request_permission`.** Four requests on the warm run. Server method params: `sessionId`, `toolCall`, `options`. `toolCall` carries `sessionUpdate: "tool_call"`, `toolCallId` (`<REDACTED>`, not a schema constant), `name`, `args`, `rawInput`, `status: "pending"`, `kind`, `title`.

Options on every request:

```json
[
  {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
  {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
]
```

Allow response that the server accepted:

```json
{"outcome": {"outcome": "selected", "optionId": "allow"}}
```

| name | kind | args the server sent |
| --- | --- | --- |
| `mcp_hermes-tools_skills_list` | `other` | `{toolSummary: "List skills"}` |
| `mcp_hermes-tools_todo_list` | `other` | `{merge: true, todos: [{content: "t1", id: "t1", status: "pending"}], toolSummary: "Add t1 to todo list"}` |
| `mcp_hermes-tools_todo_list` | `other` | `{toolSummary: "Read todo list"}` |
| `run_command` | `execute` | `{CommandLine, WaitMsBeforeAsync: 5000, toolSummary: "Check delegated MCP env vars"}` |

`agy` adds `toolSummary` on MCP tool args. `hermes_tools_mcp_server` / MCP 2.3.0 tolerated that extra field. Native shell uses `CommandLine`, `WaitMsBeforeAsync`, `kind: "execute"`. MCP tools use `kind: "other"` and the `mcp_hermes-tools_` name prefix.

**End-to-end tools (warm run).** Both a stateless tool and a session tool ran `agy acp` → `hermes_tools_mcp_server` → `delegated_mcp_uds` → the parent mock agent:

- `mcp_hermes-tools_skills_list` completed. Result included `{"success": true, "skills": [], ...}`.
- `mcp_hermes-tools_todo_list` with `merge: true` and `todos: [{content: "t1", id: "t1", status: "pending"}]` completed. The parent returned `{"error": "TodoStore not initialized"}` because the mock agent had `_todo_store=None`. That error is the proof the call reached `delegated_mcp_tools.invoke_session_tool`. It is not a wire failure.

**Shell isolation.** `agy_process_env_has_bridge_vars` is `false`. The allowed `run_command` printed `SOCKET UNSET` and `BOOTSTRAP UNSET` (exit 0 on the Antigravity transcript). The two bridge variables were present only on the MCP child env.

**`session/update`.** Notification shape: `{sessionId, update: {sessionUpdate, ...}}`. Kinds observed: `config_option_update`, `available_commands_update`, `usage_update`, `session_info_update`, `agent_thought_chunk`, `tool_call`, `tool_call_update`, `agent_message_chunk`.

Samples:

- `usage_update`: `{used, size}`. One frame was `{used: 0, size: 1048576}`. A later frame was `{used: 20732, size: 1048576}`.
- `session_info_update`: `{title: "Hermes MCP Tool Execution"}`.
- `available_commands_update`: `{availableCommands: [{name, description}, ...]}` (13 commands: `goal`, `compact`, `schedule`, `browser`, `plan`, `grill-me`, `teamwork`, `learn`, `boost`, `agy-customizations`, `antigravity-guide`, `run-workflow`, `swarm`).
- `agent_thought_chunk` / `agent_message_chunk`: `{content: {type: "text", text}}`.
- `tool_call` / `tool_call_update`: status moved `pending` → `in_progress` → `completed`. Completed shell `rawOutput` is `{output, exit_code}`. Content blocks on updates use `{type: "content", content: {type: "text", text}}`.

**Steer.** After the prompt returned, `session/steer` with `{sessionId, prompt: "steer-probe"}` returned `-32601` `Method not found: session/steer`. There is no mid-turn steer RPC on this build. Hermes keeps steer on its existing requeue path. `session.Lease.Steer` inside `agy` is not an ACP method.

**Lease.** Before the prompt, `enqueue_lease_frame(agent, lease, clear=False)` sends `type=lease_set`. There is no `op` argument. Lease on the operator trial agent: `caller_kind: operator`, `host_id: stdio`, `turn_id: t1`. `caller_kind` before the lease was `operator`. After the turn, `enqueue_lease_frame(..., clear=True)` plus `revoke_lease`. A direct `StdioBridgeClient.tool_call("todo_list", {})` then returned `{"error": "lease_revoked", "tool": "todo_list"}` with `connected: true`. The code is `lease_revoked`, not `lease_required`. The parent must keep `_current_turn_id` equal to the lease `turn_id` or the bridge maps the mismatch to `lease_revoked` as well.

**Reap.** `reap: "sigterm"`. `orphan_pids: []`.

### Trial 2 — workspace, resume, deny, cancel, reap

Two `agy acp` processes. NDJSON. Integer `protocolVersion: 1`. Exit 0. `ok: true`. `session_id_present: true`. `process1_orphans: []`. `process2_orphans: []`.

**Process 1 argv:** `["<AGY_BIN>", "acp", "--add-dir", "<SCRATCH_DIR>/ws_sibling"]`. `session/new` `cwd` was `<SCRATCH_DIR>/ws_main` and included `additionalDirectories: ["<SCRATCH_DIR>/ws_sibling"]` plus the same `mcpServers` list shape as Trial 1. `additional_directories_sent: true`. `additional_directories_accepted: true`. `session_new_error: null`. Result keys again `_meta`, `configOptions`, `models`, `modes`, `sessionId`. No fallback `session/new` without `additionalDirectories` was required.

`session/set_config_option` `model=gemini-4-hydrogen` and `thought_level=low` both `error: null`, `timeout: false`. The recorded `currentValue` for the model option was `gemini-4-hydrogen` on both responses.

Markers on disk: `main-marker.txt` = `main-marker-ok`, `sibling-marker.txt` = `sibling-marker-ok`. The allow prompt asked for both file contents. Result: `stopReason: "end_turn"`, `saw_main_marker: true`, `saw_sibling_marker: true`, `timeout: false`, `error: null`. Both the flag and the field were sent together, and the server accepted the field. This run does not separate which one supplied the sibling file, because both were present and both markers were read.

**Deny.** Next prompt asked for `echo deny-probe`. Policy answered:

```json
{"outcome": {"outcome": "selected", "optionId": "deny"}}
```

The captured request was `run_command`, `kind: "execute"`, `CommandLine: "echo deny-probe"`, `WaitMsBeforeAsync: 5000`, same allow/deny options as Trial 1. `deny_permissions` length 1. Prompt result: `stopReason: "end_turn"`, `timeout: false`, `error: null`. Deny blocked the command and ended the turn. It did not leave the prompt hanging.

**Cancel.** The next prompt was sent and, immediately after the write, the client notified `session/cancel` with `{sessionId}` and no id. Result: `sent: true`, `stopReason: "cancelled"`, `timeout: false`, `error: null`.

Process 1 stdin was closed, then the process group was reaped. `process1_reap: "already-exited:0"`. `process1_orphans: []`.

**Process 2.** The first child was unregistered and its lease revoked. `register_child` issued a new bootstrap secret. A new lease used turn id `t2b`, host `stdio`. Process 2 argv was `["<AGY_BIN>", "acp"]` only (no `--add-dir`, no `additionalDirectories`). `initialize` succeeded. `session/resume` params `{sessionId, cwd: "<SCRATCH_DIR>/ws_main", mcpServers: [fresh child]}` returned `error: null`, `timeout: false`, result keys `_meta`, `configOptions`, `models`, `modes`, `sessionId`. `resume_or_load_ok: true`. `session/load` was not called (`load` is null).

Continuity prompt told the model not to read files, to repeat the sibling marker, and to call `skills_list` if present. Result: `stopReason: "end_turn"`, `saw_sibling_marker: true`, `saw_skills_called: true`, `saw_skills_unavailable: false`. Continuity was the resumed ACP conversation, not a re-seed and not a second directory grant. The live `mcp_hermes-tools_skills_list` call on that fresh UDS attachment completed with a success payload (`{"success": true, ...}`).

A direct `StdioBridgeClient.tool_call("skills_list", {})` on the same new bootstrap connected (`connected: true`) and returned `{"error": "invalid_arguments", "tool": "skills_list"}`. Empty `{}` is the wrong argument object for that direct call. The ACP path above is the successful fresh-UDS invoke.

`process2_reap: "already-exited:0"`. `process2_orphans: []`.

### Trial 3 — models, auth, caller kind, Rule 9

No `agy acp`. No inference turn. `credential_files_opened: false`. `agy models` argv `["<AGY_BIN>", "models"]`, exit 0, stderr `Fetching available models...`. Stdout is 20 tab-separated rows `<modelId>\t<Display Name>`, the same ids as Trial 1 `availableModels`. Effort suffixes present in that stdout: `-xhigh`, `-high`, `-medium`, `-low`. The three `gemini-pro-orchestrator*` rows have no effort suffix.

**Auth.** Taken from the Trial 1 `initialize` / `session/new` results. Four `authMethods` are advertised. `session/new` returns `_meta.antigravity.tier` (`g1-ultra-tier` / `Google AI Ultra`). The ACP wire does not name the active auth method. Credential files were not opened. The plugin therefore fail-closes to `oauth-personal` caller-kind enforcement. It does not probe token files to discover another method.

**`derive_caller_kind` (7/7).** Disposable agent, scratch `HERMES_HOME`, no cron deployment:

| case | kind |
| --- | --- |
| `operator` (non-empty session id, missing record) | `operator` |
| `subagent` (`_delegate_depth` 1) | `subagent` |
| `fork` (`_persist_disabled`) | `fork` |
| `cron` (`platform` `cron`) | `cron` |
| `oneshot_empty_session` (empty `session_id`) | `oneshot` |
| `oneshot_flag` (`_oneshot_session` true) | `oneshot` |
| `probe_error` (`__getattribute__` raises) | `oneshot` |

**Plugin validation.** A disposable stub under scratch imported the planned Hermes symbols and was passed to `validate_plugin_dir` (the `hermes plugins validate` admission function) against the current tree's `hermes_cli/data/plugin_api.json`. Report `ok: true`, `exit_code: 0`. Fifteen checks passed: manifest, manifest fields, requires_hermes, config schema, requires_env, oauth, loadable, python dependencies, capability probe (`register()` ran in isolation), declared tools, declared hooks, declared middleware, built-in tool collisions, security scan, no core override. Rule 9 is a warning, not a failed check.

`is_public_import` on that tree, for the symbols the stub named:

| module | name | public |
| --- | --- | --- |
| `agent.delegated_runtime` | `DelegatedRuntimeSpec` | true |
| `agent.turn_recovery` | `activate_delegated_runtime_fallback` | true |
| `agent.interrupt_control` | `register_delegated_interrupt_hooks` | true |
| `agent.transports.delegated_mcp_uds` | `acquire_listener` | false |
| `agent.transports.delegated_mcp_uds` | `release_listener` | false |
| `agent.transports.delegated_mcp_uds` | `register_child` | false |
| `agent.transports.delegated_mcp_uds` | `unregister_child` | false |
| `agent.delegated_mcp_scope` | `derive_caller_kind` | false |
| `agent.transports.hermes_tools_mcp_server` | `HERMES_TOOLS_MCP_SERVER_NAME` | false |
| `tools.approval` | `is_approval_bypass_active` | false |
| `tools.approval_context` | (module import) | false |
| `hermes_cli.providers` | (module import) | false |

Complete `private_import_findings` list (9), untruncated:

1. `__init__.py:6 agent.transports.delegated_mcp_uds.acquire_listener`
2. `__init__.py:12 agent.delegated_mcp_scope.derive_caller_kind`
3. `__init__.py:13 agent.transports.hermes_tools_mcp_server.HERMES_TOOLS_MCP_SERVER_NAME`
4. `__init__.py:14 tools.approval.is_approval_bypass_active`
5. `__init__.py:15 tools.approval_context`
6. `__init__.py:16 hermes_cli.providers`
7. `__init__.py:6 agent.transports.delegated_mcp_uds.register_child`
8. `__init__.py:6 agent.transports.delegated_mcp_uds.release_listener`
9. `__init__.py:6 agent.transports.delegated_mcp_uds.unregister_child`

The validator warning text listed those same nine sites and did not append `and N more`.

Already public, so they are not fork work for this plugin: `agent.delegated_runtime:DelegatedRuntimeSpec`, `agent.turn_recovery:activate_delegated_runtime_fallback`, `agent.interrupt_control:register_delegated_interrupt_hooks`, and the provider surfaces `providers` (`register_provider`, `unregister_provider`) and `providers.base` (`ProviderProfile`). The stub imported `hermes_cli.providers`, which is private. Product code uses the public `providers` / `providers.base` names and does not add `hermes_cli.providers` to the fork list.

`tools.approval_context` is private. Product code does not import it. Approval uses `tools.approval:is_approval_bypass_active` and `tools.approval:request_tool_approval`. `request_tool_approval` covers bypass, the CLI callback, gateway approval cards, `_no_user_can_answer`, and the fail-closed timeout. Both `tools.approval` names are still absent from `plugin_api.json`.

Symbols still missing from `plugin_api.json` for this plugin (Hermes fork companion, not vendored here):

1. `agent.transports.delegated_mcp_uds`: `acquire_listener`, `release_listener`, `register_child`, `unregister_child`
2. `agent.delegated_mcp_scope:derive_caller_kind`
3. `agent.transports.hermes_tools_mcp_server:HERMES_TOOLS_MCP_SERVER_NAME`
4. `tools.approval:is_approval_bypass_active` and `tools.approval:request_tool_approval`

That is wider than the HLD's "three bridge symbols" sentence. `register_delegated_interrupt_hooks` is already public and is not one of the missing entries. `tools.approval` is an additional gap the validator showed.

## Conclusion

**proceed.**

Lock these for the LLD. Do not invent fields this record did not see.

- Client writes NDJSON. `protocolVersion` is integer `1`. Method is `session/new`. `mcpServers` is a list of `{name, command, args, env:[{name, value}]}` with no `type`.
- Spawn `[<AGY_BIN>, acp]` in the real `HOME`. Bridge env only on the MCP child. Verified by process env and by `SOCKET UNSET` / `BOOTSTRAP UNSET` from native `run_command`.
- Cold `hermes_tools_mcp_server` start can miss agy's MCP preload deadline (~11.5s, `context deadline exceeded`) and the session still opens without the tools. Warm start attached in ~2s (`_build_server()` 0.58s). Spec must say the first prompt can run before the child is declared, and must not assume a longer agy deadline.
- Model: `session/set_model` `{sessionId, modelId}` (effort-suffixed id such as `gemini-4-hydrogen-low`) and/or `session/set_config_option` `{sessionId, configId, value}` for `model` (family) and `thought_level` (`low|medium|high|xhigh`). `agy models` is the zero-token catalog: 20 `<modelId>\t<Display Name>` rows, same suffix grammar, orchestrator rows unsuffixed.
- Prompt body is `[{type: "text", text}]`. Result is `{stopReason, usage}` with `inputTokens`, `outputTokens`, `cachedReadTokens`, `cachedWriteTokens`, `thoughtTokens`, `totalTokens`.
- Empty `clientCapabilities` keeps native shell and emits `session/request_permission` for MCP tools (`kind: "other"`, names `mcp_hermes-tools_*`) and for `run_command` (`kind: "execute"`). Options are `allow`/`allow_once` and `deny`/`reject_once`. Response is `{"outcome":{"outcome":"selected","optionId":"allow"|"deny"}}`. Deny ends the turn with `end_turn`. `session/cancel` is a notification `{sessionId}` and the in-flight prompt returns `stopReason: "cancelled"`.
- `toolSummary` on MCP args is agy's addition. The Hermes MCP server tolerates it. Do not treat it as a Hermes tool parameter.
- Stateless `skills_list` and session `todo_list` both completed through the UDS bridge on the warm run. `TodoStore not initialized` on the mock parent is successful routing into `invoke_session_tool`.
- `session/update` kinds to handle: `config_option_update`, `available_commands_update`, `usage_update`, `session_info_update`, `agent_thought_chunk`, `tool_call`, `tool_call_update`, `agent_message_chunk`. Wrapper is `{sessionId, update}`.
- No `session/steer` (`-32601`). Steer stays on Hermes requeue.
- Post-turn `lease_clear` plus `revoke_lease` fails closed with `lease_revoked`.
- Workspace: pass repeatable `--add-dir` and `session/new` `additionalDirectories` (capability object is empty; the field name that was accepted is `additionalDirectories`). Both markers were read when both mechanisms were set.
- Resume: `session/resume` with the same `sessionId`, `cwd`, and a fresh `mcpServers` list survived a killed process, kept the sibling marker without a re-seed, and invoked `hermes-tools` on the new bootstrap. `session/load` was not needed on this run. It remains the fallback if resume errors. Do not start a third process to retry.
- Reap the process group. Both Trial 2 processes exited 0 with empty orphan lists. Trial 1 reaped with `sigterm` and an empty orphan list.
- Auth: four method ids are advertised, tier is `g1-ultra-tier`, active method is not on the wire. Fail closed to `oauth-personal` enforcement. Do not read credential files.
- Caller kind: the 7-row matrix above. Probe errors and empty session ids are `oneshot`. Under `oauth-personal`, refuse inbound `cron`, `subagent`, and `fork`. `oneshot` stays fail-closed until Spec relaxes it. This trial does not relax it.
- Fork `plugin_api.json` entries still required: the four `delegated_mcp_uds` helpers, `derive_caller_kind`, `HERMES_TOOLS_MCP_SERVER_NAME`, `tools.approval:is_approval_bypass_active`, and `tools.approval:request_tool_approval`. Do not list `register_delegated_interrupt_hooks`, `DelegatedRuntimeSpec`, `activate_delegated_runtime_fallback`, `hermes_cli.providers`, or `tools.approval_context`.

UX stays `n/a — headless delegated provider plugin with no new UI screens; existing Hermes Webapp, CLI, and Questions pane surfaces retain their existing layouts.`

## What we will not treat as product

- `docs/poc/` is a frozen disposable proof. Do not import it, do not merge it into plugin paths, and do not treat the scripts as the implementation. Build rebuilds from the LLD.
- The mock parent, scratch `HERMES_HOME`, marker files, and validate stub are not shipped.
- `TodoStore not initialized` and the direct `skills_list` `invalid_arguments` on `{}` are trial-harness results. They are not product error copy and they are not a reason to change tool schemas.
- Tier name `Google AI Ultra` and id `g1-ultra-tier` describe the account this probe used. They are not a default the plugin hard-codes.
- The 20 model ids are a snapshot of `agy 1.5.21` on the day of the run. The catalog comes from `agy models` at runtime.
- Diagnostic `-32602` / method-not-found results are evidence about rejected payloads. They are not the success schema.
- Cold-preload `context deadline exceeded` is an agy deadline. The plugin does not patch agy and does not pass a longer timeout flag that this probe did not see.
- No credential, bootstrap secret, lease token, session id, or tool-call id from the live processes belongs in product logs or in this repo. This file uses `<REDACTED>`, `<ACP_SESSION_ID>`, `<BRIDGE_SOCK>`, `<HERMES_HOME>`, `<HERMES_AGENT_ROOT>`, `<HERMES_PYTHON>`, `<AGY_BIN>`, and `<SCRATCH_DIR>`.
