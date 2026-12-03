# hermes-agy

`hermes-agy` is a delegated Antigravity ACP provider for Hermes Agent.

Antigravity stays the agent. The plugin starts the unmodified `agy acp` command in your real `HOME`. Hermes keeps hosting Hermes tools: a local stdio `hermes-tools` bridge over a Unix socket, plus Hermes approval guards. The provider name is `hermes-agy` and its `api_mode` is `agy_acp_delegated`.

The plugin is standalone. `plugin.yaml` sits next to `__init__.py` at the repository root. Runtime code uses the Python standard library only.

## What 0.2.x adds

- **Partial system prompt append (0.2.1).** When `agy` advertises `agentCapabilities._meta.antigravity.systemPrompt.append`, the plugin sends your session context and instructions (custom `SOUL.md` persona without Hermes' default identity line, pinned auto-load skills, caller `system_message`, project context files, workspace snapshot, skills catalog, memory, user profile, plugin sections, session metadata, and ephemeral addenda) as `_meta` on `session/new`, `session/resume`, and `session/load`. Hermes' own agent-identity, help/loop/steering/enforcement/coding-harness boilerplate, and trailing runtime-environment wrapper are omitted identically on fresh and resumed sessions so they do not conflict with Antigravity's native agent prompt. An `agy` that does not advertise the capability explicitly gets no `_meta`.
- **Tool cards and transcript rows.** `tool_call` / `tool_call_update` events become one deduplicated tool card each plus OpenAI-shaped `assistant` + `tool` transcript rows. Interim commentary before a tool call is separated from the final answer, and the stored transcript never ends on a `tool` row.
- **Usage accounting.** ACP `inputTokens` is already uncached input, so the prompt size is `inputTokens + cachedReadTokens + cachedWriteTokens`. Session counters, the context meter (`context_length` from `usage_update.size`), and the durable usage queue are all updated per turn.
- **Opt-in raw MCP server forwarding (0.2.2).** By default, only the `hermes-tools` MCP bridge is attached to `agy` (which already bridges user MCP servers via `tool_search`/`tool_describe`/`tool_call` without hitting `agy`'s MCP tool cap or spawning duplicate stdio servers). Set `plugins.entries.hermes-agy.forward_mcp_servers: true` in `config.yaml` to opt in to raw forwarding of user `mcp_servers` after `hermes-tools`; `${VAR}` references resolve through the secret scope, OAuth-only servers without static headers are skipped, and a non-secret fingerprint decides session reuse.
- **Opt-in project sibling directories (0.2.2).** Inbound attachment cache directories are always passed via `--add-dir` / `additionalDirectories`. Passing sibling folders from `projects.db` is opt-in (`plugins.entries.hermes-agy.include_project_dirs: true`, default `false`) so unrelated sibling repos' `AGENTS.md` files are not pulled into `<user_rules>` by default.
- **Compaction-aware turn-1 history seeding (0.2.2).** When seeding a new ACP session from prior Hermes history, a leading compaction summary (`[CONTEXT COMPACTION` / `Conversation Summary`) has any trailing `Archived tool output (exact originals; ...)` file list replaced with a 1-line placeholder and is preserved from its head (reserving up to half of `SEED_CHAR_BUDGET` plus any unused recent-turn budget, tail-truncating on a clean line boundary if still oversized). Older non-summary turns are trimmed from the top on clean line or whitespace boundaries instead of mid-word slices.
- **Host tool-preference guidance (0.2.3).** When the non-degraded `hermes-tools` UDS session bridge is attached and `agy` advertises `systemPrompt.append`, the plugin appends a compact `# Hermes tools` block (`HERMES_TOOL_GUIDANCE`) steering host-state operations (crons, user questions, multi-session coordination, skills and external MCP/connectors, and tracked subagents) to `hermes-tools` MCP tools while keeping files, shell, and web search on native tools. In degraded stateless-only mode the block is omitted so the model is never told to call unavailable session tools.
- **Deduplicated base models and native reasoning effort (0.2.4).** `fetch_picker_models` collapses `agy models` effort variants into deduplicated base model families (keeping unsuffixed models such as orchestrators as-is) and exposes cached per-model effort vocabularies through `supported_reasoning_efforts` and `setup_reasoning_efforts`. Bare base models default to `high` effort (clamped to the model's offered levels and omitted on models with no thought level), while explicit Hermes reasoning settings always override and legacy suffixed model ids remain supported.
- **Reload-safe plugin unload (0.2.5).** Hot-reloading plugins (such as `hermes plugins update`) calls `close_all(defer_active=True)`: idle `agy acp` children are immediately detached and reaped asynchronously in the background so unload never blocks on locks or slow `session/close` RPCs, while in-flight turns (including `/compact` and startups in progress) stay pinned by exact `Proc` identity across `ensure`, `prompt`, and persistence, keep `session/cancel` working even if detached, persist their session binding, send clean `session/close`, and reap on turn exit. Process-exit cleanup (`atexit`) force-reaps all mapped and detached children synchronously and waits for in-progress reaps.
- **Reasoning effort and modes.** `reasoning_config` effort is clamped onto the model's supported `low` / `medium` / `high` / `xhigh` ladder (defaulting bare models to `high`, preserving legacy model id suffixes when unset, and omitting `thought_level` for models that do not offer one). The ACP mode is `default` or `plan`, chosen from `agent.acp_mode`, the plugin config, or a read-only security mode. No bypass mode is ever forwarded.
- **Session hygiene and `/compact`.** A live child is reused only when the working directory, extra directories, system prompt fingerprint, and MCP fingerprint all still match; otherwise it is retired and its stored binding is cleared. `compact_session(agent)` prompts the live session with `/compact` and folds the returned context figures into the meter.

## Prerequisites

- Hermes Agent `>=0.23.4`.
- Python `>=3.11`.
- The official `agy` CLI on `PATH`, already signed in under your real `HOME`.

`agy` must be the operator's own login in that `HOME`. The plugin does not sign in for you, and it does not point `agy` at another home directory.

## Installation

Install from the public repository:

```sh
hermes plugins install https://github.com/alexderz/hermes-agy
```

For a local checkout, pass a `file://` URL. The installer warns that `file://` is an insecure local scheme:

```sh
hermes plugins install file:///absolute/path/to/hermes-agy
```

You can also copy the checkout to `~/.hermes/plugins/hermes-agy`.

The manifest declares `delegated_runtime`. Declaration is not a grant. Until you grant it, `register` returns before it publishes a provider. Add this to the profile `config.yaml` under your Hermes home:

```yaml
plugins:
  entries:
    hermes-agy:
      granted_capabilities: ["delegated_runtime"]
```

That is the key `plugins.entries.hermes-agy.granted_capabilities`. It is not a field in `plugin.yaml`.

## Coexistence with DirectSDK

`hermes-agy` coexists with `antigravity-subscription-directsdk`. Leave DirectSDK installed and enabled.

The two plugins do not share a provider name, an `api_mode`, a config key, or a session binding. This plugin's provider is `hermes-agy` and its mode is `agy_acp_delegated`. Installing or removing one does not change the other's config or sessions.

## Provider wiring

Hermes resolves `hermes-agy` as a delegated runtime. The registered profile is:

- `name="hermes-agy"`
- `api_mode="agy_acp_delegated"`
- `display_name="Antigravity (ACP)"`
- `description="Delegated Antigravity CLI provider over local ACP stdio"`
- `auth_type="oauth_external"`
- `base_url="agy://local"`
- `supports_streaming=True`
- `supports_health_check=False`
- `supports_model_listing=True`
- `account_card` names the external flow and the command `agy auth login`
- `account_status` checks that `agy` is on `PATH` without spawning a process, opening a token file, or putting a home directory in the label
- `picker_catalog` returns model ids from `agy models`, or nothing when that listing fails

`register` and unload pass those callables through. They do not call them, and they do not spawn `agy`.

## Antigravity terms and single-user callers

The December 2026 Antigravity Terms of Service (<https://antigravity.google/terms/>) permit running the unmodified Antigravity harness through supported interfaces. That includes wrapping it with a third-party UI over Agent Client Protocol, calling it as a tool or subagent from another harness, and using the Antigravity CLI in headless mode.

This plugin stays inside that permission:

- It starts unmodified `agy acp` in the operator's real `HOME`.
- It never reads, copies, or symlinks OAuth tokens or macOS Keychains.
- Antigravity owns its agent loop and its native tools.
- Hermes tools are attached only through the standard stdio `hermes-tools` MCP bridge.
- Single-user Hermes callers are admitted: `operator`, `subagent`, `fork`, `oneshot`, and `cron`, on `cli`, `tui`, `desktop`, `gui`, `acp`, `local`, `web`, and messaging surfaces.
- A turn that cannot keep a long-lived session (blank session id, fork, oneshot, cron, `HERMES_SINGLE_QUERY_SESSION`, or a finite gateway turn) reaps its `agy acp` process when the turn ends. An interactive session with a real session id keeps the process across turns.
- Hermes command guards and tool approval still run on every ACP permission request. Shell commands go through `check_all_command_guards`. Other tools use the session approval gate with a redacted reason. The plugin never selects a standing allow.

The terms still prohibit token extraction or copying, modifying or bypassing the Antigravity runtime, raw model-proxy or external-loop repurposing, and sharing one entitlement across users. This plugin does none of those. Sign-in remains the operator's own `agy auth login`. It is not a shared service account.

## Tokens and keychains

The plugin never reads, copies, or symlinks Antigravity OAuth tokens or macOS Keychains.

`agy acp` and `agy models` receive a copy of the parent environment with `HERMES_HOME`, `HERMES_DELEGATED_MCP_SOCKET`, and `HERMES_DELEGATED_MCP_BOOTSTRAP` removed. `HOME` remains the operator's real home directory. The parent environment is left unchanged. Bridge socket and bootstrap values are placed only on the `hermes-tools` child when the local listener is held. They are not written to the shell environment, the session binding, or info logs.

## Images, files, and streaming

`agy` 1.5.21 accepts ACP image blocks, embedded text resources, and file links. Hermes image parts and files that already live in the inbound attachment cache are sent that way. Remote URLs stay in the text. Only regular files inside those cache directories are read.

Message chunks from `session/update` go to `_fire_stream_delta` when the agent has it, else to `stream_delta_callback` and to `stream_callback` when that is a different callable. Thought chunks go to `_fire_reasoning_delta`, else `reasoning_callback`, and stay out of the final reply. With `_hold_stream` set, the fallback callbacks stay silent and only non-final commentary is marked hidden.

Tool calls become one card per `toolCallId`: `tool_progress_callback("tool.started", ...)` once, then `tool_progress_callback("tool.completed", ...)` with the duration and error flag, plus `tool_complete_callback` with the display-safe arguments and the result.

A prompt ends after 300 seconds without an update or a permission request. Each of those events resets the idle timer. The turn also ends at 1800 seconds.

A finished turn sets `completed`, `partial`, and `error`. `completed` is true when the turn was not interrupted. The projected rows are scrubbed for storage and appended to the caller's message list. When that agent has a session database, the list is flushed and `agent_persisted` is set. The ACP session binding is written only after that flush succeeds, so a turn that fails to commit is never resumed. `session_title` from `session_info_update` is returned, and passed to `agent.on_session_title` when that callable exists.

A pending user interrupt is consumed on success and on failure, and reported as `interrupted` with its `interrupt_message`. An `agy` exit or prompt timeout also clears the stored binding, because that child can no longer be trusted to hold the session.

`agy` owns the conversation thread and compacts it itself. A turn whose agent reports `compression_checkpoint_required` therefore fails closed with `BLOCKED_MISSING_PREREQUISITE` before any child is spawned, instead of claiming a pre-compaction boundary Hermes never observed.

## Known `agy` 1.5.21 cold start

On `agy` 1.5.21, the first prompt can log `context deadline exceeded` while a cold MCP preload of `hermes-tools` runs past about 11.5 seconds. The plugin records that as a warning only. The session continues, the text is not treated as quota or billing, and no CLI flag changes `agy`'s deadline. Tool calls succeed normally once the child is warm.

## License

MIT. Copyright (c) 2026 Alex Derzhi. See [LICENSE](LICENSE).

Adapted error-phrase and process-group reaping helpers come from `antigravity-subscription-directsdk` (Copyright (c) 2026 soyelmismo, MIT).

Adapted `project_sync` SQLite lookup patterns come from Hermes Agent ([NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent), MIT).

## Rollback

Disable `hermes-agy`, or stop selecting `agy_acp_delegated`. Unload reaps each process group and releases each acquired listener once. There is no `state.db` migration to undo. A saved binding may remain. It holds no bootstrap and no socket path: only the ACP session id, the working directory, the directory, system prompt, and MCP fingerprints, and the `agy` version. The ACP session id inside it is still a bearer handle for `agy`'s store, so treat a restored profile as sensitive even after uninstall.
