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
- **Host tool-preference guidance (0.2.3).** When the non-degraded `hermes-tools` UDS session bridge is attached and `agy` advertises `systemPrompt.append`, the plugin appends a compact `# Hermes tools` block (`HERMES_TOOL_GUIDANCE`) steering host-state operations (crons, user questions, multi-session coordination, skills and external MCP/connectors, and tracked subagents) to `hermes-tools` MCP tools, keeping files, shell, and web search on native tools, and warning not to leave native `run_command` background tasks running at turn end (which hold `session/prompt` open until idle timeout). In degraded stateless-only mode the block is omitted so the model is never told to call unavailable session tools.
- **Deduplicated base models and native reasoning effort (0.2.4).** `fetch_picker_models` collapses `agy models` effort variants into deduplicated base model families (keeping unsuffixed models such as orchestrators as-is) and exposes cached per-model effort vocabularies through `supported_reasoning_efforts` and `setup_reasoning_efforts`. Bare base models default to `high` effort (clamped to the model's offered levels and omitted on models with no thought level), while explicit Hermes reasoning settings always override and legacy suffixed model ids remain supported.
- **Reload-safe plugin unload (0.2.5).** Hot-reloading plugins (such as `hermes plugins update`) calls `close_all(defer_active=True)`: idle `agy acp` children are immediately detached and reaped asynchronously in the background so unload never blocks on locks or slow `session/close` RPCs, while in-flight turns (including `/compact` and startups in progress) stay pinned by exact `Proc` identity across `ensure`, `prompt`, and persistence, keep `session/cancel` working even if detached, persist their session binding, send clean `session/close`, and reap on turn exit. Process-exit cleanup (`atexit`) force-reaps all mapped and detached children synchronously and waits for in-progress reaps.
- **Failure hardening and POSIX/fork release prep (0.2.6, fork-only).** Fail closed in `project_dirs.py` when `os.O_NOFOLLOW` is unavailable (eliminating any symlink TOCTOU window), fail registration up front in `__init__.py` when `providers.unregister_provider` is absent so unload/rollback cannot leak a live provider, preserve scrubbed partial projected transcript rows on mid-turn failures (without inventing an empty assistant reply or persisting a binding), stamp typed `failure_reason`, `failure_retryable`, and plain-English `final_response` on failed turns, add configurable `prompt_timeout` / `prompt_max_timeout` under `plugins.entries.hermes-agy.config`, narrow `platforms` truthfully to `[linux, macos]`, keep `requires_hermes` at `>=0.23.4` for this fork-only release (catalog submission remains blocked until upstream PR 1 + PR 2 land), add a GitHub Actions `pytest` CI workflow, and document the delegated-runtime architecture comparison and Catalog Rule 13 disclosure.
- **Reasoning effort and modes.** `reasoning_config` effort is clamped onto the model's supported `low` / `medium` / `high` / `xhigh` ladder (defaulting bare models to `high`, preserving legacy model id suffixes when unset, and omitting `thought_level` for models that do not offer one). The ACP mode is `default` or `plan`, chosen from `agent.acp_mode`, the plugin config, or a read-only security mode. No bypass mode is ever forwarded.
- **Session hygiene and `/compact`.** A live child is reused only when the working directory, extra directories, system prompt fingerprint, and MCP fingerprint all still match; otherwise it is retired and its stored binding is cleared. `compact_session(agent)` prompts the live session with `/compact` and folds the returned context figures into the meter.

## Prerequisites

- **OS:** POSIX — Linux or macOS. The `delegated_mcp_uds` bridge uses POSIX `AF_UNIX` domain sockets and `session_proc.py` uses POSIX process-group reaping; Windows is not supported.
- **Hermes Agent (fork-only for v0.2.6):** [`alexderz/hermes-agent`](https://github.com/alexderz/hermes-agent) `>=0.23.4` (`requires_hermes: ">=0.23.4"`). `v0.2.6` is a **fork-only** release: stock upstream [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) (including `v0.23.6`) does not yet ship `agent/delegated_runtime.py` or `agent/delegated_mcp_scope.py`, which this plugin imports unconditionally. Upstream Plugin Catalog submission remains blocked until both core PRs (`delegated_runtime` and `delegated_mcp_uds`) land in an upstream release and `requires_hermes` is bumped to that exact upstream release.
- **Python:** `>=3.11`.
- **Antigravity CLI:** The official `agy` CLI on `PATH`, already signed in under your real `HOME` (`agy auth login`).

`agy` must be the operator's own login in that `HOME`. The plugin does not sign in for you, and it does not point `agy` at another home directory.

## Architecture comparison

`hermes-agy` uses Hermes's **delegated runtime** model (`api_mode: agy_acp_delegated`, the same architecture as core's `codex_app_server`), which is structurally distinct from existing Antigravity catalog plugins:

| Plugin | Agent loop | Native `agy` tools | Hermes tools & approvals |
| --- | --- | --- | --- |
| `antigravity-acp-provider` | Hermes tool loop (`ACPClient` inference backend) | Refused; shell and file work stays in Hermes | Executed directly in Hermes's own tool loop |
| `antigravity-agy` | Hermes tool loop (`agy` as model only) | Stripped via a generated custom agent; pre-warms idle `agy` processes | Exposed via an inventory-only MCP server; every tool call returns to Hermes |
| **`hermes-agy`** | **Antigravity stays the agent** (delegated runtime) | **Kept** (native files, shell, search, compaction) | **Hermes gates ACP `session/request_permission`** (shell requests always run through `check_all_command_guards`; non-shell requests honor Hermes's tool approval policy, including Hermes-controlled bypass; ACP standing-allow options are never selected) and attaches Hermes host tools over a **local stdio Unix-domain-socket `hermes-tools` MCP bridge** |

Because Antigravity remains the agent in `hermes-agy`, there is no custom-agent tool stripping, no credential staging, and no idle pre-warm pool.

## Disclosure

In accordance with Hermes Plugin Catalog Rule 13 (matching `catalog-entry.yaml`):

- **Official CLI & third-party OAuth:** Uses the official `agy` CLI, which the operator signs in to with personal OAuth (`agy auth login`) under Antigravity's third-party terms. Prompts, conversation context, and files read by `agy` are transmitted by `agy` to Google's Antigravity service. Not affiliated with or endorsed by Google.
- **No token or keychain access:** Never reads, copies, or symlinks OAuth tokens or macOS Keychains, and never stages an isolated `HOME`.
- **Local child processes:** Spawns unmodified `agy acp` (kept alive for the interactive session and reaped on turn exit for ephemeral runs, plugin unload, or process exit) and `agy models`, plus the local stdio `hermes-tools` MCP bridge over a peer-checked Unix domain socket.
- **Reads outside plugin data:** Reads inbound attachment cache directories under `<HERMES_HOME>/cache/`; when opt-in `include_project_dirs: true` is enabled, copies `<HERMES_HOME>/projects.db` (and sidecars) into a private `0700` temp directory using `O_NOFOLLOW` (failing closed if `os.O_NOFOLLOW` is unavailable) and queries it read-only; reads Hermes config read-only (`load_config_readonly`) for opt-in plugin settings.
- **Approvals and telemetry:** Shell requests always run through Hermes's `check_all_command_guards` (never skipped by bypass), non-shell requests honor Hermes's tool approval policy (including Hermes-controlled bypass), ACP standing-allow options are never selected, and the plugin adds no external telemetry or usage reporting.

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
- ACP permission requests follow Hermes's approval policy in two branches: shell commands always run through `check_all_command_guards` (never skipped by bypass); non-shell tools honor Hermes's tool approval policy (including Hermes-controlled bypass when active, otherwise requesting tool approval with a redacted JSON reason and empty `rule_key`). The plugin never selects an ACP standing-allow option.

The terms still prohibit token extraction or copying, modifying or bypassing the Antigravity runtime, raw model-proxy or external-loop repurposing, and sharing one entitlement across users. This plugin does none of those. Sign-in remains the operator's own `agy auth login`. It is not a shared service account.

## Tokens and keychains

The plugin never reads, copies, or symlinks Antigravity OAuth tokens or macOS Keychains.

`agy acp` and `agy models` receive a copy of the parent environment with `HERMES_HOME`, `HERMES_DELEGATED_MCP_SOCKET`, and `HERMES_DELEGATED_MCP_BOOTSTRAP` removed. `HOME` remains the operator's real home directory. The parent environment is left unchanged. Bridge socket and bootstrap values are placed only on the `hermes-tools` child when the local listener is held. They are not written to the shell environment, the session binding, or info logs.

## Images, files, and streaming

`agy` 1.5.21 accepts ACP image blocks, embedded text resources, and file links. Hermes image parts and files that already live in the inbound attachment cache are sent that way. Remote URLs stay in the text. Only regular files inside those cache directories are read.

Message chunks from `session/update` go to `_fire_stream_delta` when the agent has it, else to `stream_delta_callback` and to `stream_callback` when that is a different callable. Thought chunks go to `_fire_reasoning_delta`, else `reasoning_callback`, and stay out of the final reply. With `_hold_stream` set, the fallback callbacks stay silent and only non-final commentary is marked hidden.

Tool calls become one card per `toolCallId`: `tool_progress_callback("tool.started", ...)` once, then `tool_progress_callback("tool.completed", ...)` with the duration and error flag, plus `tool_complete_callback` with the display-safe arguments and the result.

A prompt ends after 300 seconds without an update or a permission request (configurable via `plugins.entries.hermes-agy.config.prompt_timeout`). Each of those events resets the idle timer. The turn also ends at 1800 seconds (configurable via `plugins.entries.hermes-agy.config.prompt_max_timeout`). Both settings accept positive finite numbers of seconds (clamped to a safe 86400s ceiling), fall back to the defaults (300s / 1800s) when unset, invalid, or overflowing, and enforce `hard = max(idle, configured_max)` (including when configured `prompt_timeout < 10s`).

A finished turn sets `completed`, `partial`, and `error`. `completed` is true when the turn was not interrupted. The projected rows are scrubbed for storage and appended to the caller's message list. When that agent has a session database, the list is flushed and `agent_persisted` is set. The ACP session binding is written only after that flush succeeds, so a turn that fails to commit is never resumed. `session_title` from `session_info_update` is returned, and passed to `agent.on_session_title` when that callable exists.

On a mid-turn failure (timeout, process exit, EOF, or ACP error), any already-recorded tool calls or interim text are captured, scrubbed (including JSON-escaped credentials before and after serialization), and appended to the returned `messages` list without inventing an empty assistant reply and without persisting a session binding, so Hermes reports partial activity accurately instead of claiming nothing ran. Once the current turn has observed tool activity, automatic same-turn fallback is refused so Hermes preserves the partial tool rows instead of replaying side effects on a fallback model; pre-tool rate-limit/billing failures continue to activate fallback normally. Failed turns stamp typed `failure_reason`, `failure_retryable`, and a plain-English `final_response` (including startup ACP `TimeoutError` failures as retryable `timeout`). A pending user interrupt is consumed on success and on failure, and reported as `interrupted` with its `interrupt_message`. An `agy` exit or prompt timeout also clears the stored binding, because that child can no longer be trusted to hold the session.

`agy` owns the conversation thread and compacts it itself. A turn whose agent reports `compression_checkpoint_required` therefore fails closed with `BLOCKED_MISSING_PREREQUISITE` before any child is spawned, instead of claiming a pre-compaction boundary Hermes never observed.

## Known `agy` 1.5.21 cold start

On `agy` 1.5.21, the first prompt can log `context deadline exceeded` while a cold MCP preload of `hermes-tools` runs past about 11.5 seconds. The plugin records that as a warning only. The session continues, the text is not treated as quota or billing, and no CLI flag changes `agy`'s deadline. Tool calls succeed normally once the child is warm.

## License

MIT. Copyright (c) 2026 Alex Derzhi. See [LICENSE](LICENSE).

Adapted error-phrase and process-group reaping helpers come from `antigravity-subscription-directsdk` (Copyright (c) 2026 soyelmismo, MIT).

Adapted `project_sync` SQLite lookup patterns come from Hermes Agent ([NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent), MIT).

## Rollback

Disable `hermes-agy`, or stop selecting `agy_acp_delegated`. Unload reaps each process group and releases each acquired listener once. There is no `state.db` migration to undo. A saved binding may remain. It holds no bootstrap and no socket path: only the ACP session id, the working directory, the directory, system prompt, and MCP fingerprints, and the `agy` version. The ACP session id inside it is still a bearer handle for `agy`'s store, so treat a restored profile as sensitive even after uninstall.
