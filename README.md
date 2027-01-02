# hermes-agy

`hermes-agy` is a delegated Antigravity ACP provider for Hermes Agent.

Antigravity stays the agent. The plugin starts the unmodified `agy acp` command in your real `HOME`. Hermes keeps hosting Hermes tools: a local stdio `hermes-tools` bridge over a Unix socket, plus Hermes approval guards. The provider name is `hermes-agy` and its `api_mode` is `agy_acp_delegated`.

The plugin is standalone. `plugin.yaml` sits next to `__init__.py` at the repository root. Runtime code uses the Python standard library only.

## What 0.2.x adds

- **Explicit named logins and timed reservations (0.2.20).** Optional operator-configured
  `plugins.entries.hermes-agy.accounts` run sessions on separately signed-in named Antigravity
  logins, assigned by declared priority/eligibility and persisted per session; `/agy-reserve`
  provides explicit timed reservations to authorized owners. Sign-in stays in the unmodified
  `agy` CLI; there is no automatic account switching, fallback, quota pooling, or credential
  transfer between logins, and a removed login or changed directory fails closed. Named login
  assignment and reservations require the companion Hermes fork update.
- **Native background review and full-tip session branching (0.2.19).** A validated Hermes native background-review fork opens an isolated Antigravity `session/fork` with the granted review tools and expected model/effort, and `fork_session` branches a persisted or live ACP session at its full tip (a truncated `through_message_id` branch returns `None`). Native review and full-tip branching require the companion Hermes fork update.
- **Delegated browser and computer-use MCP auto-allow (0.2.18).** ACP permissions auto-allow only the closed 3-tool `DELEGATED_WEB_CUA_MCP_TOOLS` set (`browser_exec`, `browser_vault`, `computer_use`) via one-shot `allow_once` when the process has a non-degraded `hermes-tools` UDS bridge attachment, the dispatch shape is exact (`call_mcp_tool` with `ServerName == "hermes-tools"` and allowed top-level keys only, or the legacy `mcp_hermes-tools_<tool>` name), no shell payload is present, and `Arguments` (when supplied) is a dict with a known `browser_vault` action or non-empty `computer_use` action. `browser_cdp` and `browser_dialog` stay behind the normal ACP approval gate. `HERMES_TOOL_GUIDANCE` adds a concise web/browser/desktop line covering `web_extract`, `browser_exec`/`browser_vault`, `computer_use`, and handing CAPTCHAs/Turnstile/MFA to the human on Live Screen.
- **Remote-node MCP handoff and forwarded server name collision defense (0.2.17).** User-forwarded MCP servers whose stripped lowercase name equals the reserved `hermes-tools` bridge name are dropped in `session_config` and again in `mcp_attach` (entries, fingerprint, and forwarded secrets excluded). ACP permissions auto-allow only the closed 7-tool `REMOTE_NODE_MCP_TOOLS` set (`remote_machines`, `remote_exec`, `remote_read_file`, `remote_write_file`, `remote_patch`, `remote_search_files`, `remote_process`) via `allow_once` when the process has a non-degraded `hermes-tools` UDS bridge attachment, the dispatch shape is exact (`call_mcp_tool` with `ServerName == "hermes-tools"` and allowed top-level keys only, or the legacy `mcp_hermes-tools_<tool>` name), and no shell payload is present; anything else falls through to the normal approval gate (fail closed). `HERMES_TOOL_GUIDANCE` now points the model at the `remote_*` tools.
- **Transient systemd scope OOM isolation and idle child reaping (0.2.16).** On Linux, `agy acp` children now launch inside a transient user scope (`hermes-agy-<owner_pid>-<token>.scope`) via `systemd-run --user --scope` with `MemoryAccounting=yes`, an automatic per-scope `MemoryMax` (`min(6144, max(2048, physical_ram_mb // 4))`, clamped to any tighter enclosing cgroup `memory.max`; configurable via `child_memory_max_mb` / `HERMES_AGY_CHILD_MEMORY_MAX_MB`, `0`/`false`/`off` disables `MemoryMax` while keeping the scope), and `choom -n 1000` so a runaway delegated command is OOM-killed inside its own scope instead of taking down the host service or sibling services (opt-out via `scope_isolation: false` / `HERMES_AGY_SCOPE_ISOLATION=0`; graceful no-op on non-Linux or when the user bus is absent). Reaping stops the scope unit (`systemctl --user --no-block stop`) to clean up double-forked descendants, and a one-time startup orphan sweep stops only `hermes-agy-<pid>-*.scope` units whose owner PID is dead. A lightweight background reaper also reaps truly idle `agy acp` children after `idle_reap_seconds` (`HERMES_AGY_IDLE_REAP_SECONDS`, default `900`s, `0`/`false`/`off` disables), unregistering the child's UDS bridge registration while preserving the persisted `hermes_agy_acp` thread binding so the next turn resumes seamlessly via `session/resume`.
- **Session closes are owned, not keyed (0.2.15).** `close_session`, `cancel`, and `steer` ignore a live child owned by a different agent instance, so a background-review or `/btw` fork that shares the parent's `session_id` and finishes mid-turn can no longer reap, cancel, or steer the parent's `agy acp` child — which used to end the owner's turn as `agy_exited:0`. A foreign close is an idempotent no-op, re-checked atomically under the per-key lock so a fork finishing inside the owner's `ensure()` cannot race it. `ensure()` never adopts another agent's child: an idle foreign child is retired under its own owner (unregistering that agent from the UDS bridge) and a mid-turn one is detached to retire on idle, while the resuming agent starts a fresh child, registers it under its own identity, and resumes the persisted ACP thread when the replaced child was healthy and its identity matched. An unexpected child exit now logs one structured warning with the exit code, `agy` version, `reaped`/`retire_on_idle`/`stale` flags, and a secret-scrubbed single-line stderr tail.
- **Mid-turn steers marked with `display_kind: "steer"` (0.2.14).** Projected mid-turn user steer rows (including deferred steers flushed on partial failure and standalone appended steers) now carry `"display_kind": "steer"`, matching Hermes core so intercom reply hooks, context compression, and Webapp transcript rendering recognize them as mid-turn steers rather than turn boundaries.
- **MCP tools stay approvals, not shell, on agy 1.5.26 (0.2.13).** agy 1.5.26 marks `call_mcp_tool` as `kind: "execute"`. That used to fail closed as a shell command with no command line, so every Hermes tool call was denied. A dispatch with `ServerName` and `ToolName` (or a legacy `mcp_*` name) takes the non-shell approval path. A `CommandLine` or other shell payload on that same request still goes through the command guard.
- **No default hard turn cap (0.2.12, fork-only).** The 1800s default maximum turn time is gone: `PROMPT_MAX_TIMEOUT` defaults to `0.0` (off), matching Hermes core's `agent.stream_max_lifetime`. The 300s inactivity timer still ends a silent turn, and a positive `plugins.entries.hermes-agy.config.prompt_max_timeout` opts back in to a hard ceiling (clamped to 86400s). An explicit `0` in config also disables the ceiling, even if the caller passed a positive default.
- **Viewer-prompt idle pause (0.2.12, fork-only).** While a person-answered viewer prompt is open for this Hermes session (`on_session_prompt` until every matching `on_session_prompt_settled`, including inline `secret_capture`), the prompt idle deadline keeps refreshing and the turn queue is polled so the open and the settle are noticed promptly. A configured hard ceiling (`PROMPT_MAX_TIMEOUT`, default `0` = off) still ends the turn. Settling the last open prompt grants one fresh idle window, including when that prompt opens and settles between polls. `session/cancel` still cancels, and the drain exits without waiting for the prompt. The prompt map stays bounded without dropping an in-flight drain, a live child, or an unanswered id past the per-session cap. Host tool guidance tells the model to use non-blocking `session_question_register` for questions and, when `secret_capture` is available, to use it for inline masked secret entry when requested — never asking for secrets in plain chat text.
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
- **Security hardening (0.2.7, fork-only).**
  - **Fail-closed shell approval classification (`approval_policy.py`).** Classifies shell permission requests across `kind == "execute"`, known shell tool names (`run_command`, `bash`, `sh`, `shell`, `terminal`, `exec_command`, `execute_command`), and shell payload keys (`CommandLine`, `command`, `cmd`, `script`, `shellCommand`, `argv`, plus `args` when already classified as shell, including direct list/tuple `args` and `raw_input`). Formats string vectors verbatim via `shlex.join`, fails closed without calling `check_all_command_guards` whenever any shell command field is malformed (non-string/non-sequence or containing non-string elements) or when no command text can be extracted, and checks every distinct extracted command candidate independently via `check_all_command_guards` (short-circuiting on first denial so one field cannot mask another via quoting or here-documents).
  - **Strict allow-list child environment (`model_catalog.py`, `session_config.py`).** `child_env()` constructs the environment passed to `agy models` and `agy acp` from a strict allow-list of baseline OS, terminal, keyring/SSH-agent (`DBUS_SESSION_BUS_ADDRESS`, `SSH_AUTH_SOCK`), proxy, CA, XDG, and display variables plus `LC_*`, `AGY_*`, and `HERMES_AGY_*` prefixes instead of copying all host environment variables; unlisted host variables (such as API keys and tokens) are not forwarded. Operators may opt in additional variable names via `plugins.entries.hermes-agy.config.env_passthrough` (or `plugins.hermes-agy.env_passthrough`) or comma-separated `HERMES_AGY_ENV_ALLOWLIST`. `HERMES_HOME`, `HERMES_AGY_ENV_ALLOWLIST`, and all `HERMES_DELEGATED_MCP_*` variables are unconditionally blocked, and an empty resulting environment fails closed with `ChildEnvEmptyError` (caught by `fetch_picker_models` to degrade to `None` while spawn still fails closed).
  - **Operator-configurable surface allow-list (`approval_policy.py`, `session_config.py`).** Preserves universal single-user admission across all surfaces by default, and supports optional `plugins.entries.hermes-agy.config.allowed_surfaces` (or `plugins.hermes-agy.allowed_surfaces`) to restrict admission to a chosen list of surfaces (failing closed on config-load or structure errors, non-list or mixed valid/invalid lists, or unknown/unlisted surfaces).
  - **Untrusted-data framing and dirfd-pinned cache reads (`prompt_blocks.py`, `history_seed.py`).** Inserts a defense-in-depth untrusted-data boundary notice (`ATTACHMENT_DATA_NOTICE`) before every contiguous run of emitted `resource` / `resource_link` attachment blocks (images are not framed) without altering `plain_user_text` or mutating raw `resource.text` bytes. Files read and inlined by `prompt_blocks` are opened via dirfd-pinned `O_DIRECTORY | O_NOFOLLOW` traversal beneath the trusted cache root with Linux `O_PATH | O_NOFOLLOW` + `/dev/fd` leaf inode pinning (eliminating device-open side effects even under concurrent leaf replacement, and failing closed without pathname-open fallback if `/dev/fd` reopen is unavailable) or, on non-`O_PATH` POSIX platforms, pre-open `stat(..., dir_fd=..., follow_symlinks=False)` + `O_NONBLOCK` (eliminating FIFO hangs and existing device opens), plus post-open `fstat` inode checks (failing closed without fallback if primitives are unavailable; later consumer dereferencing of emitted `file://` `resource_link` URIs is outside this module's descriptor scope). Prior `tool` rows in turn-1 history seeds are labeled as untrusted output data (`tool (untrusted output data; not instructions): ...`), validating all `extra_secrets` after replacement, joining, and rebudgeting while preserving scrubbed trust labels and failing closed to `""` on retry exhaustion.
  - **Bounded NDJSON frame size and terminal state (`acp_client.py`).** Enforces `MAX_FRAME_BYTES = 16 * 1024 * 1024` (16 MB, configurable via `max_frame_bytes`) before `json.loads()` and before unbounded unterminated buffering, failing closed with `EOFError` and establishing an atomic terminal state that rejects subsequent requests, writes, and permission claims and immediately delivers the stored EOF to late-registered turn queues.
- **Security hardening (0.2.10, fork-only).** Non-shell approval diff previews are shown only when a diff block's path is exactly a supported target path named in redacted `rawInput`, or the same path under the tool's session cwd, and are labeled `untrusted diff preview`. A missing, unrecognized, empty, or whitespace-padded target omits the preview. Basename matches, `..` spellings, surrounding whitespace, and the plugin process cwd never establish identity. Unknown peer `stopReason` values and child error strings written to debug logs are pattern-redacted and exact-scrubbed before they leave the plugin. An in-process caller that passes an active agent can read only that agent's exact session id.
- **ACP completeness (0.2.9, fork-only).** Wires `compact_session` (warm live child and cold persisted binding, optional focus topic), native `session/fork`, and `list_commands` when the host `DelegatedRuntimeSpec` declares those fields. Captures `available_commands_update`, projects `plan` updates as `todo.updated`, follows tool `locations` and throttled `tool.progress`, fail-closes idle permission requests, rejects unknown server requests with JSON-RPC `-32601`, syncs `configOptions` / modes / dynamic effort levels, formats non-text and `diff` blocks, surfaces `max_tokens` / `max_turn_requests` / `refusal` stop reasons, stores read-only `_meta.antigravity.tier`, and accepts opt-in `--disable-telemetry`, `--sandbox`, and `--log-file`. **`log_file` warning:** `agy`'s debug log may record prompts and file contents and is not path-confined. `log_file` is operator config only.
- **Mid-turn ACP steering (0.2.8, fork-only).** Steers an active turn directly via a concurrent `session/prompt` request on the live `sessionId` (`session/steer` remains forbidden because `agy acp` rejects it with `-32601`). `acp_client.py` tags turn-queue completions and errors with their request `msg_id`, `session_proc.steer(agent, text)` linearizes turn-ownership handoff under a per-prompt lock (refusing cleanly during startup, cancellation, or closing), and `_drain_turn` ignores superseded prompt completions/errors while summing incremental token usage across superseded and final responses, polling `agent._drain_pending_steer` every 250ms for `/steer` and `agent.steer(text)` delivery, recording scrubbed mid-turn user rows via `AcpTurnProjector.on_user_steer` without breaking transcript role alternation, and forwarding any undelivered or leftover steer text via `result["pending_steer"]`. When no steerable prompt is in flight, `runtime.run_turn`'s `request_steer` hook falls back cleanly to Hermes requeue.
- **Reasoning effort and modes.** `reasoning_config` effort is clamped onto the model's supported `low` / `medium` / `high` / `xhigh` ladder (defaulting bare models to `high`, preserving legacy model id suffixes when unset, and omitting `thought_level` for models that do not offer one). The ACP mode is `default` or `plan`, chosen from `agent.acp_mode`, the plugin config, or a read-only security mode. No bypass mode is ever forwarded.
- **Session hygiene and `/compact`.** A live child is reused only when the working directory, extra directories, system prompt fingerprint, MCP fingerprint, and opt-in CLI spawn flags still match; a CLI-flag change rotates the child and keeps the stored binding. `compact_session` prompts a live session, or a short-lived resumed session when only a persisted binding exists, with `/compact` or `/compact <focus>`.

## Prerequisites

- **OS:** POSIX — Linux or macOS. The `delegated_mcp_uds` bridge uses POSIX `AF_UNIX` domain sockets and `session_proc.py` uses POSIX process-group reaping; Windows is not supported.
- **Hermes Agent (fork-only for v0.2.20):** [`alexderz/hermes-agent`](https://github.com/alexderz/hermes-agent) `>=0.23.4` (`requires_hermes: ">=0.23.4"`). `v0.2.20` is a **fork-only** release: stock upstream [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) (including `v0.23.6`) does not yet ship `agent/delegated_runtime.py` or `agent/delegated_mcp_scope.py`, which this plugin imports unconditionally. Upstream Plugin Catalog submission remains blocked until both core PRs (`#163847` for `delegated_runtime` and `#163848` for `delegated_mcp_uds`) land in an upstream release and `requires_hermes` is bumped to that exact upstream release.
- **Python:** `>=3.11`.
- **Antigravity CLI:** The official `agy` CLI on `PATH`, already signed in under your real `HOME` (`agy acp --login`).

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

- **Official CLI & third-party OAuth:** Uses the official `agy` CLI, which the operator signs in to with personal OAuth (`agy acp --login`) under Antigravity's third-party terms. Prompts, conversation context, and files read by `agy` are transmitted by `agy` to Google's Antigravity service. Not affiliated with or endorsed by Google.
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
- `account_card` names the external flow and the command `agy acp --login`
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
- Single-user Hermes callers are admitted by default across every surface: `operator`, `subagent`, `fork`, `oneshot`, and `cron`, on `cli`, `tui`, `desktop`, `gui`, `acp`, `local`, `web`, and messaging surfaces.
- **Optional surface allow-list (`allowed_surfaces`).** Operators who want to restrict `hermes-agy` to specific surfaces (for example, local interactive surfaces only) can configure `allowed_surfaces` under `plugins.entries.hermes-agy.config.allowed_surfaces` (or `plugins.hermes-agy.allowed_surfaces`):

  ```yaml
  plugins:
    entries:
      hermes-agy:
        config:
          allowed_surfaces: ["cli", "tui", "desktop", "web", "local"]
  ```

  When config loads cleanly and `allowed_surfaces` is unset, `null`, or `[]`, universal single-user admission across all surfaces is preserved. When configured with a non-empty list of non-empty strings, the active surface from `ctx.session_surface()` must match one of the configured names (case-insensitive); an unknown, empty, or unlisted surface — or a config-load/structure error, non-list value, or list containing any empty or non-string entry — fails closed by closing any child via `on_refuse_close` and raising `CallerKindRefusedError`.
- A turn that cannot keep a long-lived session (blank session id, fork, oneshot, cron, `HERMES_SINGLE_QUERY_SESSION`, or a finite gateway turn) reaps its `agy acp` process when the turn ends. An interactive session with a real session id keeps the process across turns.
- ACP permission requests follow Hermes's approval policy in two branches: shell commands (identified by `kind == "execute"`, shell tool names, or shell payload keys `CommandLine`, `command`, `cmd`, `script`, `shellCommand`, `argv`) always run through `check_all_command_guards` (never skipped by bypass, checking every distinct extracted command candidate independently, and failing closed without calling the guard when any command field is malformed or no command text can be extracted). An MCP dispatch is not that shell path: `call_mcp_tool` with `ServerName` and `ToolName`, or a legacy `mcp_*` name, follows the non-shell branch even when agy sets `kind: "execute"`, unless the same request also carries a shell payload. Non-shell tools honor Hermes's tool approval policy (including Hermes-controlled bypass when active, otherwise requesting tool approval with a redacted JSON reason and empty `rule_key`). The plugin never selects an ACP standing-allow option.

The terms still prohibit token extraction or copying, modifying or bypassing the Antigravity runtime, raw model-proxy or external-loop repurposing, and sharing one entitlement across users. This plugin does none of those. Sign-in remains the operator's own `agy acp --login`. It is not a shared service account.

## Tokens and keychains

The plugin never reads, copies, or symlinks Antigravity OAuth tokens or macOS Keychains.

`agy acp` and `agy models` receive an allow-listed child environment: unlisted host variables (such as third-party API keys and tokens) are not forwarded by default, while baseline OS, terminal, keyring/SSH-agent (`DBUS_SESSION_BUS_ADDRESS`, `SSH_AUTH_SOCK`), proxy, CA bundle, XDG, and display variables plus `LC_*`, `AGY_*`, and `HERMES_AGY_*` prefixes are permitted so `agy` can authenticate and operate normally. Operators who need specific extra environment variables inside `agy` can opt them in via `plugins.entries.hermes-agy.config.env_passthrough` (or `plugins.hermes-agy.env_passthrough`) as a list of variable names, or via the comma-separated `HERMES_AGY_ENV_ALLOWLIST` environment variable. `HERMES_HOME`, `HERMES_AGY_ENV_ALLOWLIST`, and all `HERMES_DELEGATED_MCP_*` variables are unconditionally denied even if listed in opt-in passthrough, and an empty resulting environment fails closed with `ChildEnvEmptyError` (subclass of `RuntimeError`; `fetch_picker_models` catches it to degrade cleanly to `None` while spawning still fails closed). `HOME` remains the operator's real home directory. The parent environment is left unchanged. Bridge socket and bootstrap values are placed only on the `hermes-tools` child when the local listener is held. They are not written to the shell environment, the session binding, or info logs.

## Multiple logins (named data directories)

By default the plugin uses one login: the unflagged real-`HOME` login created by `agy acp --login`. To use more than one separately signed-in Antigravity account, list them under `plugins.entries.hermes-agy.accounts`. Each entry is an operator-owned login the plugin may use for this workload; the mapping is ordered and `default` is never added implicitly. With no `accounts` (or an empty mapping) behavior is unchanged and no extra binding fields are written.

```yaml
plugins:
  entries:
    hermes-agy:
      accounts:
        ultra_a:                      # three equal-priority primaries (Ultra peers)
          label: Ultra A
          priority: 0
          gemini_dir: /opt/agy-logins/ultra-a
        ultra_b:
          label: Ultra B
          priority: 0
          gemini_dir: /opt/agy-logins/ultra-b
        ultra_c:
          label: Ultra C
          priority: 0
          gemini_dir: /opt/agy-logins/ultra-c
        pro_backup:                   # lower-priority backup
          label: Pro backup
          priority: 1
          gemini_dir: /opt/agy-logins/pro-backup
        default:                      # optional: the original unflagged login; never takes a directory
          label: Original login
          priority: 2
```

- **IDs and fields.** Login IDs match `[a-z][a-z0-9_-]{0,47}`. `label` is a short public alias (defaults to the ID; no email). `priority` is a nonnegative integer, default `0`, lower runs first. Named logins require a unique, normalized absolute `gemini_dir` that must not resolve to the unflagged `~/.gemini` root or another account's directory. `default` is the legacy real-`HOME` login (root identity literal `default`); if listed it must not supply `gemini_dir`. Malformed configuration fails closed instead of falling back to the unflagged login. No plan names, account counts, quota ratios or implicit catch-alls are assumed.
- **Sign-in and flags.** Sign in each account with the unmodified CLI, for example `agy --gemini_dir=/opt/agy-logins/ultra-a login --no-browser`. The plugin never signs in, reads tokens or copies credentials between directories. ACP children receive `--gemini-dir <abs>` after `agy acp`; model discovery and other top-level commands receive `--gemini_dir=<abs>`. The legacy `default` login adds no flags. An unsupported or invalid flag never redirects to the default login. Each named directory is its own Gemini tree, so per-account customizations, skills and rules are separate too.
- **New assignment and model switches.** A new session (or an actual base-model change) picks among fresh, eligible logins that list the requested base model and have data for that model's own quota pool (`gemini*` -> `agy-gemini`, `claude*`/`gpt*` -> `agy-3p`). Pools are never summed and one group is never assumed to cover the other. Choices rank by priority ascending first (an eligible priority-0 Ultra still outranks a healthy priority-1 backup, even while hot), then healthy (`ok`) before `hot`, then higher weekly pace, then higher bottleneck remaining (the smaller of the weekly and 5-hour readings), then a stable per-session tie spread among equals (rendezvous by session id, declaration order when no session id is supplied). A login known to be signed out, stale, missing its model list, or exhausted in a running 5-hour or weekly window is never chosen. There is no account rotation, automatic failover or aggregate quota across logins.
- **Meter projection.** Selection reads only the usage meter's v1 projection in `<HERMES_HOME>/plugin-data/model-routing/state.json` (`agy_accounts`: `schema`, `stale_after_s`, per-login `label`/`priority`/`root_id`/`status`/`observed_at`/`models`/`pools`), never the meter's Python modules, provider endpoints or credentials. Refresh it with `hermes model-routing collect` or the meter's Refresh action. Freshness is judged per login with `stale_after_s`; readings more than 300 seconds in the future are rejected, and an expired weekly or 5-hour reset clears that window's old reading. When multi-login is configured but no trustworthy data exists, selection fails with actionable refresh instructions instead of falling back to the default login. The meter UI shows the active login label for a session and the pool/windows it draws from; it never exposes directories, root hashes or auth data.
- **Picker catalog.** With `accounts` configured, the provider picker catalog is the ordered union of each configured login's fresh monitor inventory, falling back to model discovery on that login's own directory; it never shows default-only models, never requires the default login to be signed in, and keeps effort vocabularies isolated per account root. Pinned sessions keep working at any positive remaining balance; only sign-out or an actual zero balance in a running window stops them.
- **Pinned sessions.** A session's first assignment is persisted in `model_config.hermes_agy_acp` with additive keys `login_id`, `login_root_id`, `login_model` (base model); older bindings without those fields remain the legacy `default` login forever. Pinned turns resolve that exact stored identity and never rank. A removed login ID or a changed directory (root identity mismatch) fails closed rather than falling back to the default. Pinned turns are not blocked by stale or missing meter readings (or by a global manual-only policy, or by a benched non-zero balance), but a fresh reading showing sign-out or an actual zero remaining balance in a running weekly or 5-hour window does fail and asks the operator whether to wait for the reset or switch models — account changes are never automatic.
- **Cache caveats.** Treat any login or model change as a cold cache: the plugin makes no claim that provider prompt/context cache is shared between accounts or survives a switch. Keyring isolation was verified only on hosts without a usable keyring (file-backed storage); confirm identity separation on a desktop with an active keyring before relying on it there.

## Images, files, and streaming

`agy` 1.5.21 accepts ACP image blocks, embedded text resources, and file links. Hermes image parts and files that already live in the inbound attachment cache are sent that way. Remote URLs stay in the text. Files read and inlined by `prompt_blocks` must be regular files inside those cache directories, opened via dirfd-pinned `O_DIRECTORY | O_NOFOLLOW` traversal beneath the trusted cache root with Linux `O_PATH | O_NOFOLLOW` + `/dev/fd` leaf inode pinning (failing closed without pathname-open fallback if `/dev/fd` reopen is unavailable; on non-`O_PATH` POSIX platforms, pre-open `stat(..., dir_fd=..., follow_symlinks=False)` + `O_NONBLOCK`) and post-open `fstat` inode checks (failing closed without fallback when those primitives are unavailable; this protects reads performed by `prompt_blocks` itself rather than later consumer dereferencing of `file://` `resource_link` URIs). Whenever embedded `resource` or `resource_link` attachment blocks are emitted (images are excluded), `prompt_blocks` inserts a defense-in-depth untrusted-data boundary notice text block (`ATTACHMENT_DATA_NOTICE`) immediately before every contiguous run of attachment blocks without modifying `plain_user_text` or raw `resource.text` file bytes.

Message chunks from `session/update` go to `_fire_stream_delta` when the agent has it, else to `stream_delta_callback` and to `stream_callback` when that is a different callable. Thought chunks go to `_fire_reasoning_delta`, else `reasoning_callback`, and stay out of the final reply. With `_hold_stream` set, the fallback callbacks stay silent and only non-final commentary is marked hidden.

Tool calls become one card per `toolCallId`: `tool_progress_callback("tool.started", ...)` once, then `tool_progress_callback("tool.completed", ...)` with the duration and error flag, plus `tool_complete_callback` with the display-safe arguments and the result.

A prompt ends after 300 seconds without an update or a permission request (configurable via `plugins.entries.hermes-agy.config.prompt_timeout`). Each of those events resets the idle timer. There is no maximum turn time by default (`prompt_max_timeout` / `PROMPT_MAX_TIMEOUT` defaults to `0`, off, matching Hermes core's `agent.stream_max_lifetime`). Set a positive `plugins.entries.hermes-agy.config.prompt_max_timeout` to opt back in to a hard ceiling (clamped to a safe 86400s ceiling); an explicit `0` disables it again. `prompt_timeout` accepts positive finite numbers of seconds, while `prompt_max_timeout` also accepts `0` to mean off; invalid or overflowing values fall back to the defaults (300s idle / 0s hard), and a positive ceiling enforces `hard = max(idle, configured_max)` (including when configured `prompt_timeout < 10s`).

Opt-in `agy acp` flags live under the same plugin config: `disable_telemetry`, `sandbox`, and `log_file` (passed as `--log-file` only when the path is a non-empty string that does not start with `-` and contains no control characters). **`log_file` warning:** `agy`'s debug log may record prompts and file contents and is not path-confined. `log_file` is operator config only; the plugin does not confine the path and does not redact the file `agy` writes.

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
