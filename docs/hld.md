# HLD — hermes-agy delegated ACP provider

- Slug: agy-acp-plugin
- Track / chunk ids: Track 2 (standalone hermes-agy delegated ACP plugin; builds on Track 1 local stdio delegated-MCP UDS bridge)
- Brief: Confirmed chunk brief (2026-12-01)
- Date: 2026-12-01
- LLD: docs/lld.md
- Plugin version: 0.2.13
- Trial: docs/poc/poc.md (frozen). Observed binary: `agy` 1.5.21. Planning floor: family 1.5.20. Spec does not pin a patch.

`docs/poc/poc.md` listed eight missing `plugin_api.json` symbols. Spec adds `bridge_path`, `check_all_command_guards`, `propagate_context_to_thread`, and `finite_turn_required`. The fork companion is twelve symbols in six groups. The PoC file stays frozen.

## Problem

Hermes can already hand a whole conversation turn to an external runtime. Track 1 is that seam: `DelegatedRuntimeSpec`, the stdio turn lease, and the `hermes-tools` MCP server behind a peer-checked Unix socket. What Hermes does not yet have is a catalog-ready provider that uses those pieces to run Google's unmodified `agy acp` as the delegated agent.

The Antigravity plugins that exist today take the other road. One wraps `agy` as a Chat Completions stream and keeps the CLI signed in by staging credential files into a temporary `HOME`. The other speaks ACP but refuses Antigravity's native shell and file tools so Hermes's tool loop stays in front. Both fight the product this chunk is: Antigravity remains the agent, Hermes remains the host for Hermes tools, approvals, and the interactive single-user boundary.

Operators need a third-party plugin, `hermes-agy`, that coexists with `antigravity-subscription-directsdk` through a live soak. It has to be honest under Google's Section 6 and under Hermes Plugin Catalog Rules 11 and 12, and it has to build in parallel against small interfaces.

## Goals

- Publish a standalone MIT plugin, provider id `hermes-agy`, `api_mode="agy_acp_delegated"`, in the public repo `alexderz/hermes-agy`. Zero alias overlap with `antigravity-subscription-directsdk`. DirectSDK stays installed and enabled. Layout matches `plugins/t3-provider/` and `antigravity-subscription-directsdk`: `plugin.yaml` and `__init__.py` at the repo root.
- Register one `DelegatedRuntimeSpec` through `ctx.register_delegated_runtime(...)`. `register` calls `ctx.has_capability("delegated_runtime")` and returns before `register_provider` when the grant is absent, so no dangling `ProviderProfile` is published. `ctx.register_delegated_runtime` tracks the spec, unregisters it on unload, and raises `PermissionError` if the capability is missing. The operator grant is `<HERMES_HOME>/config.yaml` at `plugins.entries.hermes-agy.granted_capabilities: ["delegated_runtime"]`, not a key inside `plugin.yaml`. Flags: `owns_authoritative_thread=True`, `supports_hermes_compaction=False`, `refuses_checkpoint_required=True`, `background_review_fallback_mode=None`, `lease_host_id=None`. `activate_fallback` is `agent.turn_recovery.activate_delegated_runtime_fallback`. `close_session` is idempotent. `ctx.on_unload` still reaps processes, releases each acquired listener once, and calls `unregister_provider("hermes-agy", expected=profile)`. `register` stores `ctx.session_surface()` for the local-surface check.
- With `lease_host_id=None`, `_delegated_runtime_turn` uses `host_id="stdio"`, pushes and clears the 256-bit turn lease over the UDS bridge, and runs `_delegated_epilogue` when the turn returns and fallback does not activate. `run_turn` returns `messages` (the caller's list plus the assistant reply, appended in place) so the epilogue has the full turn. A finished turn sets `completed` and `error` (`None` on success) and flushes that list when a session database is open. Turn-stream `usage` counters are forwarded on that dict. `/usage` quota polling stays out of scope. Fallback runs only for `rate_limit`, `billing`, and `upstream_rate_limit`. `overloaded` does not.
- Spawn unmodified `agy acp` (observed `agy` 1.5.21; planning floor 1.5.20) over stdio in the user's real `HOME`. The child env is `os.environ.copy()` with `HERMES_DELEGATED_MCP_SOCKET`, `HERMES_DELEGATED_MCP_BOOTSTRAP`, and `HERMES_HOME` popped on the copy. The parent `os.environ` is never mutated. `agy models` uses the same copy-then-pop rule and does not spend inference tokens.
- Attach Hermes tools only as ACP `mcpServers`, command `<HERMES_PYTHON> -m agent.transports.hermes_tools_mcp_server`. When `acquire_listener()` is true, `HERMES_DELEGATED_MCP_SOCKET` (`bridge_path()`) and `HERMES_DELEGATED_MCP_BOOTSTRAP` appear only in that child's `env` as `[{name, value}]` with no `type` field. Each successful acquire is released once, including when `register_child` raises. When `acquire_listener()` is false, the same `mcpServers[0]` entry is still sent, with only `HERMES_HOME` and `PYTHONPATH`, and `register_child` is not called. The MCP server then serves the 19 stateless `EXPOSED_TOOLS` and omits the 11 session tools.
- Read sibling workspace folders from a temporary snapshot of `<HERMES_HOME>/projects.db`, scoped to the single project that owns `cwd` by `Path.relative_to`, not by string prefix. Drop empty normalizations, `cwd`, ancestors of `cwd` (including `/` and `$HOME`), and non-directories. Pass the rest through both repeatable `--add-dir` and `session/new` `additionalDirectories` (Trial 2). No owning project, or a missing database, means the single `cwd`. Cap `MAX_TRACKED_FOLDERS = 128`.
- On a fresh launch, a provider switch, or a missing ACP session, seed prior Hermes turns as conversation content on turn 1 only. Bounded at 32,000 characters. `agent.redact.redact_sensitive_text` plus explicit bootstrap and socket replacement. Prior turns sit inside an explicit transcript fence. A trailing copy of the current `user_message` is excluded. No prior turns means an empty seed. A non-empty seed is joined as `seed + "\n\n" + user_message`. The Hermes transcript is not rewritten. A successful `session/resume` or `session/load` does not re-seed.
- Under `oauth-personal`, admit only a local interactive operator. Refuse inbound `cron`, `subagent`, `fork`, and `oneshot`, plus `HERMES_SINGLE_QUERY_SESSION`, `finite_turn_required() is True`, and a non-local `session_surface` / `session_source`. The active auth method is not on the ACP wire (Trial 3), so every session is treated as `oauth-personal`. A refusal reaps a still-live child for that agent before it returns. Operator-lease session tools, including `delegate_task`, stay available on a listening (non-degraded) bridge.
- Bridge `session/request_permission` on a worker wrapped by `tools.thread_context.propagate_context_to_thread`, so the ACP reader stays live and the worker keeps this session's context and CLI approval callbacks. Execute and `CommandLine` requests call `tools.approval.check_all_command_guards` and are never skipped by `is_approval_bypass_active`. Other tools use bypass, else `request_tool_approval` with `rule_key=""` and a redacted canonical JSON reason. Never pass `--dangerously-skip-permissions`. One lock claims each permission id so cancel and a late worker cannot both write.
- Ship catalog metadata (`plugin.yaml`, `catalog-entry.yaml`) that is Rules 1–17 clean once the fork lists the twelve symbols below. `ProviderProfile.auth_type` is `external_process`. Adapted helpers keep `Copyright (c) 2026 soyelmismo`, `Copyright (c) 2026 Alex Derzhi`, and `Derived from antigravity-subscription-directsdk (MIT)`.
- Add twelve entries, in six groups, to the Hermes fork's `hermes_cli/data/plugin_api.json` so `hermes plugins validate` reports zero Rule 9 undocumented-import warnings for this plugin. Upstream PRs stay Later. See Fork companion metadata.

## Non-goals

- Chat Completions inference wrapping, a second `api_mode`, or a transport registration beside the delegated runtime.
- Reading, copying, symlinking, or probing `~/.gemini/antigravity-cli/antigravity-oauth-token`, `jetski-standalone-oauth-token`, or macOS `~/Library/Keychains`. Any isolated or temporary `HOME`. Any use of `--agent`.
- Unattended inbound `cron`, `subagent`, `fork`, `oneshot`, single-query, or remote-surface execution on personal OAuth. This HLD refuses those. A later Spec would have to relax that on purpose. This one does not.
- Replacing `t3-provider`, Streamable HTTP, or the Track 1 bridge. Vendoring those modules into this repo. A new daemon or background service.
- Disabling `antigravity-subscription-directsdk` in this chunk. `/usage` meter integration. Multimodal image and audio prompt blocks. Optional CLI helper subcommands. Windows and macOS live hardware verification.
- Injecting `SOUL.md`, `MEMORY.md`, `USER.md`, or session-role instructions as an outer system prompt or as `_meta.antigravity.systemPrompt`.
- Passing `--dangerously-skip-permissions`. Bypass is not a CLI flag, and it does not run before the command hardline floor.
- A `state.db` schema migration. Upstream `NousResearch/hermes-agent` and Nous Plugin Catalog pull requests (both Later).
- New rate limits, token budgets, or approval gates beyond the caller-kind boundary, the local-surface check, and the permission bridge confirmed above.
- A `session/steer` RPC. Trial 1 returned `-32601`. Mid-turn steering instead sends a concurrent `session/prompt` request on the active `sessionId`, falling back to Hermes's requeue path when no prompt is steerable.
- An agy CLI flag to stretch the MCP preload deadline. None was verified.
- Returning folders from `projects.db` projects that do not own `cwd`, or any ancestor of `cwd`.
- A per-tool `rule_key` such as `hermes-agy:<tool_name>`. Allowlists bind to `rule_key=""`.

## Users / operators

One operator, interactive, on a local surface (`cli`, `tui`, `desktop`, `gui`, `acp`, or `local`), personal OAuth (`oauth-personal`), using the Hermes CLI, the existing Webapp, or the existing Questions pane. They already have `agy` signed in under their real `HOME`. They enable `hermes-agy` next to DirectSDK and grant `delegated_runtime` in that profile's `config.yaml`.

Hermes itself is the other caller that matters. Cron, subagents, forks, oneshots, single-query sessions, unattended agents, and remote messaging or webhook surfaces can reach a provider by inheriting `api_mode`. Under `oauth-personal` this plugin refuses those before spawn, and it reaps a leftover child if one is still mapped. A tool call the operator's own turn makes, including `delegate_task`, is not an inbound caller of this plugin. The child runs on Hermes's configured delegation model. If that model is also `agy_acp_delegated`, the child turn hits the same caller-kind refusal.

Builders and reviewers are the implementation audience. They build item branches against the accepted LLD and against fakes of the contracts in Shape. They do not need a live `agy` to unit-test a single module.

## UX / stories

n/a — headless delegated provider plugin with no new UI screens; existing Hermes Webapp, CLI, and Questions pane surfaces retain their existing layouts.

Permission prompts and session questions use the Hermes approval callback and the Questions pane that already exist. This chunk adds no screen, no layout, and no mockup. Command cards show the real `CommandLine`, not a model-written title.

## Comparables

[comparables.md](comparables.md). Four real examples. Look-around was not waived.

DirectSDK contributes catalog and error-classification patterns and process reaping, and it is the compliance counterexample for credential staging, prompt injection, and native-tool suppression. `antigravity-acp-provider` contributes a thin stdio JSON-RPC client, and it is the counterexample for refusing native tools to stay an inference backend. Hermes `t3-provider` and `codex_app_server` contribute the delegated-runtime envelope, the UDS bridge, the snapshot reader, and conversation-only seeding. This plugin does not take T3's server, Codex's fallback mode, or a core-tree home. The `projects.db` copy follows `plugins/t3-provider/project_sync.py`: `O_NOFOLLOW`, `uri=True`, and `Path.relative_to`. ACP session setup contributes `mcpServers` env-on-the-child and agent sovereignty. The wire details Trial locked are in `docs/poc/poc.md` and `docs/lld.md`. Observed build: `agy` 1.5.21. Planning floor: 1.5.20.

## Shape

One Hermes session owns at most one long-lived `agy acp` subprocess. That process is the Antigravity session: identity, native tools, and conversation. Hermes core owns the turn lease, the transcript projection, and teardown dispatch. The plugin owns the ACP child and a single `sessions.model_config` binding. Modules talk through the contracts below. Each piece of state has one writer.

The core stays small. Track 1 already moves the lease, the epilogue, the socket, and the tool server. This plugin does not reimplement them and does not wrap them in a service.

The process map key is `(os.path.realpath(str(get_hermes_home())), session_id)`. This plugin does not import `hermes_home_key`.

### Components

| Component | Owns | Speaks to others through |
| --- | --- | --- |
| `acp-stdio` | JSON-RPC framing on one byte stream: ids, results, notifications, transport errors. NDJSON only. The permission-id claim lock | `request(method, params)`, `notify`, an iterator of server requests and notifications. No process policy and no Hermes imports that touch credentials |
| `session-proc` | The `agy acp` process group, the in-memory subprocess map, and the durable binding key. The only writer of all three. `listener_acquired` on each `Proc` | `open`, `prompt`, `cancel`, `close(agent)`. Reads and writes the binding with `get_model_config_value` / `patch_model_config` (or `db.get_session_model_config_value` / `db.patch_session_model_config`). No private `_` database method. Consumes an MCP spec and a directory list. Does not decide approvals or caller kind |
| `mcp-attach` | One listener ref and one bootstrap secret per successful acquire. The secret is the string `register_child` returns. The socket is `bridge_path()` | `attachment(agent) -> mcp server entry` plus `listener_acquired`. Degraded entry when `acquire_listener()` is `False` still names `hermes-tools` and omits both bridge env vars. Does not spawn `agy` |
| `project-dirs` | Nothing durable. A temp snapshot it deletes | `additional_directories(cwd) -> list` of sibling folders of the single owning project, after ancestor and `$HOME` drops. Empty list means "cwd only". Cap 128 |
| `history-seed` | Nothing durable. Does not write `state.db` or the message list it was given | `seed_turn(user_message, messages) -> str`, called only when `session-proc` says this is turn 1 of a new ACP session |
| `approval-policy` | Nothing durable | `admit(agent)` before a turn, `decide(...)` during `session/request_permission` on a context-propagated worker |
| `model-catalog` | Nothing durable. A short-lived `agy models` process, reaped by the same process helper `session-proc` uses for oneshots | `list_models() -> catalog rows`. Copied env. Does not open an ACP session and does not read credential files |
| `turn-adapter` | The `DelegatedRuntimeSpec`, the per-turn interrupt disposer, and the mapping from ACP events to Hermes callbacks and the `run_turn` result dict | `run_turn` with the signature `DelegatedRuntimeSpec` already requires. `register_delegated_interrupt_hooks(agent, request_interrupt=..., request_steer=...)`. Wraps the permission worker with `propagate_context_to_thread`. Does not write the binding |

### Fork companion metadata

Hermes fork file `hermes_cli/data/plugin_api.json` only. Not vendored in `alexderz/hermes-agy`. Twelve symbols, six groups:

1. `agent.transports.delegated_mcp_uds`: `acquire_listener`, `release_listener`, `register_child`, `unregister_child`, `bridge_path`
2. `agent.delegated_mcp_scope:derive_caller_kind`
3. `agent.transports.hermes_tools_mcp_server:HERMES_TOOLS_MCP_SERVER_NAME`
4. `tools.approval`: `is_approval_bypass_active`, `request_tool_approval`, `check_all_command_guards`
5. `tools.thread_context:propagate_context_to_thread`
6. `gateway.session_finite:finite_turn_required`

`request_tool_approval` is called with `rule_key=""`. `check_all_command_guards` is the execute path and runs its hardline floor before yolo or bypass. `propagate_context_to_thread` keeps `HERMES_SESSION_KEY` and the CLI approval callbacks on the permission worker.

Already public, and not part of this companion: `providers` (`register_provider`, `unregister_provider`), `providers.base` (`ProviderProfile`), `agent.delegated_runtime:DelegatedRuntimeSpec`, `agent.turn_recovery:activate_delegated_runtime_fallback`, `agent.interrupt_control:register_delegated_interrupt_hooks`, `hermes_constants` (`get_hermes_home`), `agent.runtime_cwd:resolve_agent_cwd`, `agent.redact:redact_sensitive_text`, `hermes_cli.plugin_session:session_source`, and `PluginContext.session_surface`.

The plugin does not import `hermes_cli.providers`, `tools.approval_context`, or `hermes_home_key`.

Publishing `register_child` and `bridge_path` lets another plugin in the same process impersonate an operator lease. Fork review should scope `register_child` to `delegated_runtime`-granted callers, or track that as a follow-up. `request_tool_approval` and `check_all_command_guards` stay within the `rule_key=""` and hardline-floor rules in the LLD.

### Catalog metadata

`ProviderProfile` is registered in process with `auth_type="external_process"`, `name="hermes-agy"`, `api_mode="agy_acp_delegated"`, `display_name="Antigravity (ACP)"`, `aliases=()`, `env_vars=()`. `catalog_credential_files` is empty. No Antigravity token path. No keychain path.

`plugin.yaml` uses Hermes manifest version 2 (`kind: standalone`, `capabilities: [delegated_runtime]`, `external_dependencies: [{command: agy}]`, `requires_hermes: ">=0.23.4"`). `catalog-entry.yaml` uses the keys `scripts/validate_plugin_catalog.py` accepts: `name`, `repo`, `sha`, `description` (including the `Disclosure —` paragraph), `maintainer`, `tier: community`, `category: models`, `requires_hermes`, `docs_url`, `version`, `readme`, `platforms`, and map-valued `capabilities`. Exact fields are in `docs/lld.md`.

### Binding

`sessions.model_config["hermes_agy_acp"]` is `{session_id, cwd, dirs_fingerprint, agy_version}`. No socket path, no bootstrap, no lease token. `session-proc` is the sole writer, through the public session-store methods named above. The binding survives `close_session`. The in-memory map does not.

The ACP `sessionId` in that binding is a bearer handle for agy's store under the shared OS `HOME`. It stays out of info logs. Resume accepts only an id read from this profile's binding.

### Architecture

```text
operator (real HOME, existing agy login, local surface)
        |
        v
Hermes turn
  derive_caller_kind
  then HERMES_SINGLE_QUERY_SESSION, finite_turn_required(), session_surface / session_source
  refuse cron | subagent | fork | oneshot | non_local_surface
  (reap a mapped child before the refusal returns)
        |
        v
session-proc  (sole writer: process map + model_config["hermes_agy_acp"])
  map key = realpath(get_hermes_home()), session_id
  env = os.environ.copy(); pop bridge vars and HERMES_HOME on the copy
        |                         \
        |                          +-- project-dirs (one owning project, relative_to, no ancestors)
        v
agy acp   NDJSON stdio            mcpServers[0] = hermes-tools
  native tools                      full: socket + bootstrap via bridge_path / register_child
  session/request_permission        degraded: HERMES_HOME + PYTHONPATH only, 19 stateless tools
        |
        v
permission worker (propagate_context_to_thread)
  execute / CommandLine -> check_all_command_guards (hardline floor first)
  other tools -> bypass or request_tool_approval(rule_key="")
  one lock, one JSON-RPC result per id
        |
        v
run_turn -> {final_response, messages, usage, api_calls, interrupted?}
        |
        v
core lease_clear + revoke_lease, then _delegated_epilogue
```

One box, one writer. The plugin does not sit on the credential path and does not own the lease.

### Flows

**Turn.** `has_capability` was true at load. `admit` allows only a local interactive `operator`. `resolve_agent_cwd` picks cwd. `additional_directories` returns that project's safe siblings or `[]`. `ensure` spawns `[agy, acp, --add-dir, ...]` from a copied env. `initialize` uses integer `protocolVersion` 1. `session/resume`, else `session/load`, else `session/new` plus a turn-1 seed. `session/set_model` with the effort-suffixed id, else `session/set_config_option` for `model` and `thought_level`. `session/prompt` content blocks. `session/update` projects message, thought, and tool frames. `usage` on the prompt result is copied into the return dict (`input_tokens`, `output_tokens`, `cached_read_tokens`, `cached_write_tokens`, `thought_tokens`, `total_tokens`). That is turn-stream accounting. It is not `/usage` quota polling, which stays out of scope. `messages` is the caller's list with the assistant reply appended. Prompt idle is 300s and resets when an update or a permission request arrives. The hard ceiling is off by default (`PROMPT_MAX_TIMEOUT` 0s); a positive `prompt_max_timeout` opts back in. Image and cache-file blocks are sent natively. Message chunks stream through `stream_callback`. Observed `agy` is 1.5.21. The planning floor remains 1.5.20.

**Model list.** `agy models` in the real `HOME`, copied env, no ACP session, no credential read. Rows are `<modelId>\t<Display Name>`. Effort suffixes are `-low`, `-medium`, `-high`, `-xhigh`. Some orchestrator ids have no suffix.

**Permission.** Reader enqueues `session/request_permission` and keeps reading. The worker is started only after `propagate_context_to_thread` wraps it on the turn thread. Execute and `CommandLine` call `check_all_command_guards(command, "local", approval_callback=None, has_host_access=True)`. Other tools call `is_approval_bypass_active` or `request_tool_approval(..., rule_key="", approval_callback=None)`. Allow maps to `allow_once` when that option exists. Otherwise the answer is `reject_once` or `cancelled`. `session/cancel`, EOF, or `close_session` claims every unclaimed id under the lock and writes at most one deny or cancel result.

**Close.** `SIGTERM`, 3 seconds, `SIGKILL` on the process group. `unregister_child` if a child was registered. `release_listener()` once if this proc acquired the listener. Drop the map entry. Keep the binding. `atexit` and `on_unload` do the same for every live group. They do not call `release_listener()` one extra time for the process.

## Persistence

No `state.db` migration. The only new durable field is `sessions.model_config["hermes_agy_acp"]` with the four binding keys. Reads use `sessions.get_model_config_value` or `db.get_session_model_config_value`. Writes use `sessions.patch_model_config` or `db.patch_session_model_config`. No private `_` method.

`projects.db` is read through a temp copy. The source db and any regular `-wal` and `-journal` sidecars are opened with `os.O_NOFOLLOW` so a symlink or FIFO cannot win a race between `lstat` and `open`. A pre/post `stat` signature must match, with up to 3 attempts. SQLite opens only the temp copy: `sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)`. It never falls back to `<HERMES_HOME>/projects.db`. Rows whose `normalize_strict_abs_path` is `""` are discarded before `realpath`, so a relative db path cannot become the process cwd. Ownership uses `Path.relative_to` on both the normalized path and the realpath. `/srv/app` does not contain `/srv/app-secret`. The query joins `projects` to `project_folders` and skips archived projects. Only the project whose folder contains `cwd` is kept (longest containing folder, then `is_primary`, then smallest `slug`). From that project's siblings, drop `cwd`, any ancestor of `cwd` (including `/` and `os.path.realpath(os.path.expanduser("~"))`), and non-directories. Cap at 128. No owning project returns `[]`. The temp dir is removed in `finally`. Nothing is written back beside `<HERMES_HOME>/projects.db`.

The history seed does not insert transcript rows. It redacts with `redact_sensitive_text` and fences prior turns as reference context. `run_turn` returns a new `messages` list so `_delegated_epilogue` can persist the assistant reply through the existing core path.

Antigravity's own conversation stays in agy's store under the real `HOME`. The binding's `session_id` is what `session/resume` sends. It is a bearer handle for that shared store. It is not an info-log field and it is not a credential. Resume uses only the id stored on this profile's binding.

## Worker rules

- `session-proc` is the only writer of the process map and of `hermes_agy_acp`.
- The stdout reader never calls `check_all_command_guards` or `request_tool_approval` inline.
- The permission worker is the callable returned by `propagate_context_to_thread`, built on the turn thread.
- A single lock claims each `session/request_permission` id. The loser does not write.
- `register_delegated_interrupt_hooks` keywords are `request_interrupt` and `request_steer`. `request_steer` does not send `session/steer`.
- `close_session` is idempotent and fast when this runtime does not own the agent.
- `acquire_listener` and `release_listener` are 1:1. A raise from `register_child` still releases.
- Intra-plugin imports use `try: from .X import ... except ImportError: from X import ...`.
- Do not read, copy, symlink, or probe Antigravity token files or keychains. Do not create a temporary `HOME`. Do not pass `--agent`.
- Do not mutate `os.environ`. Copy it, then pop the bridge names and `HERMES_HOME` on the copy passed to `Popen`.
- Do not put `HERMES_DELEGATED_MCP_SOCKET` or `HERMES_DELEGATED_MCP_BOOTSTRAP` on the `agy acp` process. Do not log those values or the lease token. Do not put them on a degraded `mcpServers` entry.
- Do not omit `mcpServers` when the listener is down. The stateless `hermes-tools` entry still goes out.
- Do not inject Hermes identity files as a system prompt or as `_meta.antigravity.systemPrompt`. The turn-1 seed is a fenced transcript, not new instructions.
- Do not pass `--dangerously-skip-permissions`. Do not call `is_approval_bypass_active` before `check_all_command_guards` on an execute request. Do not pass `rule_key="hermes-agy:<tool_name>"`. Do not add a rate limit or an extra approval gate.
- Do not select `allow_always`, `allow_session`, or `options[0]` when `allow_once` is missing.
- Do not write `<HERMES_HOME>/projects.db` or sidecars beside it. Do not return folders from a project that does not own `cwd`. Do not return ancestors of `cwd`. Do not open the live database. Do not mutate prior Hermes transcript rows to seed history.
- Do not add a second writer for `hermes_agy_acp` or for the subprocess map. Do not register a second listener or a TCP bridge. Do not import `hermes_home_key`.
- Under `oauth-personal`, do not admit inbound `cron`, `subagent`, `fork`, `oneshot`, unattended, or non-local surfaces. On refusal, reap a still-live mapped child first. Do not remove `delegate_task` from the session-tool set on a listening bridge.
- Do not import `plugins/t3-provider`. Copying the snapshot algorithm brings a Hermes MIT attribution line. Copying a DirectSDK helper brings the soyelmismo line required above.
- Do not disable DirectSDK, do not vendor Hermes core into this repo, and do not open the upstream core or catalog PRs in this chunk.
- Do not import `hermes_cli.providers` or `tools.approval_context`.
- Public files stay free of private hostnames, private addresses, home-directory paths, and internal ticket ids. Write `<HERMES_HOME>`, `<USER_HOME>`, `~/.hermes`, `~/.gemini/antigravity-cli`, and `<HERMES_PYTHON>`.

## Open

Resolved by Trial (`docs/poc/poc.md`) and locked in `docs/lld.md` and `docs/contracts.md`. The LLD does not invent a wire field the probes did not see.

- Framing is NDJSON. `protocolVersion` is the integer `1`.
- `mcpServers` is a list. Env entries are `{name, value}` with no `type`. Bridge env is absent from Antigravity's shell.
- Workspace uses both `--add-dir` and `additionalDirectories`, limited to the owning project's safe siblings.
- `session/resume` kept the conversation across a new process and a fresh `mcpServers` list. `session/load` is the fallback.
- There is no `session/steer` (`-32601`); mid-turn steering uses a concurrent `session/prompt` on the active `sessionId`.
- Auth fail-closes to `oauth-personal`. `oneshot` is refused, including probe errors, an empty session id, and `HERMES_SINGLE_QUERY_SESSION`. Unattended and non-local surfaces are refused too.
- Cold MCP preload can hit `context deadline exceeded` at about 11.5s. The session still opens. The plugin logs a warning and does not add a deadline flag.

## Alternatives rejected (Design it twice)

**Per-turn spawn.** Start `agy acp`, send one prompt, exit. Fewer live processes and no resume table. It loses. Antigravity's conversation lives in the ACP session. Spawning per turn either replays Hermes history on every turn, which fights Section 6, or forgets the agent's own thread. It also repeats `session/new` and MCP attach for every message. A long-lived process per Hermes session keeps one ACP `sessionId`, attaches `mcpServers` once per process, and lets turn 1 seeding happen only when the binding is new.

**Shared daemon, one `agy` with `--process-per-session`.** One supervisor multiplexes sessions. It loses. This chunk would grow a second long-running service, a second owner of session ids, and a lifecycle `close_session` does not fully own. Track 1 already refused a TCP stand-in for the bridge. A per-session subprocess is one map, one process group, and one teardown path. Gall's law: ship that core. A daemon is a later product only if a measured limit says one process per session is not enough. No such limit is in the brief.

**Plugin-owned lease or a private MCP channel.** Rejected because `_delegated_runtime_turn` and `delegated_mcp_uds` already own both. A second lease writer would split revocation. A private channel would break the standard `mcpServers` env boundary.

**Importing `t3-provider` helpers.** Rejected. Those modules are not plugin API. The snapshot and the seed are patterns to reimplement behind this plugin's interfaces, with attribution when lines are copied. The containment rules follow `project_sync.py` without importing it.

**Reading token files to learn the auth method.** Rejected. Trial 3 showed the wire does not name the active method, and Rule 11 forbids the read. Fail closed to `oauth-personal`.

**Blocking the ACP reader on the approval card.** Rejected. `session/cancel`, process EOF, and `session/update` must keep flowing. The approval call runs on a worker that inherited the turn context.

**Bare `threading.Thread` for approvals.** Rejected. A bare thread drops `HERMES_SESSION_KEY` and the CLI callback, so cards fall back to `"default"` and session allowlists leak across concurrent sessions. `propagate_context_to_thread` is the wrapper.

**Omitting `mcpServers` when the listener is down.** Rejected. The stateless MCP server still serves the 19 `EXPOSED_TOOLS` when the two bridge variables are unset. Dropping the entry would hide those tools from Antigravity.

**Dumping every folder in `projects.db`, or matching paths by string prefix.** Rejected. Unrelated projects and lookalike prefixes (`/srv/app` versus `/srv/app-secret`) must not become `--add-dir` paths. Ancestors, `/`, and `$HOME` are not siblings.

**`rule_key="hermes-agy:<tool_name>"`.** Rejected. That key would permanently auto-approve every later call of the tool. `rule_key=""` hashes `(tool_name, reason)`.

**Bypass before the command floor.** Rejected. `check_all_command_guards` runs `_floor_block` before yolo or bypass. `is_approval_bypass_active` is not a shortcut around it.

## Risks & Mitigations

- **Wire mismatch.** `agy` 1.5.21 matched the Trial record and can still move. The planning floor is 1.5.20. Mitigation: product code stays on `acp-stdio` so a framing fix does not spread. LLD names only fields Trial saw.
- **Silent credential creep.** A future "just see if the token exists" check breaks Rule 11. Mitigation: the invariant is no open, no stat, no symlink of those paths. Security review treats any such call as a reject. Auth observation uses `agy`'s own stdout. Redaction uses `redact_sensitive_text`, which does not open those files.
- **Bridge env leak.** A spawn helper that copies `env` onto `agy`, or that pops names on the live `os.environ`, would expose the bootstrap secret or change the parent. Mitigation: `env = os.environ.copy()`, pop on the copy, `mcp-attach` returns the child entry, Trial 1 checked the shell environment.
- **Cold MCP preload.** A first prompt can run before `hermes-tools` is declared. `agy` 1.5.21 logged `context deadline exceeded` after about 11.5s and still opened the session. Mitigation: log the deadline warning, do not classify it as quota, allow the warm child on the next prompt. Do not invent a CLI flag.
- **Degraded attach.** `acquire_listener()` false used to be specified as "send no mcpServers", which would drop the 19 stateless tools. Mitigation: still send `hermes-tools` with `HERMES_HOME` and `PYTHONPATH` only. No `register_child`, no bridge env.
- **Listener imbalance.** A blanket `release_listener()` would drop a listener another attachment still holds, and a raise after acquire would leak one. Mitigation: `listener_acquired` on the attachment, release in the `register_child` exception path, release once per acquired proc on close.
- **Platforms without peer credentials.** Session tools, including `delegate_task`, disappear. Mitigation: documented degrade to the 19 stateless tools through the same MCP entry. No loopback socket. Live Windows and macOS checks are out of scope. The `False` return is the seam.
- **Dead binding.** Resume can fail after a crash. Mitigation: `session-proc` tries `session/resume`, then `session/load`, then rebinds with `session/new` and seeds turn 1 as conversation. It does not rewrite Hermes history and it does not spawn a second process for the same Hermes session.
- **Orphans.** A killed parent can leave `agy` and the MCP child. A refused follow-up turn can leave a child that still holds the brief core lease window. Mitigation: process group, idempotent `close_session`, and `admit` calls `close_session` when the map still has a live process. Trial 2 checked orphans. Reaping logic is adapted from DirectSDK's tracked children without the temporary `HOME`.
- **Caller-kind miss.** An unattended job, a `-q`/`-z` session with no row, or a webhook can inherit the provider. `derive_caller_kind` can return `operator` when the session row is missing. Mitigation: also read `HERMES_SINGLE_QUERY_SESSION`, `finite_turn_required()`, `session_surface`, and `session_source`. Fail closed before spawn. `background_review_fallback_mode=None` means an unrouted background review is not silently sent to another `api_mode`.
- **False fallback.** A refusal whose `error` text looks like a rate limit would retry on another provider. `overloaded` is not in `_RATE_LIMIT_REASONS`. Mitigation: refusal and auth strings avoid `429`, `rate`, `quota`, `billing`, and `overloaded`. Fallback runs only for `rate_limit`, `billing`, and `upstream_rate_limit`.
- **Alias clash with DirectSDK.** Mitigation: provider id `hermes-agy`, `api_mode` `agy_acp_delegated`, no shared alias. Soak keeps DirectSDK enabled. This chunk does not remove it. `auth_type` is `external_process`.
- **Validate red.** The public plugin can import bridge, approval, thread-context, and finite-turn symbols the fork has not listed. Mitigation: the twelve-symbol companion, and no extra fork edits. `register_delegated_interrupt_hooks`, `providers`, `providers.base`, `hermes_constants`, `resolve_agent_cwd`, `redact_sensitive_text`, `session_source`, and `session_surface` are already public.
- **Same-process lease impersonation.** `register_child` plus `bridge_path` are enough for another plugin in this process to mint an operator-lease child. Mitigation: say so in the fork review and scope `register_child` to `delegated_runtime`-granted callers, or a follow-up that does.
- **Approval allowlist too wide.** A stable `rule_key` per tool name would auto-approve later calls. A model-written `title` or `toolSummary` would hide the real arguments. Mitigation: `rule_key=""`, reason is redacted canonical JSON of `rawInput`. Commands go through `check_all_command_guards`, which shows `CommandLine` and runs the hardline floor first.
- **Cross-session approval leak.** A worker without the turn context uses session key `"default"`. Mitigation: `propagate_context_to_thread`. An offline test runs two sessions at once and checks that an allowlist entry does not cross.
- **Double permission result.** Cancel and a late worker can both write one id. Mitigation: one lock, claim-before-write, late results discarded.
- **History seed leaks a secret or a new instruction.** Mitigation: `redact_sensitive_text`, replace live bootstrap and socket substrings, fence the prior turns, drop a duplicated current user turn, keep the newest bounded tail. The bound is 32,000 characters, a Hermes convention, not a new product quota.
- **Cross-profile mix-up.** Mitigation: map key is `realpath(get_hermes_home())` plus `session_id`. Resume accepts only this profile's stored id. The ACP `sessionId` remains a bearer handle inside the shared OS `HOME` store and stays out of info logs.
- **Workspace leak.** A full dump, a string prefix, a relative path, or an ancestor would hand Antigravity the wrong tree, including `/` or `$HOME`. Mitigation: `O_NOFOLLOW`, `uri=True` on the temp copy only, discard `""` before `realpath`, `Path.relative_to`, drop ancestors, cap 128, discard the snapshot on `stat` mismatch.
