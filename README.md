# hermes-agy

`hermes-agy` is a delegated Antigravity ACP provider for Hermes Agent.

Antigravity stays the agent. The plugin starts the unmodified `agy acp` command in your real `HOME`. Hermes keeps hosting Hermes tools: a local stdio `hermes-tools` bridge over a Unix socket, plus Hermes approval guards. The provider name is `hermes-agy` and its `api_mode` is `agy_acp_delegated`.

The plugin is standalone. `plugin.yaml` sits next to `__init__.py` at the repository root. Runtime code uses the Python standard library only.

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

Message chunks from `session/update` go to `stream_delta_callback`, and also to `stream_callback` when that is a different callable. Thought chunks go to `reasoning_callback` and stay out of the final reply.

A prompt ends after 300 seconds without an update or a permission request. Each of those events resets the idle timer. The turn also ends at 1800 seconds.

A finished turn sets `completed`, `partial`, and `error`. `completed` is true when the turn was not interrupted. The assistant reply is appended to the caller's message list. When that agent has a session database, the list is flushed and `agent_persisted` is set.

## Known `agy` 1.5.21 cold start

On `agy` 1.5.21, the first prompt can log `context deadline exceeded` while a cold MCP preload of `hermes-tools` runs past about 11.5 seconds. The plugin records that as a warning only. The session continues, the text is not treated as quota or billing, and no CLI flag changes `agy`'s deadline. Tool calls succeed normally once the child is warm.

## License

MIT. Copyright (c) 2026 Alex Derzhi. See [LICENSE](LICENSE).

Adapted error-phrase and process-group reaping helpers come from `antigravity-subscription-directsdk` (Copyright (c) 2026 soyelmismo, MIT).

Adapted `project_sync` SQLite lookup patterns come from Hermes Agent ([NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent), MIT).

## Rollback

Disable `hermes-agy`, or stop selecting `agy_acp_delegated`. Unload reaps each process group and releases each acquired listener once. There is no `state.db` migration to undo. A saved binding may remain. It holds no bootstrap and no socket path. The ACP session id inside it is still a bearer handle for `agy`'s store, so treat a restored profile as sensitive even after uninstall.
