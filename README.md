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

## Personal OAuth boundary

Sign-in is personal OAuth for one interactive operator on a local surface (`cli`, `tui`, `desktop`, `gui`, `acp`, or `local`). That credential is the operator's own `agy` login. It is not a shared service account.

These callers are refused, fail-closed, with no model call and no `agy` process:

- `cron`
- `subagent`
- `fork`
- one-shot queries, including `HERMES_SINGLE_QUERY_SESSION` and a gateway finite turn (`-q` / `-z`)
- non-local or remote session surfaces

Unattended and remote surfaces cannot complete an interactive personal login or an approval prompt. The plugin refuses them instead of running on a credential that belongs to the local operator. A live child is reaped before the refusal returns.

## Tokens and keychains

The plugin never reads, copies, or symlinks Antigravity OAuth tokens or macOS Keychains.

`agy acp` and `agy models` receive a copy of the parent environment with `HERMES_HOME`, `HERMES_DELEGATED_MCP_SOCKET`, and `HERMES_DELEGATED_MCP_BOOTSTRAP` removed. `HOME` remains the operator's real home directory. The parent environment is left unchanged. Bridge socket and bootstrap values are placed only on the `hermes-tools` child when the local listener is held. They are not written to the shell environment, the session binding, or info logs.

## Known `agy` 1.5.21 cold start

On `agy` 1.5.21, the first prompt can log `context deadline exceeded` while a cold MCP preload of `hermes-tools` runs past about 11.5 seconds. The plugin records that as a warning only. The session continues, the text is not treated as quota or billing, and no CLI flag changes `agy`'s deadline. Tool calls succeed normally once the child is warm.

## License

MIT. Copyright (c) 2026 Alex Derzhi. See [LICENSE](LICENSE).

Adapted error-phrase and process-group reaping helpers come from `antigravity-subscription-directsdk` (Copyright (c) 2026 soyelmismo, MIT).

Adapted `project_sync` SQLite lookup patterns come from Hermes Agent ([NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent), MIT).

## Rollback

Disable `hermes-agy`, or stop selecting `agy_acp_delegated`. Unload reaps each process group and releases each acquired listener once. There is no `state.db` migration to undo. A saved binding may remain. It holds no bootstrap and no socket path. The ACP session id inside it is still a bearer handle for `agy`'s store, so treat a restored profile as sensitive even after uninstall.
