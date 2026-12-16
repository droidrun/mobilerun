# MCP

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/mcp/README.md)

Install the public Mobilerun MCP server into a coding agent:

```sh
mobilerun mcp install --agent claude-code --project
mobilerun mcp install --agent codex --api-key
mobilerun mcp list
mobilerun mcp uninstall --agent codex
```

## Client setup

See [client installation commands](../../README.md#mcp-server-for-android-and-ios).
Add `--project` for project-only installation. The hosted server uses
[Mobilerun Cloud](https://cloud.mobilerun.ai): phone and AI usage uses included
credits first, then prepaid credits and permitted paid overage.

OAuth is the default. After installing, follow the printed agent-specific sign-in step; for example, Codex uses `codex mcp login mobilerun`. For API-key authentication, set `MOBILERUN_API_KEY` in the agent's environment; only its reference is saved. Claude Code user scope supports OAuth only. Use `--force` to replace an existing different Mobilerun entry. Codex project configuration also requires project trust.

`MOBILERUN_MCP_URL` overrides the server URL (an empty value uses the default).
`MOBILERUN_MCP_SERVER_NAME` overrides the server key and sign-in hint name.
Settings are read from the environment on each operation; use the same server
name when checking or removing an existing installation.

| File | Purpose |
| --- | --- |
| `installer.py` | Resolve agent paths and install, remove and inspect the server. |
| `settings.py` | Environment-backed MCP URL and server name. |
| `utils.py` | Read and atomically write files, preserving JSONC comments and formatting. |
| `cli/` | MCP commands. |

Agent MCP format defaults and OAuth instructions live in `settings.py`. The shared `MOBILERUN_AGENTS` JSON registry can replace these using each agent’s `mcp_format` object; the replacement registry must supply a format for every MCP-enabled agent.
