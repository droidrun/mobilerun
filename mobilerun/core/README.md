# Framework core

This package holds local providers and prompt screens.
[mobilerun-core](https://github.com/droidrun/mobilerun-core) owns device
operations, resource contracts, cloud resources. Open them with
`AsyncMobilerun` and its `run.*` namespaces.

## Topic map

| Topic | Public API | Guide |
| --- | --- | --- |
| Credentials | `run.credentials`; local `EnvCredentials`, `FileCredentials`, `DictCredentials` | [credentials/](credentials/README.md) |
| Mailboxes | `run.mailboxes` | [mailbox/](mailbox/README.md) |
| Phone numbers | `run.phone_numbers` | [phone_number/](phone_number/README.md) |
| Proxies | `run.proxies` | [Python proxy examples](../../README.md#proxies) |
| Prompt screens | `ScreenProvider(device).observe()` | [screen/](screen/README.md) |
| Workspace | `run.workspace` manages account apps and files | [Cloud client guide](../clients/cloud/README.md#app-library) |
| Webhooks | `run.webhooks` | [webhooks/](webhooks/README.md) |

Core resource handles stay caller-owned. `mobilerun-agents` adapts borrowed handles into agent tools.
