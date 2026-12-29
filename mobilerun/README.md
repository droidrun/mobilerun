# mobilerun/

The framework adds operators, extensions, prompt-ready screens, recording, macros and a CLI
to the async device API in [mobilerun-core](https://pypi.org/project/mobilerun-core/).
Use `LocalDevices().get(serial)` or `Devices(client=sdk).get(id)` to open a `Device`.
Pass that handle to the framework code that needs it.

See [cloud extension connections](core/extensions/README.md#cloud-connections) to
share a caller-owned `mobilerun_core.domains.cloud.CloudClient` client.

## Package map

| Folder | Purpose |
| --- | --- |
| [core/](core/README.md) | Framework contracts and account resources; import each contract from its own core package. |
| [core/operator/](core/operator/) | [Local Tasks](core/operator/README.md#start-a-local-task), operator plugins and hosted task operator. |
| [core/extensions/](core/extensions/) | Standalone extensions and typed tool declarations. |
| [core/screen/](core/screen/) | Prompt view over native observations. |
| [core/runs/](core/runs/) | Hook-based recording and run artifacts. |
| [clients/](clients/) | Account service adapters; device access uses `mobilerun_core`. |
| [models/](models/) · [config/](config/) · [utils/](utils/) · [errors/](errors/) · [logs/](logs/) | Shared values, settings, helpers, errors and logging. |
| [diagnostics/](diagnostics/) · [assets/](assets/) | Doctor output and bundled assets. |
| [cli/](cli/) | Framework commands and shared CLI helpers. |
| [macro/](macro/) | Build and replay schema-3 macros. |
| [mcp/](mcp/) · [skills/](skills/) | MCP setup and coding-agent skills. |
| [telemetry/](telemetry/) | Shared event capture and daily reporting after a CLI device command succeeds. Set `DO_NOT_TRACK=1` to opt out. |
| [addons/](addons/) | Discover installed add-ons. |
| `__main__.py`, `version.py` | Module CLI entry point and package/plugin version. |
| `mobilerun-agents` (separate package) | Default LLM operator, integrations and setup commands. The Framework owns `agent run`. |

## Dependency direction

Arrows point from an importer to its dependencies.

```text
mobilerun-agents             → framework core contracts
framework features and CLI   → core/, clients/, shared packages
framework core/              → clients/, shared packages
framework device access      → mobilerun_core public async API
framework account services   → mobilerun SDK via cloud adapters
```

Use only the public `mobilerun_core` API for device access. The [architecture tests](../tests/unit/architecture/test_layers.py) reject private core imports, direct ADB imports and imports from the retired framework device and state packages. Clients do not import framework core or the root package. Shared packages do not import features. Features do not import one another or the agent add-on. The root CLI loads feature commands via `mobilerun.cli` entry points; features can use `cli/base/` and `cli/devices/base/`.

## Quick example

Project the native state of a connected device into a prompt view. No LLM is called.

```python
from mobilerun_core import LocalDevices

from mobilerun.core.screen import ScreenProvider

async def show_screen(serial: str):
    async with await LocalDevices().get(serial) as phone:
        snapshot = await ScreenProvider(phone).observe()
        print(snapshot.formatted_text)
```

Use `await device.wait(seconds)` for pauses that should be recorded and replayed. Use the [root examples](../README.md#easy-examples) for cloud creation, recording and macros, or the [topic map](core/README.md#topic-map) to find a framework API.
