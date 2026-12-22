# mobilerun/

The framework adds local providers, prompt-ready screens and a CLI to the async API in [mobilerun-core](https://github.com/droidrun/mobilerun-core). Use `mobilerun_core.AsyncMobilerun` to open an `AsyncDevice` and access resources through `run.*` namespaces.

`mobilerun agent`, the operator plugin API and the resource tool adapter live in `mobilerun-agents`.

## Package map

| Folder | Purpose |
| --- | --- |
| [core/](core/README.md) | Local providers and screen views. |
| [core/screen/](core/screen/) | Prompt view over native observations. |
| [clients/](clients/) | Account service adapters; device access uses `mobilerun_core`. |
| [models/](models/) · [config/](config/) · [utils/](utils/) · [errors/](errors/) · [logs/](logs/) | Shared values, settings, helpers, errors and logging. |
| [diagnostics/](diagnostics/) · [assets/](assets/) | Doctor output and bundled assets. |
| [cli/](cli/) | Framework commands and shared CLI helpers. |
| [mcp/](mcp/) · [skills/](skills/) | MCP setup and coding-agent skills. |
| [telemetry/](telemetry/) | Shared anonymous event plumbing; `DO_NOT_TRACK=1` disables capture. |
| [addons/](addons/) | Discover installed add-ons. |
| `__main__.py`, `version.py` | Module CLI entry point and package/plugin version. |
| `mobilerun-agents` (separate package) | Local and hosted agent operators, resource tools, task history and agent commands. |

## Dependency direction

Arrows point from an importer to its dependencies.

```text
mobilerun-agents             → framework core contracts
framework features and CLI   → core/, clients/, shared packages
framework core/              → clients/, shared packages
framework device access      → mobilerun_core public async API
framework account resources  → mobilerun_core public namespaces
```

Use only the public `mobilerun_core` API for device access. The [architecture tests](../tests/unit/architecture/test_layers.py) reject private core imports, direct ADB imports and imports from the retired framework device and state packages. Clients do not import framework core or the root package. Shared packages do not import features. Features do not import one another or the agent add-on. The root CLI loads feature commands via `mobilerun.cli` entry points; features can use `cli/base/` and `cli/devices/base/`.

## Quick example

Project the native state of a connected device into a prompt view. No LLM is called.

```python
from mobilerun_core import AsyncMobilerun

from mobilerun.core.screen import ScreenProvider

async def show_screen(serial: str):
    async with AsyncMobilerun() as run:
        phone = await run.connect(serial, backend="local-android-adb")
        snapshot = await ScreenProvider(phone).observe()
        print(snapshot.formatted_text)
```

Use `await device.wait(seconds)` for pauses in device action flows. Use the [root examples](../README.md#examples) for cloud creation, or the [topic map](core/README.md#topic-map) to find a framework API.
