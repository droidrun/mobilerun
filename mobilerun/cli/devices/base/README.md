# Device CLI base

Decorate async Click handlers directly. `@device_command` injects a connected
`Device` as `device`. It resolves `[DEVICE]` or `--device/-d`, then
`ANDROID_SERIAL` when no non-Android type is selected, then the saved default. Without a target, it offers a picker
in a terminal and otherwise asks for `--device`. The command closes its handle on exit. The phone keeps running.

```python
import click
from mobilerun_core import Device
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.prompts.pickers import choose_app

@click.command()
@click.argument("package", required=False)
@device_command
async def start(package: str | None, device: Device) -> None:
    await device.start_app(await choose_app(device, package))
```

For operands that should prompt **after** device selection, set `required=False`
in Click and use an async prompt helper in the handler. Use
`display_label(device.id)` for terminal output to hide URL paths and
credentials. `@device_command` offers device-kind flags `-a/-i/-c/-v`;
`--base-url` sets the cloud API URL. Android ADB transport preferences come from
config whenever the selected backend is ADB.

Use `mobilerun device set-default --config other.yaml` to save a default in an
existing alternate config, and `mobilerun device unset-default --config other.yaml`
to clear that file's default.

`@cloud_command` supplies the SDK client and selected ID.
It never attaches to the phone. `@run_command` supplies `LocalSetup` and the
cloud base URL for discovery. `@device_command` and `@run_command` supply
the callback when the handler declares `approve`, as does `@cloud_command`. All three decorators supply
`--yes/-y`. Commands that call the callback prompt in the terminal and require
`--yes` in automation.

| File | Role |
| --- | --- |
| `device.py` | Click decorators that inject core handles |
| `selection.py` | Own an optional SDK client for one command |
| [commands/](commands/README.md) | Click command classes for argument parsing and preflight |

See [device CLI utilities](../utils/README.md) for target routing, prompts, and labels.
