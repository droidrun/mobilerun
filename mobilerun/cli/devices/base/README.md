# Device CLI base

Decorate async Click handlers directly. `@device_command` injects a connected
`AsyncDevice` as `device`. It resolves `[DEVICE]` or `--device/-d`, then
`ANDROID_SERIAL`, then the saved default. Without a target, it offers a picker
in a terminal and otherwise asks for `--device`. Core owns the connection and
closes it after the command; it does not stop or delete the phone.
The picker writes to stderr so JSON output stays clean on stdout.

```python
import click
from mobilerun_core import AsyncDevice
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.prompts.pickers import choose_app

@click.command()
@click.argument("package", required=False)
@device_command
async def start(package: str | None, device: AsyncDevice) -> None:
    await device.start_app(await choose_app(device, package))
```

For operands that should prompt **after** device selection, set `required=False`
in Click and use an async prompt helper in the handler. Use
`display_label(device.device_id)` for terminal output to hide URL paths and
credentials. Device-kind flags are `-a/-i/-c/-v`; `--base-url` sets the cloud API
URL. Android ADB transport preferences come from config when Android is selected
explicitly or from the picker.

Use `mobilerun device set-default --config other.yaml` to save a default in an
existing alternate config, and `mobilerun device unset-default --config other.yaml`
to clear that file's default.

`@cloud_command` injects a `CloudDeviceHandle` as `device`, without connecting
to the phone. `@run_command` injects only `run: AsyncMobilerun` for commands that
use `run.local` or need to resolve their own inputs. All three decorators supply
`--yes/-y`. Commands that change a device call `confirm_device_action` before the
core call: it asks in a terminal and refuses non-interactively without `--yes`.

| File | Role |
| --- | --- |
| `device.py` | Click decorators that inject core handles |
| `selection.py` | Own a core client for one command |
| [commands/](commands/README.md) | Click command classes for argument parsing and preflight |

See [device CLI utilities](../../utils/README.md) for target routing, prompts, and labels.
