import click

from mobilerun.cli.devices.utils.prompts.pickers import require_text


async def require_coordinate(value: int | None, label: str) -> int:
    """Read a missing coordinate after selecting the device."""
    if value is not None:
        return value
    return int(click.INT.convert(await require_text(None, label), None, None))
