"""No-commerce choices for interactive command parameters."""

import asyncio

import click
from mobilerun_core import AsyncMobilerun
from mobilerun_core.resources.mailbox import CloudMailbox
from mobilerun_core.resources.phone_number import CloudPhoneNumber

from mobilerun.cli.devices.base.selection import open_client
from mobilerun.models.cli import SelectChoice


def country_label(code: str, name: str | None) -> str:
    """Format the country name and API code consistently."""
    return f"{name} ({code})" if name else code


def cloud_devices(ctx: click.Context) -> list[SelectChoice]:
    async def fetch() -> list[SelectChoice]:
        async with open_client(base_url=ctx.params.get("base_url"), cloud=True) as run:
            return await cloud_device_choices(run)

    return asyncio.run(fetch())


async def cloud_device_choices(run: AsyncMobilerun) -> list[SelectChoice]:
    """Read and order cloud phone choices using a caller-owned core client."""
    items = await run.devices.list_cloud()
    return [
        SelectChoice(
            item.id,
            item.name or item.id,
            " · ".join(value for value in (item.state, item.country) if value),
        )
        for item in sorted(
            items,
            key=lambda item: (item.state or "").lower() not in {"running", "ready"},
        )
    ]


def mailboxes(ctx: click.Context) -> list[SelectChoice]:
    async def fetch() -> list[CloudMailbox]:
        async with open_client(base_url=ctx.params.get("base_url"), cloud=True) as run:
            return [item async for item in run.mailboxes.list()]

    items = asyncio.run(fetch())
    items.sort(key=lambda item: item.status != "active")
    return [
        SelectChoice(str(item.id), str(item.address or item.id), item.status)
        for item in items
    ]


def numbers(ctx: click.Context) -> list[SelectChoice]:
    async def fetch() -> list[CloudPhoneNumber]:
        async with open_client(base_url=ctx.params.get("base_url"), cloud=True) as run:
            return [item async for item in run.phone_numbers.list()]

    items = asyncio.run(fetch())
    items.sort(key=lambda item: item.state not in {"active", "cancel_scheduled"})
    return [
        SelectChoice(
            str(item.id),
            str(item.phone_number or item.id),
            item.state,
        )
        for item in items
    ]


def proxies(ctx: click.Context, *, usable_only: bool = False) -> list[SelectChoice]:
    async def fetch() -> list[SelectChoice]:
        async with open_client(base_url=ctx.params.get("base_url"), cloud=True) as run:
            items = [item async for item in run.proxies.list()]
            if usable_only:
                items = [
                    item for item in items if item.status in {"active", "cancelling"}
                ]
            items.sort(key=lambda item: item.status != "active")
            return [
                SelectChoice(
                    str(item.id),
                    str(item.id),
                    " · ".join(
                        str(value)
                        for value in (
                            item.country,
                            item.status,
                            item.type,
                        )
                        if value
                    ),
                )
                for item in items
            ]

    return asyncio.run(fetch())
