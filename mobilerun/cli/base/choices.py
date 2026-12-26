"""No-commerce choices for interactive command parameters."""

import asyncio

import click

from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.clients.cloud.resources.proxies import Proxies


def country_label(code: str, name: str | None) -> str:
    """Format the country name and API code consistently."""
    return f"{name} ({code})" if name else code


def mailboxes(ctx: click.Context) -> list[SelectChoice]:
    items = asyncio.run(Mailboxes(base_url=ctx.params.get("base_url")).list())
    items.sort(key=lambda item: getattr(item, "status", None) != "active")
    return [
        SelectChoice(
            str(item.id), str(item.address or item.id), getattr(item, "status", None)
        )
        for item in items
    ]


def numbers(ctx: click.Context) -> list[SelectChoice]:
    items = asyncio.run(Numbers(base_url=ctx.params.get("base_url")).list())
    items.sort(
        key=lambda item: getattr(item, "state", None)
        not in {"active", "cancel_scheduled"}
    )
    return [
        SelectChoice(
            str(item.id),
            str(item.phone_number or item.id),
            getattr(item, "state", None),
        )
        for item in items
    ]


def proxies(ctx: click.Context, *, usable_only: bool = False) -> list[SelectChoice]:
    async def fetch() -> list[SelectChoice]:
        resource = Proxies(base_url=ctx.params.get("base_url"))
        page = 1
        items = []
        while True:
            response = await resource.list(page=page, page_size=100)
            items.extend(response.items)
            if not response.pagination.has_next:
                if usable_only:
                    items = [
                        item
                        for item in items
                        if item.status in {"active", "cancelling"}
                    ]
                items.sort(key=lambda item: getattr(item, "status", None) != "active")
                return [
                    SelectChoice(
                        str(item.id),
                        str(item.id),
                        " · ".join(
                            str(value)
                            for value in (
                                item.country,
                                getattr(item, "status", None),
                                getattr(item, "type", None),
                            )
                            if value
                        ),
                    )
                    for item in items
                ]
            page += 1

    return asyncio.run(fetch())
