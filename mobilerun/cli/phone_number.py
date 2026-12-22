"""Explicit communications commands; only these commands display codes."""

import asyncio
import json
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict

import click
from mobilerun_core import AsyncMobilerun
from mobilerun_core.errors.resources import ResourceBindError
from mobilerun_sdk import AuthenticationError, PermissionDeniedError
from mobilerun_sdk.types.number_create_params import NumberCreateParams
from rich.text import Text

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import (
    cloud_devices,
    country_label,
    numbers,
)
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument, is_interactive
from mobilerun.cli.base.prompts import (
    select_prompt_async as select_prompt,
)
from mobilerun.cli.base.run import coro
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.country import country_code
from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.clients.cloud.billing.numbers import included_available
from mobilerun.clients.cloud.billing.numbers import list_countries as _countries
from mobilerun.config.settings import RENTAL_PLANS, get_settings
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import RentalPlan
from mobilerun.models.cli import SelectChoice
from mobilerun.utils.checkout.presentation import browser_checkout
from mobilerun.utils.terminal import can_prompt


@click.group(cls=MenuGroup)
def number() -> None:
    """Manage cloud phone numbers."""


async def _included_counts(
    run: AsyncMobilerun, countries: list[str]
) -> list[int | None]:
    if not countries:
        return []
    semaphore = asyncio.Semaphore(
        get_settings().MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY
    )

    async def lookup(country: str) -> int | None:
        async with semaphore:
            return await included_available(run, country)

    results = await asyncio.gather(
        *(lookup(country) for country in countries), return_exceptions=True
    )
    for result in results:
        if isinstance(result, (AuthenticationError, PermissionDeniedError)):
            raise result
        if isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result
    failed = [
        country
        for country, result in zip(countries, results, strict=True)
        if isinstance(result, Exception)
    ]
    if failed:
        click.echo(
            f"Warning: included count unavailable for {', '.join(failed)}.", err=True
        )
    return [result if isinstance(result, int) else None for result in results]


@number.command("messages", help="List SMS message history.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.option("--json", "as_json", is_flag=True)
@coro
async def number_messages(number_id: str, as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        items = await (await run.phone_numbers.connect(number_id)).messages()
    entries = [asdict(item) for item in items]
    for entry in entries:
        entry["occurred_at"] = entry["occurred_at"].isoformat()
    if as_json:
        click.echo(json.dumps(entries, ensure_ascii=False))
    elif not entries:
        render.empty("messages")
    else:
        render.heading(len(entries), "message")
        render.table(
            [
                [
                    entry.get("peer_number")
                    or entry.get("detected_sender")
                    or entry.get("id"),
                    entry.get("body") or "",
                    render.secondary(entry.get("direction")),
                    render.status(entry.get("status")),
                    render.relative_time(entry.get("occurred_at")),
                ]
                for entry in entries
            ]
        )


@number.command("countries", help="List supported number countries.")
@click.option("--json", "as_json", is_flag=True)
@coro
async def number_countries(as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        entries = [item.model_dump(mode="json") for item in await _countries(run)]
    for entry in entries:
        entry["name"] = entry.get("name") or entry["country"]
    if as_json:
        click.echo(json.dumps(entries, ensure_ascii=False))
    elif not entries:
        render.empty("countries")
    else:
        render.heading(len(entries), "country")
        render.table(
            [
                [
                    entry["name"],
                    render.secondary(entry["country"]),
                    render.status("available" if entry["in_stock"] else "out of stock"),
                ]
                for entry in entries
            ]
        )


@paid(Billing("each SMS sent"))
@number.command("send", help="Send an SMS.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.argument("to")
@click.argument("text")
@coro
async def number_send(number_id: str, to: str, text: str, as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        await (await run.phone_numbers.connect(number_id)).send(to, text)
    if as_json:
        click.echo(json.dumps({"id": number_id, "status": "sent"}))
    else:
        render.success(f"Sent SMS from {number_id}")


@number.command("status", help="Show a number's lifecycle state and binding.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.option("--json", "as_json", is_flag=True)
@coro
async def number_status(number_id: str, as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        data = await run.phone_numbers.connect(number_id)
    entry = {
        "id": data.id,
        "status": data.state,
        "phone_number": data.phone_number,
        "device_id": data.device_id,
    }
    if as_json:
        click.echo(json.dumps(entry))
    else:
        render.table(
            [
                [
                    entry["phone_number"] or entry["id"],
                    render.status(entry["status"]),
                    render.secondary(f"device: {entry['device_id'] or 'none'}"),
                    render.secondary(entry["id"]) if entry["phone_number"] else "",
                ]
            ]
        )


@number.command("list", help="List cloud phone numbers.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def number_list(as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        items = [item async for item in run.phone_numbers.list()]
    entries = [
        {
            "id": item.id,
            "phone_number": item.phone_number,
            "country_code": item.country_code,
            "state": item.state,
        }
        for item in items
    ]
    if as_json:
        click.echo(json.dumps(entries, ensure_ascii=False))
    elif not entries:
        render.empty("phone numbers", "Create one: mobilerun number create")
    else:
        render.heading(len(entries), "phone number")
        render.table(
            [
                [
                    Text(str(entry["phone_number"] or entry["id"])),
                    render.secondary(entry["country_code"]),
                    render.status(entry["state"]),
                    render.secondary(entry["id"]) if entry["phone_number"] else "",
                ]
                for entry in entries
            ]
        )


@paid(Billing("a cloud phone number", plans=RENTAL_PLANS, checkout=True))
@number.command(
    "create",
    help="Create a cloud phone number. Use included quota first, then rent; included_only never rents.",
)
@click.option(
    "--country", type=country_code, default=None, help="Country code for the number."
)
@coro
async def number_create(
    country: str | None,
    payment_timeout: float,
    plan: RentalPlan | None,
    as_json: bool,
) -> None:
    # With --json the picker draws on stderr, so stdout carries only the result.
    if not country and (can_prompt(sys.stderr) if as_json else is_interactive()):
        # Show countries and included quota first: they decide whether this costs.
        async with AsyncMobilerun() as run:
            available = await _countries(run)
            in_stock = [item for item in available if item.in_stock]
            remaining = await _included_counts(run, [item.country for item in in_stock])
        choices = [
            SelectChoice(
                item.country,
                country_label(item.country, item.name)
                + " · "
                + (
                    "included count unavailable"
                    if count is None
                    else f"{count} included" + (" left" if count else "")
                ),
            )
            for item, count in zip(in_stock, remaining, strict=True)
        ]
        if not choices:
            raise click.ClickException(
                "No phone number countries are currently in stock."
            )
        with redirect_stdout(sys.stderr) if as_json else nullcontext():
            country = await select_prompt("Choose a number country", choices)
        if country is None:
            raise click.Abort()
    async with AsyncMobilerun() as run:
        fields: NumberCreateParams = {}
        if country is not None:
            fields["country"] = country.strip().upper()
        if plan is not None:
            fields["billing_preference"] = plan
        item = await complete_checkout(
            checkout(
                run,
                run.phone_numbers.create(**fields),
                on_checkout=browser_checkout,
                timeout=payment_timeout,
            )
        )
    entry = {"id": item.id, "status": item.state, "phone_number": item.phone_number}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        label = "Created number" if item.state == "active" else "Number"
        render.success(
            f"{label} {item.phone_number or item.id} ({item.id}; {item.state})"
        )


@number.command("included", help="Show remaining included numbers.")
@click.option(
    "--country", type=country_code, default=None, help="Country code for the number."
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def number_included(country: str | None, as_json: bool) -> None:
    if country is None:
        async with AsyncMobilerun() as run:
            countries = await _countries(run)
            counts = await _included_counts(run, [item.country for item in countries])
        entries = [
            {"country": item.country, "remaining": count}
            for item, count in zip(countries, counts, strict=True)
        ]
        if as_json:
            click.echo(json.dumps(entries, ensure_ascii=False))
        elif not entries:
            render.empty("countries")
        else:
            render.heading(len(entries), "country")
            render.table(
                [
                    [
                        item.name or item.country,
                        item.country,
                        "unavailable" if count is None else f"{count} remaining",
                    ]
                    for item, count in zip(countries, counts, strict=True)
                ]
            )
        return
    async with AsyncMobilerun() as run:
        remaining = await included_available(run, country)
    if as_json:
        click.echo(json.dumps({"country": country, "remaining": remaining}))
    else:
        render.kv([(f"Included numbers ({country})", f"{remaining} remaining")])


@number.command("release", help="Release phone number IDs.")
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@click.argument(
    "number_id",
    cls=PromptingArgument,
    choices=numbers,
    metavar="NUMBER...",
    nargs=-1,
    required=True,
)
@coro
async def number_release(number_id: tuple[str, ...], yes: bool, as_json: bool) -> None:
    async def release(item_id: str) -> str:
        async with AsyncMobilerun() as run:
            item = await run.phone_numbers.connect(item_id)
            return await item.release()

    await cleanup(
        number_id,
        action="Release",
        noun="number",
        yes=yes,
        as_json=as_json,
        operation=release,
    )


@number.command("bind", help="Bind NUMBER to cloud phone DEVICE.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.argument(
    "device_id", cls=PromptingArgument, choices=cloud_devices, metavar="DEVICE"
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@coro
async def number_bind(number_id: str, device_id: str, as_json: bool, yes: bool) -> None:
    await confirm_device_action("bind phone number")
    async with AsyncMobilerun() as run:
        try:
            await (await run.phone_numbers.connect(number_id)).attach_to_cloud_phone(
                device_id
            )
        except ResourceBindError as exc:
            raise click.ClickException(str(exc)) from None
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": number_id,
                    "status": "bound",
                    "number_id": number_id,
                    "device_id": device_id,
                }
            )
        )
    else:
        render.success(f"Bound number {number_id} to device {device_id}")


@number.command("unbind", help="Unbind numbers from their cloud phones.")
@click.argument(
    "number_id",
    cls=PromptingArgument,
    choices=numbers,
    metavar="NUMBER...",
    nargs=-1,
    required=True,
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@coro
async def number_unbind(number_id: tuple[str, ...], as_json: bool, yes: bool) -> None:
    async def detach(item_id: str) -> str:
        async with AsyncMobilerun() as run:
            if not await (await run.phone_numbers.connect(item_id)).detach():
                raise click.ClickException(
                    f"Number {item_id} is not bound to a device."
                )
        return "unbound"

    await cleanup(
        number_id,
        action="Unbind",
        noun="number",
        yes=yes,
        as_json=as_json,
        operation=detach,
    )


@number.command("code", help="Wait for an SMS code from NUMBER, the phone number ID.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.option("--sender", help="Filter by sender.")
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=60,
    help="Maximum wait in seconds.",
)
@coro
async def number_sms(number_id: str, sender: str | None, timeout: float) -> None:
    click.echo(f"Waiting for SMS on {number_id} ({timeout:g}s)…", err=True)
    try:
        async with AsyncMobilerun() as run:
            code = await (await run.phone_numbers.connect(number_id)).wait_for_code(
                sender=sender, timeout=timeout
            )
    except (TimeoutError, ToolInvocationError):
        raise click.ClickException(
            "Could not read an SMS verification code. Check the number and sender, or use a longer --timeout."
        ) from None
    click.echo(code)
