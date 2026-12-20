"""Explicit communications commands; only these commands display codes."""

import asyncio
import json
import sys
from contextlib import nullcontext, redirect_stdout
from functools import partial

import click
from mobilerun_core.domains import CloudPhoneNumber
from mobilerun_core.domains.cloud import APIError
from rich.text import Text

from mobilerun.cli.base import render
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import (
    cloud_devices,
    country_label,
    numbers,
)
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument, is_interactive
from mobilerun.cli.base.prompts import (
    SelectChoice,
)
from mobilerun.cli.base.prompts import (
    select_prompt_async as select_prompt,
)
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import SMS_BILLING, confirm_paid_action, rental_billing
from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.numbers import (
    BILLING_PREFERENCES,
    NumberCreateOptions,
    Numbers,
)
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, cloud_client
from mobilerun.config.settings import get_settings
from mobilerun.core.phone_number import telephony
from mobilerun.core.phone_number.messages import wait_for_code
from mobilerun.errors import (
    CloudAuthenticationError,
    CloudPermissionDenied,
    ExtensionNotSupported,
)
from mobilerun.errors.base import MobilerunError
from mobilerun.errors.cloud import NumberAttachmentConflict, PurchaseInProgress
from mobilerun.models.checkout import AWAITING_PAYMENT, PaymentSnapshot
from mobilerun.utils.checkout import presentation
from mobilerun.utils.cloud.errors import resource_recovery
from mobilerun.utils.terminal import can_prompt


@click.group(cls=MenuGroup)
def number() -> None:
    """Manage cloud phone numbers."""


async def _included_remaining(
    country: str, *, client: AsyncMobilerun | None = None
) -> int:
    """Return a capacity snapshot, not a reservation."""
    data = (await Numbers(client=client).capacity(country.strip().upper())).data
    return 0 if data.status == "not_included" else data.remaining


async def _payment_state(number_id: str) -> PaymentSnapshot:
    data = (await Numbers().retrieve(number_id)).data
    return PaymentSnapshot(data.state, data.checkout_url)


async def _buy_number(
    country: str | None, plan: str | None, payment_timeout: float
) -> str:
    """Buy a number, wait through browser checkout, and return its ID."""
    numbers_api = Numbers()
    on_checkout = presentation.browser_checkout
    options: NumberCreateOptions = {}
    if country is not None:
        options["country"] = country.strip().upper()
    try:
        response = await numbers_api.create(
            billing_preference=plan,
            on_checkout=on_checkout,
            payment_timeout=payment_timeout,
            **options,
        )
    except PurchaseInProgress as exc:
        if exc.resource_id is None:
            raise
        number_id = exc.resource_id
        flow = PaymentFlow(
            "phone number", number_id, partial(_payment_state, number_id)
        )
        with resource_recovery("phone number", lambda: number_id):
            async with asyncio.timeout(payment_timeout):
                await flow.wait_for_payment(
                    PaymentSnapshot(
                        AWAITING_PAYMENT, exc.checkout.url if exc.checkout else None
                    ),
                    on_checkout=on_checkout,
                    resume=lambda timeout: flow.wait_until_active(timeout=timeout),
                    timeout=payment_timeout,
                )
        return number_id
    return response.data.number_id


async def _included_counts(countries: list[str]) -> list[int | None]:
    if not countries:
        return []
    semaphore = asyncio.Semaphore(
        get_settings().MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY
    )
    async with cloud_client() as client:

        async def lookup(country: str) -> int:
            async with semaphore:
                return await _included_remaining(country, client=client)

        results = await asyncio.gather(
            *(lookup(country) for country in countries), return_exceptions=True
        )
    for result in results:
        if isinstance(result, (CloudAuthenticationError, CloudPermissionDenied)):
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
    items = await Numbers().messages(number_id)
    entries = [item.model_dump(mode="json") for item in items]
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
    result = await Numbers().countries()
    entries = [item.model_dump(mode="json") for item in result.data.items]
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


@number.command("send", help="Send an SMS (may incur charges).")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.argument("to")
@click.argument("text")
@click.option(
    "--yes", "-y", is_flag=True, help="Confirm SMS charges without prompting."
)
@coro
async def number_send(number_id: str, to: str, text: str, yes: bool) -> None:
    await confirm_paid_action("Send SMS", yes=yes, billing=SMS_BILLING)
    await telephony.send(number_id, to, text)
    render.success(f"Sent SMS from {number_id}")


@number.command("status", help="Show a number's lifecycle state and binding.")
@click.argument("number_id", cls=PromptingArgument, choices=numbers, metavar="NUMBER")
@click.option("--json", "as_json", is_flag=True)
@coro
async def number_status(number_id: str, as_json: bool) -> None:
    data = (await Numbers().retrieve(number_id)).data
    entry = {
        "id": data.id,
        "status": data.state,
        "phone_number": data.phone_number,
        "device_id": data.device_binding.device_id if data.device_binding else None,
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
    items = await Numbers().list()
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


@number.command("create", help="Create a cloud phone number.")
@click.option("--json", "as_json", is_flag=True)
@click.option(
    "--plan",
    type=click.Choice(BILLING_PREFERENCES),
    default=None,
    help="included: included quota first, then rent; included_only: never rent; rent: always rent.",
)
@click.option("--yes", "-y", is_flag=True, help="Confirm charges without prompting.")
@click.option(
    "--payment-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=600,
    help="Payment wait timeout in seconds.",
)
@click.option("--country", default=None, help="Country code for the number.")
@coro
async def number_create(
    country: str | None,
    yes: bool,
    payment_timeout: float,
    plan: str | None,
    as_json: bool,
) -> None:
    # With --json the picker draws on stderr, so stdout carries only the result.
    if not country and (can_prompt(sys.stderr) if as_json else is_interactive()):
        # Show countries and included quota first: they decide whether this costs.
        available = await Numbers().countries()
        in_stock = [item for item in available.data.items if item.in_stock]
        remaining = await _included_counts([item.country for item in in_stock])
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
    await confirm_paid_action(
        "Rent a phone number" if plan == "rent" else "Create a phone number",
        yes=yes,
        billing=rental_billing(plan),
    )
    number_id = await complete_checkout(_buy_number(country, plan, payment_timeout))
    try:
        data = (await Numbers().retrieve(number_id)).data
    except Exception as exc:
        reason = str(exc) if isinstance(exc, MobilerunError) else type(exc).__name__
        click.echo(f"{number_id} created; details unavailable ({reason})", err=True)
        if as_json:
            click.echo(json.dumps({"id": number_id, "status": "unknown"}))
        else:
            render.success(f"Created number {number_id}")
        return
    entry = {"id": number_id, "status": data.state, "phone_number": data.phone_number}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        render.success(
            f"Created number {data.phone_number or number_id} ({number_id}; {data.state})"
        )


@number.command("included", help="Show remaining included numbers.")
@click.option("--country", default=None, help="Country code for the number.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def number_included(country: str | None, as_json: bool) -> None:
    if country is None:
        countries = (await Numbers().countries()).data.items
        counts = await _included_counts([item.country for item in countries])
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
    remaining = await _included_remaining(country)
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
        result = await Numbers().delete(item_id)
        return result.data.state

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
@coro
async def number_bind(number_id: str, device_id: str, as_json: bool) -> None:
    async with cloud_client() as client:
        try:
            await telephony.attach(number_id, device_id, client=client)
        except (ExtensionNotSupported, NumberAttachmentConflict) as exc:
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
        async with cloud_client() as client:
            if not await telephony.detach(item_id, client=client):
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
        async with cloud_client() as client:
            code = await wait_for_code(
                CloudPhoneNumber(client, number_id), sender=sender, timeout=timeout
            )
    except (TimeoutError, APIError):
        raise click.ClickException(
            "Could not read an SMS verification code. Check the number and sender, or use a longer --timeout."
        ) from None
    click.echo(code)
