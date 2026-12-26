"""Cloud mailbox commands."""

import asyncio
import json

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import mailboxes
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_paid_action, rental_billing
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.resources.numbers import BILLING_PREFERENCES
from mobilerun.errors import CloudResourceNotFound
from mobilerun.errors.base import MobilerunError
from mobilerun.models.checkout import AWAITING_PAYMENT_STATUSES
from mobilerun.utils.cloud.errors import resource_recovery

READY_TIMEOUT = 60
READY_POLL_SECONDS = 1
PENDING_STATUSES = {*AWAITING_PAYMENT_STATUSES, "provisioning"}
LIVE_STATUSES = {*PENDING_STATUSES, "active"}


async def _wait_until_ready(mailbox_id: str) -> None:
    """Wait for an active mailbox with an address; a timed-out one stays intact."""
    try:
        async with asyncio.timeout(READY_TIMEOUT):
            while True:
                data = (await Mailboxes().retrieve(mailbox_id)).data
                if data.status == "active" and data.address:
                    return
                if data.status not in LIVE_STATUSES:
                    raise RuntimeError(
                        f"Mailbox {mailbox_id} cannot become ready (status: {data.status})"
                    )
                await asyncio.sleep(READY_POLL_SECONDS)
    except TimeoutError:
        raise TimeoutError(
            f"Timed out waiting for mailbox {mailbox_id} to become active with an address; check or release it in the dashboard."
        ) from None


async def _buy_mailbox(plan: str | None, payment_timeout: float) -> str:
    """Create a mailbox, wait through browser checkout and readiness, return its ID."""
    created = await Mailboxes().create(
        billing_preference=plan, checkout="browser", payment_timeout=payment_timeout
    )
    with resource_recovery("mailbox", lambda: created.data.id):
        await _wait_until_ready(created.data.id)
    return created.data.id


async def _included_remaining() -> int | None:
    """Return a capacity snapshot (None if unlimited), not a reservation."""
    data = (await Mailboxes().capacity()).data
    return 0 if data.status == "not_included" else data.remaining


@click.group(cls=MenuGroup)
def mailbox() -> None:
    """Manage cloud email mailboxes."""


@mailbox.command("messages", help="List email message history.")
@click.argument(
    "mailbox_id", cls=PromptingArgument, choices=mailboxes, metavar="MAILBOX"
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def mailbox_messages(mailbox_id: str, as_json: bool) -> None:
    items = await Mailboxes().messages(mailbox_id)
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
                    entry["received_at"],
                    entry.get("from_address") or "",
                    entry.get("subject") or "",
                    "OTP available" if entry.get("has_otp") else "",
                    (entry.get("preview") or "")[:100],
                ]
                for entry in entries
            ]
        )


@mailbox.command("status", help="Show a mailbox's lifecycle state.")
@click.argument(
    "mailbox_id", cls=PromptingArgument, choices=mailboxes, metavar="MAILBOX"
)
@click.option("--json", "as_json", is_flag=True)
@coro
async def mailbox_status(mailbox_id: str, as_json: bool) -> None:
    data = (await Mailboxes().retrieve(mailbox_id)).data
    entry = {"id": data.id, "status": data.status, "address": data.address}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        render.table(
            [
                [
                    entry["address"] or entry["id"],
                    render.status(entry["status"]),
                    render.secondary(entry["id"]) if entry["address"] else "",
                ]
            ]
        )


@mailbox.command("list", help="List cloud mailboxes.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def mailbox_list(as_json: bool) -> None:
    items = await Mailboxes().list()
    entries = [
        {"id": item.id, "address": item.address, "status": item.status}
        for item in items
    ]
    if as_json:
        click.echo(json.dumps(entries, ensure_ascii=False))
    elif not entries:
        render.empty("mailboxes", "Create one: mobilerun mailbox create")
    else:
        render.heading(len(entries), "mailbox")
        render.table(
            [
                [
                    str(entry["address"] or entry["id"]),
                    render.status(entry["status"]),
                    render.secondary(entry["id"]) if entry["address"] else "",
                ]
                for entry in entries
            ]
        )


@mailbox.command("create", help="Create a cloud mailbox.")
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
@coro
async def mailbox_create(
    yes: bool, payment_timeout: float, plan: str | None, as_json: bool
) -> None:
    await confirm_paid_action(
        "Rent a mailbox" if plan == "rent" else "Create a mailbox",
        yes=yes,
        billing=rental_billing(plan),
    )
    mailbox_id = await complete_checkout(_buy_mailbox(plan, payment_timeout))
    try:
        data = (await Mailboxes().retrieve(mailbox_id)).data
    except Exception as exc:
        reason = str(exc) if isinstance(exc, MobilerunError) else type(exc).__name__
        click.echo(f"{mailbox_id} created; details unavailable ({reason})", err=True)
        if as_json:
            click.echo(json.dumps({"id": mailbox_id, "status": "unknown"}))
        else:
            render.success(f"Created mailbox {mailbox_id}")
        return
    entry = {"id": mailbox_id, "status": data.status, "address": data.address}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        render.success(
            f"Created mailbox {data.address or mailbox_id} ({mailbox_id}; {data.status})"
        )


@mailbox.command("included", help="Show remaining included mailboxes.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def mailbox_included(as_json: bool) -> None:
    remaining = await _included_remaining()
    if as_json:
        click.echo(json.dumps({"remaining": remaining}))
    else:
        render.kv([("Included mailboxes", f"{remaining} remaining")])


@mailbox.command("release", help="Release mailbox IDs.")
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@click.argument(
    "mailbox_id",
    cls=PromptingArgument,
    choices=mailboxes,
    metavar="MAILBOX...",
    nargs=-1,
    required=True,
)
@coro
async def mailbox_release(
    mailbox_id: tuple[str, ...], yes: bool, as_json: bool
) -> None:
    async def release(item_id: str) -> str:
        result = await Mailboxes().delete(item_id)
        return result.data.status

    await cleanup(
        mailbox_id,
        action="Release",
        noun="mailbox",
        yes=yes,
        as_json=as_json,
        operation=release,
    )


@mailbox.command(
    "code", help="Wait for a verification code from MAILBOX, the mailbox ID."
)
@click.argument(
    "mailbox_id", cls=PromptingArgument, choices=mailboxes, metavar="MAILBOX"
)
@click.option("--sender", help="Filter by sender.")
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=60,
    help="Maximum wait in seconds.",
)
@coro
async def mailbox_code(mailbox_id: str, sender: str | None, timeout: float) -> None:
    click.echo(f"Waiting for email on {mailbox_id} ({timeout:g}s)…", err=True)
    try:
        code = await Mailboxes().wait_for_otp(mailbox_id, sender, timeout)
    except CloudResourceNotFound:
        raise click.ClickException(
            f"Mailbox {mailbox_id} not found. List yours with: mobilerun mailbox list"
        ) from None
    except TimeoutError:
        raise click.ClickException(
            "Could not read an email verification code. Check the mailbox and sender, or use a longer --timeout."
        ) from None
    click.echo(code)
