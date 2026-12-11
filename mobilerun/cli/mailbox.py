"""Cloud mailbox commands."""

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
from mobilerun.core.extensions import ToolInvocationError
from mobilerun.core.mailbox import CloudMailbox as Mailbox
from mobilerun.errors.base import MobilerunError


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
    items = await Mailbox(mailbox_id).messages()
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
    item = await complete_checkout(
        Mailbox(
            billing_preference=plan,
            keep=True,
            checkout="browser",
            payment_timeout=payment_timeout,
        )
    )
    try:
        data = (await Mailboxes().retrieve(item.id)).data
    except Exception as exc:
        reason = str(exc) if isinstance(exc, MobilerunError) else type(exc).__name__
        click.echo(f"{item.id} created; details unavailable ({reason})", err=True)
        if as_json:
            click.echo(json.dumps({"id": item.id, "status": "unknown"}))
        else:
            render.success(f"Created mailbox {item.id}")
        return
    entry = {"id": item.id, "status": data.status, "address": data.address}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        render.success(
            f"Created mailbox {data.address or item.id} ({item.id}; {data.status})"
        )


@mailbox.command("included", help="Show remaining included mailboxes.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def mailbox_included(as_json: bool) -> None:
    remaining = await Mailbox.included_available()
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
        result = await Mailbox(item_id).release()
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
        code = await Mailbox(mailbox_id).wait_for_code(sender=sender, timeout=timeout)
    except (TimeoutError, ToolInvocationError):
        raise click.ClickException(
            "Could not read an email verification code. Check the mailbox and sender, or use a longer --timeout."
        ) from None
    click.echo(code)
