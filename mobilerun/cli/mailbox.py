"""Cloud mailbox commands."""

import json
from dataclasses import asdict

import click
from mobilerun_core import AsyncMobilerun

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import mailboxes
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.clients.cloud.billing.mailboxes import included_available
from mobilerun.config.settings import RENTAL_PLANS
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import RentalPlan
from mobilerun.utils.checkout.presentation import browser_checkout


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
    async with AsyncMobilerun() as run:
        item = await run.mailboxes.connect(mailbox_id)
        items = await item.messages()
        entries = [asdict(item) for item in items]
    if as_json:
        click.echo(json.dumps(entries, ensure_ascii=False, default=str))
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
    async with AsyncMobilerun() as run:
        data = await run.mailboxes.connect(mailbox_id)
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
    async with AsyncMobilerun() as run:
        entries = [
            {"id": item.id, "address": item.address, "status": item.status}
            async for item in run.mailboxes.list()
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


@paid(Billing("a cloud mailbox", plans=RENTAL_PLANS, checkout=True))
@mailbox.command(
    "create",
    help="Create a cloud mailbox. Use included quota first, then rent; included_only never rents.",
)
@coro
async def mailbox_create(
    payment_timeout: float, plan: RentalPlan | None, as_json: bool
) -> None:
    async with AsyncMobilerun() as run:
        item = await complete_checkout(
            checkout(
                run,
                run.mailboxes.create(**({"billing_preference": plan} if plan else {})),
                on_checkout=browser_checkout,
                timeout=payment_timeout,
            )
        )
    entry = {"id": item.id, "status": item.status, "address": item.address}
    if as_json:
        click.echo(json.dumps(entry))
    else:
        label = "Created mailbox" if item.status == "active" else "Mailbox"
        render.success(f"{label} {item.address or item.id} ({item.id}; {item.status})")


@mailbox.command("included", help="Show remaining included mailboxes.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def mailbox_included(as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        remaining = await included_available(run)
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
    async with AsyncMobilerun() as run:

        async def release(resource_id: str) -> str:
            item = await run.mailboxes.connect(resource_id)
            return await item.release()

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
        async with AsyncMobilerun() as run:
            item = await run.mailboxes.connect(mailbox_id)
            code = await item.wait_for_otp(sender=sender, timeout=timeout)
    except (TimeoutError, ToolInvocationError):
        raise click.ClickException(
            "Could not read an email verification code. Check the mailbox and sender, or use a longer --timeout."
        ) from None
    click.echo(code)
