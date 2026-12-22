"""Explicit Connect proxy commands; credentials are never printed."""

import json
import sys
from contextlib import nullcontext, redirect_stdout
from typing import cast

import click
from mobilerun_core import AsyncDevice, AsyncMobilerun, ProxyAlreadyConfigured
from mobilerun_core.models.proxy import ProxyProductType

from mobilerun.cli.base import menu, render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import country_label, proxies
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.prompts import (
    confirm_prompt_async,
    select_prompt_async,
)
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.country import country_code
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import choose_value_async
from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.clients.cloud.billing.proxies import list_proxies
from mobilerun.config.settings import PROXY_TYPES
from mobilerun.models.billing import Billing
from mobilerun.models.cli import SelectChoice
from mobilerun.utils.checkout.presentation import browser_checkout
from mobilerun.utils.terminal import can_prompt


@click.group(cls=MenuGroup)
def proxy() -> None:
    """Manage Connect proxies."""


@proxy.command("release", help="Release a proxy; phones using this proxy lose it.")
@click.argument(
    "proxy_id", cls=PromptingArgument, choices=proxies, nargs=-1, required=True
)
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def proxy_release(proxy_id: tuple[str, ...], yes: bool, as_json: bool) -> None:
    async with AsyncMobilerun() as run:

        async def release(item_id: str) -> str:
            await (await run.proxies.connect(item_id)).release()
            return "released"

        await cleanup(
            proxy_id,
            action="Release",
            noun="proxy",
            yes=yes,
            as_json=as_json,
            operation=release,
            warning=(
                "; phones using it lose it"
                if len(set(proxy_id)) == 1
                else "; phones using them lose them"
            ),
        )


class _BindCommand(click.Command):
    def invoke(self, ctx: click.Context) -> object:
        ctx.params["device_cloud"] = True
        return super().invoke(ctx)


@proxy.command(
    "bind", cls=_BindCommand, help="Bind an existing Connect proxy to a cloud phone."
)
@click.option("--json", "as_json", is_flag=True)
@click.argument("proxy_id", required=False)
@click.option(
    "--force", is_flag=True, help="Explicitly replace the phone's current proxy."
)
@device_command
async def proxy_bind(
    proxy_id: str | None,
    device: AsyncDevice,
    run: AsyncMobilerun,
    force: bool,
    as_json: bool,
) -> None:
    # Binding an existing ID never buys capacity.
    choices = []
    if proxy_id is None and menu.is_interactive():
        try:
            entries = [item async for item in run.proxies.list()]
        except Exception:
            click.echo("Could not load proxies; enter a proxy ID manually.", err=True)
        else:
            entries.sort(key=lambda item: item.status != "active")
            choices = [
                SelectChoice(item.id, item.id, f"{item.country} · {item.status}")
                for item in entries
            ]
    proxy_id = await choose_value_async(proxy_id, "proxy ID", choices)
    ref = await run.proxies.connect(proxy_id)
    device_id = display_label(device.device_id)
    await confirm_device_action("bind Connect proxy")
    click.echo(f"Binding proxy {proxy_id} to {device_id}…", err=True)
    try:
        await device.set_proxy(ref, replace=force)
    except ProxyAlreadyConfigured:
        if force or not menu.is_interactive():
            raise click.ClickException(
                "This phone already has an active proxy; use --force to replace it."
            ) from None
        with redirect_stdout(sys.stderr):
            replace = await confirm_prompt_async(
                f"{device_id} already has an active proxy. Replace it?",
                default=False,
            )
        if not replace:
            click.echo("Cancelled.", err=True)
            return
        await device.set_proxy(ref, replace=True)
    status = await device.proxy_status()
    state = "connected" if status.connected else "disconnected"
    if as_json:
        click.echo(
            json.dumps({"id": proxy_id, "status": state, "device_id": device_id})
        )
    elif status.connected:
        render.success(f"Bound proxy {proxy_id} to {device_id}")
    else:
        render.warn(f"Proxy {proxy_id} is disconnected on {device_id}")


@proxy.command("list", help="List Connect proxies.")
@click.option("--included", is_flag=True, help="Show only proxies billed as included.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def proxy_list(as_json: bool, included: bool) -> None:
    async with AsyncMobilerun() as run:
        entries = await list_proxies(run, included=included)
    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "id": item.id,
                        "country": item.country,
                        "status": item.status,
                        "type": item.type,
                    }
                    for item in entries
                ],
                ensure_ascii=False,
            )
        )
    elif not entries:
        if included:
            render.empty("included proxies")
        else:
            render.empty("proxies", "Create one: mobilerun proxy create")
    else:
        render.heading(len(entries), "proxy")
        render.table(
            [
                [
                    render.secondary(item.id),
                    render.secondary(item.country),
                    render.status(item.status),
                    render.secondary(item.type),
                    render.secondary((item.billing_mode or "").replace("_", " ")),
                ]
                for item in entries
            ]
        )


@proxy.command("included", help="List existing proxies billed as included.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.pass_context
def proxy_included(ctx: click.Context, as_json: bool) -> None:
    """Run the included-only list from the proxy menu or command line."""
    ctx.invoke(proxy_list, as_json=as_json, included=True)


@proxy.command("countries", help="List supported proxy countries.")
@click.option("--type", "proxy_type", type=click.Choice(PROXY_TYPES))
@click.option("--json", "as_json", is_flag=True)
@coro
async def proxy_countries(proxy_type: ProxyProductType | None, as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        items = await run.proxies.countries(proxy_type)
    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "country": item.code,
                        "name": item.name or item.code,
                        "types": item.proxy_types,
                    }
                    for item in items
                ],
                ensure_ascii=False,
            )
        )
    elif not items:
        render.empty("countries")
    else:
        render.heading(len(items), "country")
        render.table(
            [
                [
                    country_label(item.code, item.name),
                    render.secondary(", ".join(item.proxy_types)),
                ]
                for item in items
            ]
        )


@proxy.command("status", help="Show status for PROXY_ID, the proxy ID.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.argument("proxy_id", cls=PromptingArgument, choices=proxies)
@coro
async def proxy_status(proxy_id: str, as_json: bool) -> None:
    async with AsyncMobilerun() as run:
        result = await run.proxies.connect(proxy_id)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": result.id,
                    "country": result.country,
                    "status": result.status,
                    "type": result.type,
                }
            )
        )
        return
    render.table(
        [
            [
                render.secondary(proxy_id),
                render.secondary(result.country),
                render.status(result.status),
                render.secondary(result.type),
            ]
        ]
    )


@paid(
    Billing(
        "a dedicated Connect proxy rental", plans=("included", "rent"), checkout=True
    )
)
@proxy.command(
    "create",
    help="Reuse active included residential capacity or rent a dedicated proxy. "
    "Defaults to included for residential and rent for dedicated types.",
)
@click.option(
    "--country", type=country_code, default=None, help="Country code for the proxy."
)
@click.option(
    "--type",
    "proxy_type",
    type=click.Choice(PROXY_TYPES),
    default=None,
    help="Proxy network type. Use dedicated_residential for a fixed IP.",
)
@coro
async def proxy_create(
    country: str | None,
    proxy_type: ProxyProductType | None,
    plan: str | None,
    payment_timeout: float,
    as_json: bool,
) -> None:
    interactive = can_prompt(sys.stderr) if as_json else menu.is_interactive()
    if not country and not interactive:
        raise click.UsageError("Missing option '--country'.")
    with redirect_stdout(sys.stderr) if as_json else nullcontext():
        if proxy_type is None and interactive and plan is None:
            selected = await select_prompt_async(
                "Choose a proxy type",
                [SelectChoice(t, t) for t in PROXY_TYPES],
                default="residential",
            )
            if selected is None:
                raise click.Abort()
            proxy_type = cast(ProxyProductType, selected)
        proxy_type = proxy_type or (
            "dedicated_residential" if plan == "rent" else "residential"
        )
        plan = plan or ("included" if proxy_type == "residential" else "rent")
        if plan == "included" and proxy_type != "residential":
            raise click.UsageError("--plan included requires --type residential.")
        if plan == "rent" and proxy_type == "residential":
            raise click.UsageError("--plan rent requires a dedicated proxy type.")
        if not country:
            async with AsyncMobilerun() as run:
                countries = await run.proxies.countries(proxy_type)
            if not countries:
                raise click.ClickException(
                    "No countries are available for this proxy type."
                )
            country = await select_prompt_async(
                "Choose a proxy country",
                [
                    SelectChoice(item.code, country_label(item.code, item.name))
                    for item in countries
                ],
            )
            if country is None:
                raise click.Abort()
            country = country.strip().upper()
    async with AsyncMobilerun() as run:
        if plan == "included":
            normalized = country.lower()
            entries = await list_proxies(
                run, country=normalized, proxy_type="residential", included=True
            )
            selected_proxy = next(
                (item for item in entries if item.status == "active"),
                None,
            )
            if selected_proxy is None:
                raise click.ClickException(
                    "No active included residential Connect proxy found in the requested country."
                )
            result = await run.proxies.connect(selected_proxy.id)
        else:
            result = await complete_checkout(
                checkout(
                    run,
                    run.proxies.create(country=country.lower(), type=proxy_type),
                    on_checkout=browser_checkout,
                    timeout=payment_timeout,
                )
            )
    if as_json:
        click.echo(
            json.dumps({"id": result.id, "status": result.status, "country": country})
        )
    elif result.status != "active":
        render.success(f"Proxy {result.id} ({country}; {result.status})")
    else:
        verb = "Selected" if plan == "included" else "Bought"
        render.success(f"{verb} proxy {result.id} ({country})")
