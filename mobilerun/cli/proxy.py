"""Explicit Connect proxy commands; credentials are never printed."""

import json
import sys
from contextlib import nullcontext, redirect_stdout
from typing import cast, get_args

import click
from mobilerun_core import ConnectProxyRef, Device, ProxyAlreadyConfigured

from mobilerun.cli.base import menu, render
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import country_label, proxies
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.prompts import (
    SelectChoice,
    confirm_prompt_async,
    select_prompt_async,
)
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_paid_action
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import choose_value_async
from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.proxy.account import (
    get_connect_proxy,
    list_connect_proxies,
    release_connect_proxy,
)
from mobilerun.models.proxy import ProxyProductType
from mobilerun.utils.terminal import can_prompt

_PROXY_TYPES = get_args(ProxyProductType)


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
    async def release(item_id: str) -> str:
        await release_connect_proxy(item_id)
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
    proxy_id: str | None, device: Device, force: bool, as_json: bool, approve: Approve
) -> None:
    # Binding an existing ID never buys capacity.
    choices = []
    if proxy_id is None and menu.is_interactive():
        try:
            entries = [item async for item in list_connect_proxies()]
        except Exception:
            click.echo("Could not load proxies; enter a proxy ID manually.", err=True)
        else:
            entries.sort(key=lambda item: item.status != "active")
            choices = [
                SelectChoice(
                    item.ref.id, item.ref.id, f"{item.country} · {item.status}"
                )
                for item in entries
            ]
    proxy_id = await choose_value_async(proxy_id, "proxy ID", choices)
    ref = ConnectProxyRef(proxy_id)
    device_id = display_label(device.id)
    click.echo(f"Binding proxy {proxy_id} to {device_id}…", err=True)
    await approve("device.set_proxy", {})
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
    entries = [item async for item in list_connect_proxies(included_only=included)]
    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "id": item.ref.id,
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
                    render.secondary(item.ref.id),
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
@click.option("--type", "proxy_type", type=click.Choice(_PROXY_TYPES))
@click.option("--json", "as_json", is_flag=True)
@coro
async def proxy_countries(proxy_type: ProxyProductType | None, as_json: bool) -> None:
    items = await Proxies().countries(proxy_type)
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
    result = await get_connect_proxy(proxy_id)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": result.ref.id,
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
                render.secondary(getattr(result, "type", None)),
            ]
        ]
    )


@proxy.command(
    "create",
    help="Create a Connect proxy; residential traffic uses included allowance first, then prepaid balance and permitted overage. Dedicated proxies are subscriptions.",
)
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Confirm charges without prompting.")
@click.option(
    "--payment-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=600,
    help="Payment wait timeout in seconds.",
)
@click.option("--country", default=None, help="Country code for the proxy.")
@click.option(
    "--type",
    "proxy_type",
    type=click.Choice(_PROXY_TYPES),
    default=None,
    help="Proxy network type. Use dedicated_residential for a fixed IP.",
)
@coro
async def proxy_create(
    country: str | None,
    proxy_type: ProxyProductType | None,
    yes: bool,
    payment_timeout: float,
    as_json: bool,
) -> None:
    interactive = can_prompt(sys.stderr) if as_json else menu.is_interactive()
    if not country and not interactive:
        raise click.UsageError("Missing option '--country'.")
    with redirect_stdout(sys.stderr) if as_json else nullcontext():
        if proxy_type is None and interactive:
            selected = await select_prompt_async(
                "Choose a proxy type",
                [SelectChoice(t, t) for t in _PROXY_TYPES],
                default="residential",
            )
            if selected is None:
                raise click.Abort()
            proxy_type = cast(ProxyProductType, selected)
        proxy_type = proxy_type or "residential"
        if not country:
            countries = await Proxies().countries(proxy_type)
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
    await confirm_paid_action(
        "Create a Connect proxy",
        yes=yes,
        billing="If payment is needed, a payment link opens before the proxy is active.",
    )
    result = await complete_checkout(
        Proxies().buy(
            country.strip().lower(),
            type=proxy_type,
            checkout="browser",
            payment_timeout=payment_timeout,
        )
    )
    if as_json:
        click.echo(
            json.dumps({"id": result.id, "status": result.status, "country": country})
        )
    else:
        render.success(f"Bought proxy {result.id} ({country})")
