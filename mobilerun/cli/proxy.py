"""Explicit Connect proxy commands; credentials are never printed."""

import json
import sys
from collections.abc import Awaitable
from contextlib import redirect_stdout

import click
from mobilerun_core import AsyncDevice, ConnectProxyRef, ProxyAlreadyConfigured

from mobilerun.cli.base import menu, render
from mobilerun.cli.base.billing import billing_option, invoke_with_billing
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.choices import proxies
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.prompts import SelectChoice, confirm_prompt_async
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import choose_value_async
from mobilerun.core.proxy import (
    get_connect_proxy,
    list_connect_proxies,
    purchase_connect_proxy,
    release_connect_proxy,
)
from mobilerun.models.billing import Billing
from mobilerun.models.proxy import ProxyProduct, ProxyProductType


@click.group(cls=MenuGroup)
def proxy() -> None:
    """Manage Connect proxies."""


@proxy.command("release", help="Release a proxy; phones using this proxy lose it.")
@click.argument(
    "proxy_id", cls=PromptingArgument, choices=proxies, nargs=-1, required=True
)
@click.option("--yes", "-y", is_flag=True, help="Confirm without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@billing_option
@coro
async def proxy_release(
    proxy_id: tuple[str, ...], yes: bool, as_json: bool, billing: str
) -> None:
    async def release(item_id: str) -> str:
        await release_connect_proxy(item_id, billing=Billing(billing))
        return "released"

    await cleanup(
        proxy_id,
        action="Release",
        noun="proxy",
        billing=billing,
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
@billing_option
@device_command
async def proxy_bind(
    proxy_id: str | None, device: AsyncDevice, force: bool, billing: str, as_json: bool
) -> None:
    # Binding an existing ID never buys capacity under any billing mode.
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
    device_id = display_label(device.device_id)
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
@billing_option
@coro
async def proxy_list(billing: str, as_json: bool, included: bool) -> None:
    entries = [
        item
        async for item in list_connect_proxies(
            billing=Billing(billing), included_only=included
        )
    ]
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
            render.empty("proxies", "Create one: mobilerun proxy buy")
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
@billing_option
@click.pass_context
def proxy_included(ctx: click.Context, billing: str, as_json: bool) -> None:
    """Run the included-only list from the proxy menu or command line."""
    ctx.invoke(proxy_list, billing=billing, as_json=as_json, included=True)


@proxy.command("status", help="Show status for PROXY_ID, the proxy ID.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.argument("proxy_id", cls=PromptingArgument, choices=proxies)
@billing_option
@coro
async def proxy_status(proxy_id: str, billing: str, as_json: bool) -> None:
    result = await get_connect_proxy(proxy_id, billing=Billing(billing))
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


@proxy.command("buy", help="Buy a Connect proxy.")
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Confirm charges without prompting.")
@click.option(
    "--payment-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=600,
    help="Payment wait timeout in seconds.",
)
@click.option("--country", required=True, help="Country code for the proxy.")
@click.option(
    "--type",
    "proxy_type",
    type=click.Choice(["residential", "dedicated_residential", "mobile"]),
    default="residential",
    help="Proxy network type. Use dedicated_residential for a fixed IP.",
)
@billing_option
@coro
async def proxy_buy(
    country: str,
    proxy_type: ProxyProductType,
    billing: str,
    yes: bool,
    payment_timeout: float,
    as_json: bool,
) -> None:
    if proxy_type not in ("residential", "dedicated_residential", "mobile"):
        raise click.BadParameter("Invalid proxy type", param_hint="--type")

    def purchase(mode: Billing) -> Awaitable[ProxyProduct]:
        return complete_checkout(
            purchase_connect_proxy(
                country,
                proxy_type=proxy_type,
                billing=mode,
                checkout="browser",
                payment_timeout=payment_timeout,
            )
        )

    result, _ = await invoke_with_billing(
        purchase, Billing(billing), yes=yes, confirm_paid="Buy Connect proxy"
    )
    if as_json:
        click.echo(
            json.dumps(
                {"id": result.ref.id, "status": result.status, "country": country}
            )
        )
    else:
        render.success(f"Bought proxy {result.ref.id} ({country})")
