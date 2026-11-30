"""Switch an existing cloud phone to another proxy, without creating a phone.

Run with ``python -m tests.demos.proxy_demo``. Selecting an existing proxy is
free. If ``--country`` needs to buy capacity, the switch is temporary: restore
the original proxy before releasing the new one.
"""

import argparse
import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun_core import (
    AsyncDevice,
    ConnectProxyRef,
    HitlDenied,
    ProxyOperationError,
)  # noqa: E402

from mobilerun.cli.devices.base.selection import open_client  # noqa: E402
from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.core.proxy import (  # noqa: E402
    CloudFixedProxy,
    CloudRotatingProxy,
    list_connect_proxies,
)
from mobilerun.models import Billing  # noqa: E402
from tests.demos.demo_billing import (
    add_billing,
    billing_value,
    confirmation,
)  # noqa: E402
from tests.support.demo_cli import add_mode, choose_cloud, run_live  # noqa: E402


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--name", help="Existing phone name")
    target.add_argument("--cloud-device", help="Existing cloud device ID")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--proxy-id", help="Existing active Connect proxy ID")
    selection.add_argument("--country", help="Country code; may incur charges")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Approve proxy changes and any country proxy charges",
    )
    add_billing(parser)
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    if not args.live:
        print("Offline preview: switch a borrowed phone to another Connect proxy.")
        return 0
    billing = billing_value(args.billing)
    if args.country and billing != Billing.PAID:
        print("Country proxy selection requires --billing paid.", file=sys.stderr)
        return 1
    print(f"Billing: {billing.value}")
    if args.country and not args.yes:
        try:
            answer = input(confirmation(billing))
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Cancelled; no proxy was changed.", file=sys.stderr)
            return 1

    async with open_client(
        cloud=True, hitl_gate=cli_hitl_gate(yes=args.yes or bool(args.country))
    ) as run:
        if args.name:
            phones = await run.list_cloud_devices()
            matches = [item for item in phones if item.name == args.name]
            if len(matches) != 1:
                names = ", ".join(str(item.name) for item in phones) or "(none)"
                print(
                    f"Phone {args.name!r} not found or not unique. Available: {names}",
                    file=sys.stderr,
                )
                return 1
            identifier = matches[0].device_id
        else:
            identifier = await choose_cloud(run, args.cloud_device)
        phone = await run.connect(identifier, backend="cloud")
        args.name = args.name or "Selected phone"
        try:
            return await switch_proxy(phone, args, billing)
        except (HitlDenied, ProxyOperationError) as exc:
            print(f"Proxy switch failed: {exc}", file=sys.stderr)
            return 1


async def switch_proxy(
    phone: AsyncDevice, args: argparse.Namespace, billing: Billing
) -> int:
    status = await phone.proxy_status()
    old = status.reference or "unknown"
    print(
        f"{args.name}: current proxy {old} ({'connected' if status.connected else 'disconnected'})"
    )
    items = [item async for item in list_connect_proxies(billing=Billing.NO_COMMERCE)]
    for item in items:
        print(f"  {item.ref.id}: {item.name} ({item.country}, {item.status})")
    if status.connected and status.reference is None:
        print("Cannot identify the current proxy; refusing to switch.", file=sys.stderr)
        return 1
    options = [
        item
        for item in items
        if item.status == "active" and item.ref.id != status.reference
    ]
    if args.country:
        options = [
            item
            for item in options
            if item.country.lower() == args.country.lower()
            and item.type == "residential"
        ]
    chosen = next(
        (item for item in options if not args.proxy_id or item.ref.id == args.proxy_id),
        None,
    )
    if chosen is not None:
        proxy = CloudFixedProxy(chosen.ref, device=phone)
        await proxy.apply(replace=True)
        new_status = await proxy.status()
        print(
            f"{args.name}: proxy {old} → {chosen.ref.id} ({chosen.country}, "
            f"{'connected' if new_status.connected else 'disconnected'})"
        )
        return 0
    if not args.country:
        print(
            "No active alternative proxy available for that selection.", file=sys.stderr
        )
        return 1
    if status.reference is None or not any(
        item.ref.id == status.reference and item.status == "active" for item in items
    ):
        print(
            "Cannot restore the previous proxy after a purchase; refusing to buy.",
            file=sys.stderr,
        )
        return 1

    previous = CloudFixedProxy(ConnectProxyRef(status.reference), device=phone)
    purchased = await CloudRotatingProxy.purchase(
        args.country, device=phone, billing=billing
    )
    try:
        await purchased.apply(replace=True)
        print(
            f"{args.name}: temporarily switched {old} → {purchased.id} ({args.country})."
        )
    finally:
        try:
            current = await phone.proxy_status()
            if current.reference == purchased.id:
                await previous.apply(replace=True)
                print(f"Restored proxy {old}.")
            elif current.reference is None:
                raise ProxyOperationError(
                    "Cannot confirm that the purchased proxy is detached"
                )
            await purchased.close()
            print(f"Released proxy {purchased.id}.")
        except (Exception, asyncio.CancelledError):
            print(
                f"Check phone routing and release purchased proxy {purchased.id} if unused.",
                file=sys.stderr,
            )
            raise
    return 0


if __name__ == "__main__":
    sys.exit(run_live(main()))
