"""Rent a phone number and wait for an SMS code.

The number may cost money; --bind also creates a temporary cloud phone.
Use --number-id to read an existing number without releasing it. Run:
python -m tests.demos.phone_demo [--country US | --number-id ID] [--bind] [--yes]
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun_core import ConnectProxyRef  # noqa: E402

from mobilerun.cli.devices.base.selection import open_client  # noqa: E402
from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.billing_policy import BillingPolicy  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.phone_number import CloudPhoneNumber  # noqa: E402
from mobilerun.core.proxy import CloudRotatingProxy  # noqa: E402
from mobilerun.errors import PaymentRequired, PurchaseInProgress  # noqa: E402
from tests.demos.demo_billing import (  # noqa: E402
    add_billing,
    billing_value,
    confirmation,
    temporary_phone_plan,
)
from tests.support.demo_cli import add_mode, run_live  # noqa: E402


async def select_phone_proxy() -> ConnectProxyRef:
    """Use existing residential capacity; never purchase a proxy implicitly."""
    country = get_settings().MOBILERUN_CLOUD_PROXY_COUNTRY
    proxy = await CloudRotatingProxy.select(country)
    return proxy.as_device_proxy()


async def receive_code(number: CloudPhoneNumber, timeout: float) -> None:
    print(f"Send an SMS with a code to {number.phone_number} …")
    code = await number.wait_for_code(timeout=timeout)
    print(f"Received code: {code}")


async def main(args: argparse.Namespace) -> None:
    billing = billing_value(getattr(args, "billing", None))
    plan = getattr(args, "phone_plan", getattr(args, "plan", None))
    number_plan = getattr(args, "number_plan", None)
    number_id = args.number_id
    if number_id == "":
        raise ValueError("--number-id must not be empty")
    phone_plan = temporary_phone_plan(billing, plan) if args.bind else None
    number_choice = "existing" if number_id else number_plan or "auto"
    phone_choice = f"; phone plan: {phone_plan}" if phone_plan else ""
    print(f"Billing: {billing.value}; number plan: {number_choice}{phone_choice}")
    if (phone_plan or not number_id) and not args.yes:
        try:
            answer = input(confirmation(billing))
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return
    # Resolve capacity before renting a number so a missing proxy cannot cause a charge.
    proxy = await select_phone_proxy() if phone_plan else None
    try:
        if number_id:
            number = await CloudPhoneNumber(number_id=number_id, billing=billing)
        else:
            number = await CloudPhoneNumber(
                country=args.country or "US",
                billing=billing,
                **({"plan": number_plan} if number_plan is not None else {}),
                checkout="print",
                keep=args.keep,
            )
    except (PaymentRequired, PurchaseInProgress) as exc:
        print(str(exc))
        if exc.checkout:
            print(f"Checkout: {exc.checkout.url}")
        return
    try:
        # Creation can return before the actual phone number is provisioned.
        await number.wait_ready()
        if not number.phone_number:
            raise RuntimeError("The active number has no phone number")
        if phone_plan is not None and proxy is not None:
            async with open_client(
                hitl_gate=cli_hitl_gate(yes=True), cloud=True
            ) as run:
                phone = await run.create_cloud(
                    plan=BillingPolicy.cloud_phone_plan(phone_plan, billing=billing),
                    proxy=proxy,
                )
                await number.attach(phone)
                try:
                    print(
                        f"Attached number {number.id} to cloud phone {phone.device_id}."
                    )
                    await receive_code(number, args.timeout)
                finally:
                    await number.detach()
        else:
            await receive_code(number, args.timeout)
    finally:
        await number.close()
        if number_id or number.resumed_existing:
            print(f"Preserved existing number {number.id}; it may keep costing.")
        elif args.keep:
            print(f"Kept number {number.id}; it may keep costing.")
        else:
            print(f"Released number {number.id}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--country", help="Country code (default: US)")
    selection.add_argument(
        "--number-id", help="Use an existing number without releasing it"
    )
    parser.add_argument("--yes", action="store_true", help="Approve paid resources")
    parser.add_argument(
        "--keep", action="store_true", help="Keep the number after the demo"
    )
    parser.add_argument(
        "--bind",
        action="store_true",
        help="Create a temporary cloud phone and attach the number",
    )
    parser.add_argument(
        "--timeout", type=float, default=180, help="Code wait timeout in seconds"
    )
    add_billing(parser)
    parser.add_argument(
        "--phone-plan",
        "--plan",
        choices=("auto", "minute", "subscription"),
        help="Cloud phone plan (requires --bind; temporary phones require minute)",
    )
    parser.add_argument(
        "--number-plan",
        choices=("auto", "included", "rent"),
        help="Number plan (default: auto)",
    )
    args = parser.parse_args()
    try:
        if args.number_id and args.number_plan:
            parser.error("--number-plan is only for renting a new number")
        if args.bind:
            temporary_phone_plan(billing_value(args.billing), args.phone_plan)
        elif args.phone_plan:
            parser.error("--phone-plan requires --bind")
    except ValueError as exc:
        parser.error(str(exc))
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        sys.exit(run_live(main(args)))
    print("Offline preview: rent or reuse a number and wait for an SMS code.")
