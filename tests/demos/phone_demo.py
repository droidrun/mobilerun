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


from mobilerun_core import (  # noqa: E402
    ConnectProxyRef,  # noqa: E402
)
from mobilerun_core.domains import CloudPhoneNumber  # noqa: E402

from mobilerun.cli.devices.base.selection import open_client  # noqa: E402
from mobilerun.clients.cloud.resources.numbers import Numbers  # noqa: E402
from mobilerun.clients.cloud.transport.client import cloud_client  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.phone_number import cloud, wait_for_code  # noqa: E402
from mobilerun.core.proxy import select_rotating_proxy  # noqa: E402
from mobilerun.errors import PaymentRequired, PurchaseInProgress  # noqa: E402
from tests.support.demo_cli import add_mode, run_live  # noqa: E402
from tests.support.smoke_phone import open_smoke_phone  # noqa: E402


async def select_phone_proxy() -> ConnectProxyRef:
    """Use existing residential capacity; never purchase a proxy implicitly."""
    country = get_settings().MOBILERUN_CLOUD_PROXY_COUNTRY
    proxy = await select_rotating_proxy(country)
    return proxy


async def rent_number(country: str, plan: str | None) -> str:
    """Rent through the SDK adapter and return the ID at once, before any other read."""
    options = {} if plan in (None, "auto") else {"billing_preference": plan}
    response = await Numbers().create(country=country, checkout="print", **options)
    return response.data.number_id


async def release_number(number_id: str) -> None:
    """Release a rented number, bound or not; name it if the release fails."""
    try:
        await Numbers().delete(number_id)
    except BaseException:
        print(f"Could not release number {number_id}; it may keep costing.")
        raise


async def receive_code(number: CloudPhoneNumber, timeout: float) -> None:
    print(f"Send an SMS with a code to {number.phone_number} …")
    code = await wait_for_code(number, timeout=timeout)
    print(f"Received code: {code}")


async def main(args: argparse.Namespace) -> None:
    plan = getattr(args, "phone_plan", getattr(args, "plan", None))
    number_plan = getattr(args, "number_plan", None)
    number_id = args.number_id
    if number_id == "":
        raise ValueError("--number-id must not be empty")
    if args.bind and plan not in (None, "minute"):
        raise ValueError("A temporary cloud phone requires --phone-plan minute.")
    phone_plan = "minute" if args.bind else None
    number_choice = "existing" if number_id else number_plan or "auto"
    phone_choice = f"; phone plan: {phone_plan}" if phone_plan else ""
    print(f"Number plan: {number_choice}{phone_choice}")
    if (phone_plan or not number_id) and not args.yes:
        try:
            answer = input("This may incur charges. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return
    # Resolve capacity before renting a number so a missing proxy cannot cause a charge.
    proxy = await select_phone_proxy() if phone_plan else None
    rented = not number_id
    try:
        if rented:
            number_id = await rent_number(args.country or "US", number_plan)
    except (PaymentRequired, PurchaseInProgress) as exc:
        print(str(exc))
        if exc.checkout:
            print(f"Checkout: {exc.checkout.url}")
        return
    # Cleanup is bound to the ID before anything else is awaited.
    try:
        ready = await cloud.wait_ready(number_id)
        async with cloud_client() as client:
            number = CloudPhoneNumber(client, number_id, ready)
            if not number.phone_number:
                raise RuntimeError("The active number has no phone number")
            if phone_plan is not None and proxy is not None:
                async with (
                    open_client(cloud=True) as run,
                    open_smoke_phone(run, name="phone-demo", proxy=proxy) as phone,
                ):
                    linked = await cloud.attach(number_id, phone, client=client)
                    try:
                        print(f"Attached number {number.id} to cloud phone {phone.id}.")
                        await receive_code(number, args.timeout)
                    finally:
                        if linked:
                            await cloud.detach(
                                number_id, device_id=phone.id, client=client
                            )
            else:
                await receive_code(number, args.timeout)
    finally:
        if rented and not args.keep:
            await release_number(number_id)
        if not rented:
            print(f"Preserved existing number {number_id}; it may keep costing.")
        elif args.keep:
            print(f"Kept number {number_id}; it may keep costing.")
        else:
            print(f"Released number {number_id}.")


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
            if args.phone_plan not in (None, "minute"):
                parser.error("A temporary cloud phone requires --phone-plan minute")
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
