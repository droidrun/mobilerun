"""Rent a phone number and wait for an SMS code.

Renting a number may cost money.
Use --number-id to read an existing number without releasing it. Run:
python -m tests.demos.phone_demo [--country US | --number-id ID] [--yes]
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


from mobilerun_core import PhoneNumber, PhoneNumbers  # noqa: E402

from mobilerun.clients.cloud.resources.numbers import Numbers  # noqa: E402
from mobilerun.clients.cloud.transport.client import cloud_client  # noqa: E402
from mobilerun.core.phone_number import telephony, wait_for_code  # noqa: E402
from mobilerun.errors import PaymentRequired, PurchaseInProgress  # noqa: E402
from tests.support.demo_cli import add_mode, run_live  # noqa: E402


async def rent_number(country: str, plan: str | None) -> str:
    """Rent through the SDK adapter and return the ID at once, before any other read."""
    options = {} if plan in (None, "auto") else {"billing_preference": plan}
    response = await Numbers().create(country=country, checkout="print", **options)
    return response.data.number_id


async def release_number(number_id: str) -> None:
    """Release a rented number; name it if the release fails."""
    try:
        await Numbers().delete(number_id)
    except BaseException:
        print(f"Could not release number {number_id}; it may keep costing.")
        raise


async def receive_code(number: PhoneNumber, address: str, timeout: float) -> None:
    print(f"Send an SMS with a code to {address} …")
    code = await wait_for_code(number, timeout=timeout)
    print(f"Received code: {code}")


async def main(args: argparse.Namespace) -> None:
    number_plan = getattr(args, "number_plan", None)
    number_id = args.number_id
    if number_id == "":
        raise ValueError("--number-id must not be empty")
    number_choice = "existing" if number_id else number_plan or "auto"
    print(f"Number plan: {number_choice}")
    if not number_id and not args.yes:
        try:
            answer = input("This may incur charges. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return
    rented = not number_id
    try:
        if rented:
            number_id = await rent_number(args.country or "US", number_plan)
    except (PaymentRequired, PurchaseInProgress) as exc:
        print(str(exc))
        if exc.checkout:
            print(f"Checkout: {exc.checkout.url}")
        return
    # Cleanup uses the ID before anything else is awaited.
    try:
        ready = await telephony.wait_ready(number_id)
        address = ready.data.phone_number
        if not address:
            raise RuntimeError("The active number has no phone number")
        async with cloud_client() as client, PhoneNumbers(client=client) as numbers:
            number = numbers.from_id(number_id)
            await receive_code(number, address, args.timeout)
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
        "--timeout", type=float, default=180, help="Code wait timeout in seconds"
    )
    parser.add_argument(
        "--number-plan",
        choices=("auto", "included", "rent"),
        help="Number plan (default: auto)",
    )
    args = parser.parse_args()
    if args.number_id and args.number_plan:
        parser.error("--number-plan is only for renting a new number")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        sys.exit(run_live(main(args)))
    print("Offline preview: rent or reuse a number and wait for an SMS code.")
