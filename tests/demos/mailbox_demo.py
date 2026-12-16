"""Create a mailbox and wait for an emailed code.

No phone is needed. Send an email containing a code from another account.
A mailbox can cost money. Run: python -m tests.demos.mailbox_demo.
Authenticate with MOBILERUN_API_KEY or mobilerun account login.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun.core.mailbox import CloudMailbox, create_mailbox, delete_mailbox
from mobilerun.errors import PaymentRequired
from tests.support.demo_cli import add_mode, run_live


async def main(args: argparse.Namespace) -> None:
    if not args.yes:
        try:
            answer = input("This may incur charges. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            return
    created_id = None

    def remember_created(resource_id: str) -> None:
        nonlocal created_id
        created_id = resource_id

    try:
        product = await create_mailbox(
            checkout="print",
            payment_timeout=args.payment_timeout,
            _on_created=remember_created,
        )
    except PaymentRequired as exc:
        print(str(exc))
        print(f"Checkout: {exc.checkout.url}")
        return
    except BaseException:
        if created_id and not args.keep:
            await delete_mailbox(created_id)
        raise
    mailbox = CloudMailbox(product.id)
    try:
        await mailbox
        # Capture the start before displaying the address so fast messages count.
        after = datetime.now(timezone.utc)
        print(f"Mailbox ID: {mailbox.id}")
        print(f"Send an email containing a code to {mailbox.address} now…")
        code = await mailbox.wait_for_code(timeout=args.timeout, after=after)
        print(f"Received code: {code}")
    finally:
        try:
            await mailbox.close()
        finally:
            if created_id and not args.keep:
                await delete_mailbox(created_id)
        if not created_id:
            print(f"Preserved existing mailbox {product.id}.")
        elif not args.keep:
            print(f"Released mailbox {product.id}.")
        else:
            print(f"Kept mailbox {product.id}; it may continue to incur charges.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument(
        "--yes", action="store_true", help="skip paid resource confirmation"
    )
    parser.add_argument(
        "--timeout", type=float, default=180, help="code wait timeout in seconds"
    )
    parser.add_argument(
        "--payment-timeout",
        type=float,
        default=600,
        help="payment wait timeout in seconds",
    )
    parser.add_argument(
        "--keep", action="store_true", help="keep the mailbox after the demo"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        sys.exit(run_live(main(args)))
    print("Offline preview: create a mailbox, wait for a code, then close it.")
