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

from mobilerun.core.mailbox import CloudMailbox
from mobilerun.errors import PaymentRequired
from tests.demos.demo_billing import add_billing, billing_value, confirmation
from tests.support.demo_cli import add_mode, run_live


async def main(args: argparse.Namespace) -> None:
    billing = billing_value(getattr(args, "billing", None))
    print(f"Billing: {billing.value}")
    if not args.yes:
        try:
            answer = input(confirmation(billing))
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            return
    try:
        mailbox = await CloudMailbox(
            billing=billing,
            keep=args.keep,
            checkout="print",
            payment_timeout=args.payment_timeout,
        )
    except PaymentRequired as exc:
        print(str(exc))
        print(f"Checkout: {exc.checkout.url}")
        return
    try:
        # Capture the start before displaying the address so fast messages count.
        after = datetime.now(timezone.utc)
        print(f"Mailbox ID: {mailbox.id}")
        print(f"Send an email containing a code to {mailbox.address} now…")
        code = await mailbox.wait_for_code(timeout=args.timeout, after=after)
        print(f"Received code: {code}")
    finally:
        await mailbox.close()
        if not args.keep:
            print(f"Released mailbox {mailbox.id}.")
        else:
            print(f"Kept mailbox {mailbox.id}; it may continue to incur charges.")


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
    add_billing(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        sys.exit(run_live(main(args)))
    print("Offline preview: create a mailbox, wait for a code, then close it.")
