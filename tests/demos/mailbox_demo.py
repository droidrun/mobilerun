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

from mobilerun_core import Mailbox, Mailboxes  # noqa: E402
from mobilerun_core.domains.cloud import CloudClient  # noqa: E402

from mobilerun.cli.mailbox import _wait_until_ready  # noqa: E402
from mobilerun.clients.cloud.resources.mailboxes import (
    Mailboxes as MailboxResource,
)  # noqa: E402
from mobilerun.clients.cloud.transport.client import cloud_client  # noqa: E402
from mobilerun.errors import PaymentRequired  # noqa: E402
from tests.support.demo_cli import add_mode, run_live  # noqa: E402


async def rent_mailbox(client: CloudClient, payment_timeout: float) -> str:
    """Rent through the SDK adapter and return the ID at once, before any other read."""
    created = await MailboxResource(client=client).create(
        checkout="print", payment_timeout=payment_timeout
    )
    return created.data.id


async def open_mailbox(mailboxes: Mailboxes, mailbox_id: str) -> Mailbox:
    """Wait until the rented mailbox is ready, then read it by ID through core."""
    await _wait_until_ready(mailbox_id)
    return await mailboxes.get(mailbox_id)


async def release_mailbox(client: CloudClient, mailbox_id: str, keep: bool) -> None:
    if keep:
        print(f"Kept mailbox {mailbox_id}; it may continue to incur charges.")
        return
    try:
        await MailboxResource(client=client).delete(mailbox_id)
    except BaseException:
        print(f"Could not release mailbox {mailbox_id}; it may still incur charges.")
        raise
    print(f"Released mailbox {mailbox_id}.")


async def main(args: argparse.Namespace) -> None:
    if not args.yes:
        try:
            answer = input("This may incur charges. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            return
    async with cloud_client() as client, Mailboxes(client=client) as mailboxes:
        try:
            mailbox_id = await rent_mailbox(client, args.payment_timeout)
        except PaymentRequired as exc:
            print(str(exc))
            print(f"Checkout: {exc.checkout.url}")
            return
        # Cleanup is bound to the ID before anything else is awaited.
        try:
            mailbox = await open_mailbox(mailboxes, mailbox_id)
            # Capture the start before displaying the address so fast messages count.
            after = datetime.now(timezone.utc)
            print(f"Mailbox ID: {mailbox.id}")
            print(f"Send an email containing a code to {mailbox.address} now…")
            code = (await mailbox.wait_for_otp(timeout=args.timeout, after=after)).code
            print(f"Received code: {code}")
        finally:
            await release_mailbox(client, mailbox_id, args.keep)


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
