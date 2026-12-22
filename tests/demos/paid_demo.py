"""Declare a paid command and create one mailbox.

Run: python -m tests.demos.paid_demo
Needs: a Mobilerun cloud login and available mailbox billing.
Cost: a mailbox rental may incur charges until you release it yourself.
"""

import asyncio

import click
from mobilerun_core import AsyncMobilerun

from mobilerun import checkout
from mobilerun.cli.base.billing import paid
from mobilerun.errors import PaymentOutcomeUnknown, PaymentRequired
from mobilerun.models.billing import Billing

# --- Change these ---
CONFIRM_CHARGES = False  # Set True only after accepting the possible cost.


# 1. Plugins declare charges and get --yes/-y, --json, --plan and --payment-timeout.
@paid(Billing("mailbox rental", plans=("included", "rent"), checkout=True))
@click.command()
def example_command(as_json: bool, plan: str | None, payment_timeout: float) -> None:
    """An example billable plugin command; the real purchase is below."""
    click.echo(f"Approved example; plan: {plan or 'default'}")


# 2. Never create anything until the reader explicitly accepts possible charges.
print("COST WARNING: a mailbox rental may incur charges, even after release.")
if not CONFIRM_CHARGES:
    raise SystemExit("Set CONFIRM_CHARGES = True to run the paid example.")

# 3. Normally confirmation is interactive; --yes supplies explicit approval.
example_command.main(args=["--yes"] if CONFIRM_CHARGES else [], standalone_mode=False)
print("Installed plugin commands also appear in 'mobilerun billing commands'.")


# 4. Billing and checkout are async, so use one async entry point.
async def main() -> None:
    async with AsyncMobilerun() as run:
        # Create once; checkout returns an active mailbox or raises an outcome.
        try:
            mailbox = await checkout(run, run.mailboxes.create())
        except PaymentRequired as payment:
            print(f"Payment required for mailbox {payment.resource_id}.")
        except PaymentOutcomeUnknown as payment:
            print(f"Check payment for mailbox {payment.resource_id} before retrying.")
        else:
            print(f"Mailbox ready: {mailbox.id}")
            await mailbox.aclose()
            print(f"Mailbox {mailbox.id} may incur charges until released.")


asyncio.run(main())
