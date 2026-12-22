"""Create or borrow a mailbox and wait for an email code.

Run: python -m tests.demos.mailbox_demo
Needs: Mobilerun login and an email sent to the displayed address.
Cost: creating a mailbox may incur charges until you release it yourself.
Billing helpers are async, so this example uses AsyncMobilerun.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun import checkout

# --- Change these ---
CONFIRM_CHARGES = False
MAILBOX_ID = None  # Set an existing ID to borrow it instead of creating one.
TIMEOUT_SECONDS = 180


async def main() -> None:
    # 1. Confirm a purchase before opening a cloud session.
    if MAILBOX_ID is None and not CONFIRM_CHARGES:
        print("Creating a mailbox may incur charges; set CONFIRM_CHARGES = True.")
        return

    async with AsyncMobilerun() as run:
        # 2. Create via billing or connect to a borrowed mailbox.
        if MAILBOX_ID is None:
            mailbox = await checkout(run, run.mailboxes.create())
        else:
            mailbox = await run.mailboxes.connect(MAILBOX_ID)
        try:
            # 3. List account mailboxes and send a code to this address.
            print(f"Mailboxes: {len([item async for item in run.mailboxes.list()])}")
            print(f"Send an email containing a code to {mailbox.address}")
            try:
                await mailbox.wait_for_otp(timeout=TIMEOUT_SECONDS)
                print("code found: yes")
            except TimeoutError:
                print("No code arrived before the timeout.")
        finally:
            # 4. Closing the handle does not release the mailbox rental.
            if MAILBOX_ID is None:
                print(f"Mailbox {mailbox.id} may incur charges until released.")
            await mailbox.aclose()


asyncio.run(main())
