"""Rent or borrow a number and wait for an SMS code.

Run: python -m tests.demos.phone_demo
Needs: Mobilerun login; BIND also needs an existing active Connect proxy.
Cost: renting a number and creating a temporary cloud phone may incur charges.
Created numbers are retained; release them explicitly when no longer needed.
Checkout is async, so this example uses AsyncMobilerun.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun.clients.cloud.billing.checkout import checkout

# --- Change these ---
CONFIRM_CHARGES = False
NUMBER_ID = None  # Set an existing ID to borrow it.
COUNTRY = "US"
BIND = False  # Creates a temporary minute-billed cloud phone.
PROXY_ID = "replace-with-existing-proxy-id"
TIMEOUT_SECONDS = 180


async def main() -> None:
    # 1. Confirm paid resources before opening a cloud session.
    if (NUMBER_ID is None or BIND) and not CONFIRM_CHARGES:
        print(
            "Number rental or a cloud phone may incur charges; set CONFIRM_CHARGES = True."
        )
        return

    async with AsyncMobilerun() as run:
        # 2. Rent a number or connect to one that already exists.
        if NUMBER_ID is None:
            number = await checkout(run, run.phone_numbers.create(country=COUNTRY))
        else:
            number = await run.phone_numbers.connect(NUMBER_ID)
            await number.wait_ready()
        try:
            print(f"Numbers: {len([item async for item in run.phone_numbers.list()])}")
            print(f"Send an SMS containing a code to {number.phone_number}")
            if BIND:
                # 3. Create a temporary phone and attach the number.
                phone = await run.devices.create_cloud(
                    proxy={"connect": {"id": PROXY_ID}}, billing="minute", keep=True
                )
                try:
                    await number.attach(phone)
                    try:
                        await number.wait_for_code(timeout=TIMEOUT_SECONDS)
                        print("code found: yes")
                    except TimeoutError:
                        print("No code arrived before the timeout.")
                    finally:
                        await number.detach()
                finally:
                    try:
                        await phone.aclose()
                    finally:
                        await run.devices.get_cloud(phone.device_id).terminate()
            else:
                # 4. The number can receive SMS without a phone attachment.
                try:
                    await number.wait_for_code(timeout=TIMEOUT_SECONDS)
                    print("code found: yes")
                except TimeoutError:
                    print("No code arrived before the timeout.")
        finally:
            # 5. Close the handle without releasing the number.
            await number.aclose()


asyncio.run(main())
