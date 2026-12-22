"""Temporarily apply a Connect proxy to an existing cloud phone.

Run: python -m tests.demos.proxy_demo
Needs: Mobilerun login and a borrowed cloud phone.
Cost: PLAN = "rent" may incur charges. Included capacity is not rented.
Restores the previous proxy; never terminates the borrowed phone.
Billing helpers are async, so this example uses AsyncMobilerun.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.clients.cloud.billing.proxies import list_proxies

# --- Change these ---
CONFIRM_CHARGES = False
CONFIRM_DEVICE_CHANGE = False
PHONE_ID = "replace-with-cloud-phone-id"
COUNTRY = "de"
PLAN = "included"  # "included" or "rent"
PROXY_TYPE = "residential"  # residential, dedicated_residential, or mobile


async def main() -> None:
    # 1. Validate choices before contacting a service.
    if PLAN not in ("included", "rent"):
        raise ValueError("PLAN must be included or rent")
    if PROXY_TYPE not in ("residential", "dedicated_residential", "mobile"):
        raise ValueError("Invalid proxy type")
    if PLAN == "included" and PROXY_TYPE != "residential":
        raise ValueError("Included capacity requires residential proxy type")
    if PLAN == "rent" and not CONFIRM_CHARGES:
        print("Renting a proxy may incur charges; set CONFIRM_CHARGES = True.")
        return
    if not CONFIRM_DEVICE_CHANGE:
        print("Changing a phone's proxy requires CONFIRM_DEVICE_CHANGE = True.")
        return

    async with AsyncMobilerun() as run:
        # 2. List account proxies and inspect the borrowed phone's current route.
        proxies = [item async for item in run.proxies.list()]
        print(f"Account proxies: {len(proxies)}")
        phone = await run.devices.connect(PHONE_ID, cloud=True)
        try:
            status = await phone.proxy_status()
            if status.connected and not status.reference:
                raise ValueError(
                    "Cannot restore an unidentified proxy; refusing to switch"
                )
            previous = (
                await run.proxies.connect(status.reference)
                if status.reference
                else None
            )
            # 3. Borrow included capacity or rent a new proxy through billing.
            if PLAN == "included":
                included = await list_proxies(
                    run, country=COUNTRY, proxy_type="residential", included=True
                )
                chosen = next(
                    (item for item in included if item.status == "active"), None
                )
                if chosen is None:
                    raise ValueError(
                        "No active included residential proxy in this country"
                    )
                proxy = await run.proxies.connect(chosen.id)
            else:
                proxy = await checkout(
                    run, run.proxies.create(country=COUNTRY, type=PROXY_TYPE)
                )
            try:
                # 4. Apply the proxy and restore the old route even on failure.
                try:
                    await phone.set_proxy(proxy, replace=True)
                    print("Applied proxy")
                finally:
                    if previous is None:
                        await phone.clear_proxy()
                    else:
                        await phone.set_proxy(previous, replace=True)
                    print("Restored previous proxy")
            finally:
                try:
                    if PLAN == "rent":
                        print(f"Rented proxy retained: {proxy.id}")
                finally:
                    await proxy.aclose()
        finally:
            # 5. Disconnect without terminating the borrowed phone.
            await phone.aclose()


asyncio.run(main())
