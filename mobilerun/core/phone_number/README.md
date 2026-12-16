# Phone numbers

`CloudPhoneNumber` operates on one existing account number. Purchase and release
are explicit account operations. Purchases and SMS sends may incur charges.

```python
from mobilerun.core.phone_number import CloudPhoneNumber, purchase_number, release_number

# May incur charges. Keep the ID to release the number explicitly.
product = await purchase_number("US", billing_preference="included_only")
try:
    async with CloudPhoneNumber(product.id) as number:
        await number.attach(phone)  # a mobilerun_core.AsyncDevice
        code = await number.wait_for_code(timeout=60)
finally:
    await release_number(product.id)
```

`list_numbers()` is an async iterator over all account numbers. `get_number(id)`
returns a `NumberProduct`; these products exclude checkout URLs and credentials.
`included_available(country)` returns a capacity snapshot, not a reservation.
Each account operation accepts an optional borrowed `client`. Without one, the
usual environment key or saved login is used.

`purchase_number` accepts `billing_preference`, `label`, `checkout`,
`payment_timeout`, and `on_checkout`. A pending payment raises `PaymentRequired`
with `wait_until_paid`; checkout callback, print and browser modes wait for
payment. `purchase_number` does not release the acquired number automatically.
If the purchase succeeds but a details lookup fails, it returns a product with
the new ID and state; optional details may be absent. Use `get_number(id)` to
refresh them. An existing pending purchase also exposes a resumable
`PaymentRequired` when its checkout is available.

An instance is awaitable and retrieves its number; it never creates or releases
one. `wait_ready()` polls provisioning and raises `PaymentRequired` for pending
payment. The timeout defaults to `MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS`.
`attach` and `detach` operate on a cloud phone. `attach_to_cloud_phone(device_id)`
works without a UI transport. Replacing a different binding requires
`replace=True` and is not atomic. Closing an instance detaches only a binding
created by that instance, never a pre-existing binding or the number itself.

`messages()` and `wait_for_code()` are operator tools; `send(to, text)` is a
Python/CLI operation. Do not print or store verification codes.

| File | Purpose |
| --- | --- |
| `base.py` | Number extension interface |
| `cloud.py` | One number's attachment and SMS tools |
| `account.py` | Account-level listing, purchase and release |
| `__init__.py` | Public exports |
