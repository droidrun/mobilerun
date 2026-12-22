# Phone numbers

Cloud numbers are run-scoped handles from `mobilerun_core`. Buying a number and
sending SMS may incur charges. Release a purchased number explicitly.

```python
from mobilerun import checkout
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    # May incur charges. Payment may raise PaymentRequired.
    number = await checkout(run, run.phone_numbers.create(country="US", billing_preference="included_only"))
    phone = await run.devices.connect("cloud:DEVICE_ID")
    try:
        await number.attach(phone)  # a connected cloud device
        code = await number.wait_for_code(timeout=60)
    finally:
        await number.detach()
        await number.release()  # explicitly release the account number
        await number.aclose()
```

Use `async for number in run.phone_numbers.list()` to iterate over handles and
`await run.phone_numbers.connect(id)` to borrow one. `create` sends one request;
`checkout` handles payment and readiness. `attach_to_cloud_phone(device_id)`
works without a UI transport. Replacing a different binding requires
`replace=True` and is not atomic. `detach` explicitly removes a binding;
`aclose` removes only a binding created by that handle, never the number itself.

Use `messages()` and `wait_for_code()` to read SMS, and `send(to, text)` to send.
Do not print or store verification codes.
