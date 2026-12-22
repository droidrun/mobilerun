# Mailboxes

Cloud mailbox handles belong to `mobilerun_core` and are accessed through an
open `AsyncMobilerun` run. Borrowing or listing mailboxes does not start billing.

```python
from mobilerun import checkout
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    # May incur charges. Without a callback, checkout raises PaymentRequired
    # when payment is needed; resume with error.wait_until_paid().
    mailbox = await checkout(run, run.mailboxes.create(billing_preference="included_only"))
    try:
        code = await mailbox.wait_for_otp(timeout=60)
    finally:
        await mailbox.release()
```

Use `await run.mailboxes.connect(id)` to borrow an existing mailbox and
`async for mailbox in run.mailboxes.list()` to iterate over them. `aclose()` closes a handle without
deleting the account mailbox; `release()` explicitly deletes it. Checkout waits
for payment and for the mailbox to become active with an address, using the same
mailbox ID throughout.

See [phone numbers](../phone_number/README.md) for SMS verification. Agent resource tools live in `mobilerun-agents`.
