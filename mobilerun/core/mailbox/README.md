# Mailboxes

Use a Core mailbox while its collection is open. The caller owns the account
resource. Closing the collection leaves the mailbox intact.

```python
from mobilerun_core import Mailboxes

async def read_code(mailbox_id):
    async with Mailboxes() as mailboxes:
        mailbox = await mailboxes.get(mailbox_id)
        return (await mailbox.wait_for_otp(timeout=60)).code
```

Pass a handle in `tools=[mailbox]` for [local tools](../extensions/README.md).
Keep codes out of logs. Creating a mailbox may incur charges. When the
[account adapter](../../clients/cloud/resources/mailboxes.py) raises
`PaymentRequired`, resume with `await error.wait_until_paid(timeout=600)`.
One deadline covers payment, activation and address assignment. On timeout
the mailbox remains intact. Check its status before trying another purchase.
Explicitly release only mailboxes you created.

| File | Purpose |
| --- | --- |
| `__init__.py` | Points to the Core collection |
