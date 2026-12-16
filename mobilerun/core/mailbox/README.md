# Mailboxes

A mailbox receives email and extracts codes without a phone. An extension refers
to one existing mailbox; account operations create, list, and delete mailboxes.

```python
from mobilerun.core.mailbox import create_mailbox, delete_mailbox

# May incur charges. Use checkout="browser" for interactive payment.
mailbox = await create_mailbox(billing_preference="included_only")
try:
    async with mailbox:
        code = await mailbox.wait_for_code(timeout=60)
finally:
    await delete_mailbox(mailbox.id)
```

Awaiting a `CloudMailbox(id)` retrieves its address; closing it never deletes the
mailbox. Account operations accept a borrowed `client=` or use the default cloud
connection. `list_mailboxes` is an async iterator, `get_mailbox` reads one entry,
and `included_available` returns remaining capacity (`None` means unlimited).
`delete_mailbox` returns the resulting mailbox status, not the SDK response.
`create_mailbox` supports `checkout`, `on_checkout`, and `payment_timeout`;
both creation and `PaymentRequired.wait_until_paid()` return a loaded
`CloudMailbox` with its address available immediately.
The payment timeout does not cover the create request itself. Once the create
response supplies the mailbox ID, one `payment_timeout` deadline covers both
checkout and readiness (active with an address). Errors, timeouts and
cancellation after that point keep the created mailbox ID.

| File | Purpose |
| --- | --- |
| `base.py` | Abstract mailbox extension |
| `cloud.py` | Single-mailbox email tools |
| `account.py` | Account listing, creation, and deletion |
| `__init__.py` | Public exports |

See [extensions](../extensions/README.md) and [phone numbers](../phone_number/README.md).
