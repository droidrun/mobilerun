# Mailboxes

A mailbox receives email and extracts codes without a phone. An extension refers
to one existing mailbox; account operations create, list, and delete mailboxes.

```python
from mobilerun.core.mailbox import CloudMailbox

# May incur charges. Use checkout="browser" for interactive payment.
mailbox = await CloudMailbox.create(billing_preference="included_only")
try:
    async with mailbox:
        code = await mailbox.wait_for_code(timeout=60)
finally:
    await mailbox.release()
```

Awaiting a `CloudMailbox(id)` retrieves its address; closing it never deletes the
mailbox. Account operations accept a borrowed `client=` or use the default cloud
connection. `CloudMailbox.list` is an async iterator, `CloudMailbox.get` reads one entry,
and `CloudMailbox.included_available()` returns remaining capacity (`None` means unlimited).
`mailbox.release()` returns the resulting mailbox status, not the SDK response.
`CloudMailbox.create` supports `checkout`, `on_checkout`, and `payment_timeout`;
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
| `__init__.py` | Public exports |

See [extensions](../extensions/README.md) and [phone numbers](../phone_number/README.md).
