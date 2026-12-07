# Mailboxes

## Quick example

A cloud mailbox receives email and extracts codes without a phone.

Creating a mailbox may incur charges. This waits for an email sent to its address.

```python
from mobilerun.core.extensions import compile_tools
from mobilerun.core.mailbox import CloudMailbox

async with CloudMailbox(billing="paid") as mailbox:
    print(mailbox.address)
    code = await mailbox.wait_for_code(timeout=60)
    tools = compile_tools([mailbox])  # email.messages, email.wait_for_code
```

See [phone numbers](../phone_number/README.md) and [extensions](../extensions/README.md).

Creation waits up to 30 seconds for an asynchronously prepared checkout URL. Non-interactive
creation raises `PaymentRequired` with the URL and optional expiry, and leaves the pending
mailbox intact. Resume using `await error.wait_until_paid(timeout=600)` to receive
the ready mailbox; resumed waits never cancel on timeout. Alternatively pass
`on_checkout=callback` when creating the mailbox. The callback receives a typed
`Checkout(url, expires_at, resource, resource_id)` once, and may be async.
Alternatively, `checkout="print"` prints the URL, and `checkout="browser"` also opens
it when a graphical display is available. Both wait for payment and cannot be combined
with `on_checkout`. The default, `checkout="error"`, does not print or open a browser.
`payment_timeout` defaults to 600 seconds. The CLI and demo use browser mode;
if payment times out or is interrupted they cancel the pending resource. A preparation
timeout names the resource and asks you to check the dashboard.

Import `Mailbox` from `mobilerun.core.mailbox` to annotate callers that only
need the address and code waiting. Subclass that same abstract base to
implement a mailbox extension. The base supplies no mailbox-specific context or async
context manager. A caller closes the extension explicitly unless the provider
implements its own async context manager, as `CloudMailbox` does.

Await `CloudMailbox(billing=...)` to
create an owned mailbox, or pass an id to retrieve one. `keep=True` retains it.
Closing an existing mailbox handle does not release that mailbox. For raw SDK
responses without handle ownership, use the [bound Mailboxes adapter](../../clients/cloud/README.md).

Pass `extensions=[mailbox]` to a local operator to use the same tools. The
caller owns the mailbox and must close it. A closed handle cannot be reopened or
used for backend operations. `messages()` and `wait_for_code()` register code
candidates with recordings active in the current task context so later action
arguments are masked. Treat return values as live results; don't print or store
verification codes. Cloud task inputs are unchanged.

### Included quota and billing plan

`await CloudMailbox.included_available()` returns remaining included mailboxes;
it returns `None` for unlimited capacity and is a snapshot, not a reservation.
Create with `plan="included"` to avoid
renting, default `plan="auto"` to use included quota first (renting only when
billing is paid), or `plan="rent"` to always rent with `billing="paid"`.
Unlike cloud phone `plan="auto"`, resource `auto` also accepts included billing.
Import `ResourcePlan` from `mobilerun.models` for enum values.

| File | Purpose |
| --- | --- |
| `base.py` | Abstract implementation base for mailbox extensions |
| `cloud.py` | Cloud lifecycle and email tools |
| `__init__.py` | Public exports |
