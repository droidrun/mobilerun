# Mailboxes

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/mailbox/README.md)

## Quick example

A cloud mailbox receives email and extracts codes without a phone.

`CloudMailbox` and its `list` and `included_available` classmethods accept a
caller-owned [cloud client](../extensions/README.md#cloud-connections).

Creating a mailbox may incur charges. This waits for an email sent to its address.

```python
from mobilerun.core.extensions import compile_tools
from mobilerun.core.mailbox import CloudMailbox

async with CloudMailbox() as mailbox:
    print(mailbox.address)
    code = await mailbox.wait_for_code(timeout=60)
    tools = compile_tools([mailbox])  # email.messages, email.wait_for_code
```

See [mailbox CLI commands](../../cli/README.md#mailbox),
[phone numbers](../phone_number/README.md) and [extensions](../extensions/README.md).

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

Await `CloudMailbox(...)` to
create an owned mailbox, or pass an id to retrieve a borrowed one. Closing an
owned mailbox releases it unless `keep=True` retains it.
Closing an existing mailbox handle does not release that mailbox. For raw SDK
responses without handle ownership, use the [bound Mailboxes adapter](../../clients/cloud/README.md).

Pass `extensions=[mailbox]` to a local operator to use the same tools. The
caller owns the mailbox and must close it. A closed handle cannot be reopened or
used for backend operations. Treat return values as live results; don't print or store
verification codes. Cloud task inputs are unchanged.

### Included quota and allocation plan

`await CloudMailbox.included_available()` returns remaining included mailboxes;
it returns `None` for unlimited capacity and is a snapshot, not a reservation.
Create with `billing_preference="included_only"` to avoid renting,
`billing_preference="included"` to use included quota first and then rent,
or `billing_preference="rent"` to always rent. Omit it for the server default.
The API key determines access.
Mailboxes outside the included quota require payment; see the checkout options
above for `PaymentRequired` handling.

| File | Purpose |
| --- | --- |
| `base.py` | Abstract implementation base for mailbox extensions |
| `cloud.py` | Cloud lifecycle and email tools |
| `__init__.py` | Public exports |
