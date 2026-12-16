# Phone numbers

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/phone_number/README.md)

A cloud number receives SMS and can attach to a compatible cloud phone.

`CloudPhoneNumber` and its `list` and `included_available` classmethods accept a
caller-owned [cloud client](../extensions/README.md#cloud-connections), including
for device attachment.

## Quick example

Creating a number may incur charges. This waits for an SMS sent to the new number.

```python
from mobilerun.core.phone_number import CloudPhoneNumber

async with CloudPhoneNumber(country="US") as number:
    await number.attach(phone)  # phone is a mobilerun_core.AsyncDevice
    code = await number.wait_for_code(timeout=60)
```

See [number CLI commands](../../cli/README.md#phone-numbers),
[mailboxes](../mailbox/README.md) and [extensions](../extensions/README.md).

## Number readiness

`await number.wait_ready()` polls `numbers.retrieve(id).data.state` until
`active`. The SDK states are `awaiting_payment`, `provisioning`, `active`,
`cancel_scheduled`, `expired` and `failed`. Only `provisioning` is polled;
`awaiting_payment` raises `PaymentRequired` immediately, including
the resource ID and checkout URL when provided. A non-interactive pending purchase is
not cancelled. Creation polls for an asynchronously prepared URL. Pass
`on_checkout=callback` to receive typed `Checkout` details once and wait for
activation (async callbacks are awaited). Callback mode cancels on timeout or
interruption; `payment_timeout` defaults to 600 seconds. Without a callback,
`await error.wait_until_paid(timeout=600)` returns the ready number without
cancelling on timeout. Alternatively use `checkout="print"` to print the URL or `checkout="browser"`
to print it and open a browser where available; both wait and cancel on timeout
or interruption. Neither can be combined with `on_checkout`. The default
`checkout="error"` does not print or open a browser. The CLI uses browser mode.
Terminal/cancellation states fail immediately. A timeout reports the last state.
The number's cached `phone_number` is refreshed on activation. Progress logs at
DEBUG include the resource ID, state and elapsed seconds, never checkout URLs.

`MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS` sets the positive timeout (default
600 seconds); `wait_ready(timeout=...)` overrides it per call. This is a
conservative client budget, **not a documented provisioning SLA**. The
[purchase API](https://docs.mobilerun.ai/api-reference/numbers/purchase-a-phone-number)
requires polling but does not specify a completion time. The
[retrieve API](https://docs.mobilerun.ai/api-reference/numbers/get-phone-number-by-id)
defines the states. `awaiting_payment` requires a checkout decision; it is not
slow provisioning. Waiting never authorizes or completes payment. Device provisioning and waiting for an
SMS are separate operations with different timeouts.

Import `PhoneNumber` from `mobilerun.core.phone_number` to annotate callers
that only need messaging and the phone number string. Subclass that same
abstract base to implement a number extension with your own resource context
and cleanup. Only `CloudPhoneNumber` exposes the cloud `id` and `device_id`.

`CloudPhoneNumber` creates an owned number
when awaited, or retrieves an existing number by id. Creation accepts `billing_preference`, `country` and `keep`.

Use `await number.attach(phone)` and `await number.detach()`. Connect never
adopts a number. `attach` requires a cloud phone with telephony; it uses the
number's configured cloud account, not private state from the phone handle.
For control-plane-only operations, `attach_to_cloud_phone(device_id)` uses the
cloud ID without opening a UI connection. Both reject a different number
already on the phone with `NumberAttachmentConflict` unless `replace=True`.
Replacement is not atomic. After an interrupted or ambiguous request, check
the phone's state before retrying. `detach()` returns whether it removed a link.

The caller closes the number. Close detaches a link made by this handle and
releases a number purchased by this handle (unless `keep=True`). It neither
detaches a pre-existing link nor releases a number supplied by ID. Close clears
the local `device_id` even if a pre-existing link remains on the server. A
closed handle cannot be reopened or used for backend operations.

Pass `extensions=[number]` to a local operator to expose `sms.messages` and
`sms.wait_for_code`. Neither read needs an attached phone. Don't print or store
verification codes. `messages()` returns a list of immutable
`mobilerun.models.SmsMessage` values. `send(to, text)` returns one `SmsMessage`;
read its ID from `.id`, not `.data.id`. Sending is a typed Python/CLI operation, not an
operator tool. It may incur charges. An active tool
dispatch guard can still deny a direct call, including one made by another tool.

### Included quota and allocation plan

`await CloudPhoneNumber.included_available("US")` returns the remaining included
numbers for a country. This is a snapshot, not a reservation.
`await CloudPhoneNumber(country="US", billing_preference="included_only")` uses
only included quota. `billing_preference="included"` uses included quota first,
then rents; `billing_preference="rent"` always rents. Omit it for the server
default. The API key determines access.
Numbers outside the included quota require payment; see Number readiness above
for checkout and `PaymentRequired` handling.

| File | Purpose |
| --- | --- |
| `base.py` | Abstract implementation base for number extensions |
| `cloud.py` | Cloud lifecycle, attachment and SMS tools |
| `__init__.py` | Public exports |
