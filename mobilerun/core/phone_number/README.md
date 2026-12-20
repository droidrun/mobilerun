# Phone numbers

Use an existing SDK number in `extensions=` in place of a phone-number extension.
Core exports `PhoneNumber` and `PhoneNumbers` for type annotations. Keep the
client open while using the number. Reading SMS requires no device attachment.

```python
from mobilerun_sdk import AsyncMobilerun, AsyncPhoneNumberManager
from mobilerun.core.operator import Operator
from mobilerun.core.phone_number import wait_for_code

async with AsyncMobilerun() as client:
    numbers = AsyncPhoneNumberManager(client)
    number = await numbers.get("NUMBER_ID")
    operator = Operator(extensions=[number])
    code = await wait_for_code(number, sender="Example", timeout=60)
```

Local operators expose `phone_number_messages` and `phone_number_wait_for_code`.
Each takes a selected number ID and an optional timezone-aware ISO timestamp
(`after`). History includes inbound SMS bodies. Code polling starts at the
current time by default and matches the sender or peer number without regard
to case. Keep message bodies and codes out of logs. Sending stays blocked
when other resources are also selected. Cloud tasks forward whole number
references to the server, which currently rejects them with HTTP 422.

Use `mobilerun number status`, `bind`, `unbind` and `release` for explicit
account operations. Creating a number and sending SMS can incur charges.
Only release numbers you own. In Python, `await cloud.attach(number.id, phone)`
returns true when it creates a link. In that case call
`await cloud.detach(number.id, device_id=phone.id)` in a finally block.

## 1.x number extensions

Creating a number may incur charges. This waits for an SMS sent to the new number.

```python
from mobilerun.core.phone_number import CloudPhoneNumber

async with CloudPhoneNumber(country="US") as number:
    await number.attach(phone)
    code = await number.wait_for_code(timeout=60)
```

Pass a number ID to borrow an existing number. Supply either an open SDK
`client=` or connection settings (`api_key=`, `base_url=`). With neither,
the default cloud login applies. Closing removes links made by this extension
and releases newly created numbers unless `keep=True`. A pre-existing link
stays attached. Use `await number.wait_ready()` for activation and
`await error.wait_until_paid()` to resume a `PaymentRequired` checkout.

Subclass `mobilerun.core.phone_number.PhoneNumber` to implement a provider.
The cloud extension offers `sms.messages` and `sms.wait_for_code` by default.
Only Python callers can use `await number.send(to, text)`, subject to the
dispatch guard. Sending may incur charges.

| File | Purpose |
| --- | --- |
| `messages.py` | Read inbound SDK pages and poll for a code |
| `base.py` | Abstract number extension |
| `cloud.py` | Number lifetime, read tools and explicit host actions |

See [resource selection](../extensions/README.md#resources).
