# Phone numbers

Use `PhoneNumbers` to open an existing `PhoneNumber` for `tools=`. Keep the
collection open while using the number.

```python
from mobilerun_core import PhoneNumbers
from mobilerun.core.operator import Operator
from mobilerun.core.phone_number import wait_for_code

async with PhoneNumbers() as numbers:
    number = await numbers.get("NUMBER_ID")
    operator = Operator(tools=[number])
    code = await wait_for_code(number, sender="Example", timeout=60)
```

Local operators expose `phone_number_messages` and `phone_number_wait_for_code`.
Each takes a selected number ID and an optional timezone-aware ISO timestamp
(`after`). History includes inbound SMS bodies. Code polling starts at the
current time by default and matches the sender or peer number without regard
to case. Keep message bodies and codes out of logs. Sending stays blocked
when other resources are also selected. Cloud tasks forward whole number
references to the server, which currently rejects them with HTTP 422.

Use `mobilerun number status` and `mobilerun number release` for account
operations. Creating a number and sending SMS can incur charges.
Only release numbers you own.

## 1.x number extensions

Creating a number may incur charges. This waits for an SMS sent to the new number.

```python
from mobilerun.core.phone_number import CloudPhoneNumber

async with CloudPhoneNumber(country="US") as number:
    code = await number.wait_for_code(timeout=60)
```

Pass a number ID to borrow an existing number. Supply either an open SDK
`client=` or connection settings (`api_key=`, `base_url=`). With neither,
the default cloud login applies. Closing releases newly created numbers unless
`keep=True`. Use `await number.wait_ready()` for activation and
`await error.wait_until_paid()` to resume a `PaymentRequired` checkout.

Subclass `mobilerun.core.phone_number.PhoneNumber` to implement a provider.
The cloud extension offers `sms.messages` and `sms.wait_for_code` by default.
Only Python callers can use `await number.send(to, text)`, subject to the
dispatch guard. Sending may incur charges.

| File | Purpose |
| --- | --- |
| `messages.py` | Read inbound SDK pages and poll for a code |
| `legacy/base.py` | Abstract number extension |
| `legacy/cloud.py` | Number lifetime and read tools |
| `telephony.py` | Wait for activation and send SMS |
| `cloud.py` | Compatibility exports for both extension classes and the host actions |

See [resource selection](../extensions/README.md#resources).
