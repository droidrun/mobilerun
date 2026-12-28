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
when other resources are also selected. Cloud tasks reject number handles before submission.

Use `mobilerun number status` and `mobilerun number release` for account
operations. Creating a number and sending SMS can incur charges.
Only release numbers you own.

For an authorized send, use `send(number_id, to, text)` from
`mobilerun.core.phone_number.telephony`. Sending SMS may incur charges.

| File | Purpose |
| --- | --- |
| `messages.py` | Read inbound SDK pages and poll for a code |
| `telephony.py` | Wait for activation and send SMS |
| `cloud.py` | Host action exports |

See [resource selection](../extensions/README.md#resources).
