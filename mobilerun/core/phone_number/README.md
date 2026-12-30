# Phone numbers

Use `PhoneNumbers` to open an existing `PhoneNumber` for `tools=`. Keep the
collection open while using the number.
Set `MOBILERUN_API_KEY` for `PhoneNumbers()`; it does not use the saved account login.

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

## Provision a number

Use the [number CLI](../../cli/README.md#phone-numbers) to provision a new number.
Core's `PhoneNumbers.create()` is disabled. Creating a number can cost money.
When payment is required, the CLI opens checkout and waits (`--payment-timeout`).

| Option | CLI | What it does |
| --- | --- | --- |
| Included first | `number create --plan included` | Uses included quota, then rents. |
| Included only | `number create --plan included_only` | Uses included quota; never rents. |
| Rent | `number create --plan rent` | Always rents. |
| Existing ID | `number status NUMBER_ID` | Checks a number you already have. |

Omitting the plan uses the server default.

Replace `NUMBER_ID` with the ID returned by the first command. Check that the
number is active, then start the code listener before requesting an SMS:

```bash
mobilerun number create --country US
mobilerun number status NUMBER_ID
mobilerun number code NUMBER_ID
```

Closing the collection leaves the number active. Run `mobilerun number release NUMBER_ID`
only for a number created for this example. See [sign-up with SMS](../EXAMPLES.md#sign-up-with-a-fresh-phone-number).

For an authorized send, use `send(number_id, to, text)` from
`mobilerun.core.phone_number.telephony`. Sending SMS may incur charges.

| File | Purpose |
| --- | --- |
| `messages.py` | Read inbound SDK pages and poll for a code |
| `telephony.py` | Wait for activation and send SMS |

See [resource selection](../extensions/README.md#resources).
