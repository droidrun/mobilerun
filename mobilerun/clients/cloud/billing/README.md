# Cloud checkout

**Purpose:** Poll and resume server-initiated checkout for cloud account resources. The API key determines what the server allows.

`checkout` accepts the create awaitable or its returned handle from
`run.mailboxes`, `run.phone_numbers`, or `run.proxies`. Pass the same open run
that made the purchase. Creating a resource can incur charges.

```python
from mobilerun import checkout
from mobilerun.errors import PaymentRequired

# Inside an open AsyncMobilerun session:
try:
    number = await checkout(run, run.phone_numbers.create(country="US"))
except PaymentRequired as payment:
    print(payment.payment_url)  # Share only with the person completing payment.
    number = await payment.wait_until_paid()  # Keep the original run open.
```

Pass `on_checkout` to receive the checkout details in a synchronous or async
callback instead of raising `PaymentRequired`. The helper waits for a ready
handle by ID. Rentals in `active` are usable, as are mailboxes and phone numbers
in `cancel_scheduled` and Connect proxies in `cancelling`. Checkout reports the
status as-is. Mailboxes and phone numbers must also have an address or number.
The helper never creates a second purchase or cancels an existing one.
`timeout` defaults to 600 seconds after creation; a resumed wait has its own
timeout.

Create mailboxes and numbers with `run.mailboxes.create(**params)` and
`run.phone_numbers.create(**params)`, then pass the result or awaitable to
`checkout`. The CLI maps `--plan` to `billing_preference`; omitted plans are
not sent. SDK errors pass through unchanged. Check `mobilerun number list` before
retrying an uncertain purchase; the CLI does not adopt a pending number.
For proxies, `--plan included` reuses an existing active included proxy without
buying. `--plan rent` uses `run.proxies.create(...)` followed by `checkout`;
the former `rent_proxy` helper has been removed. Rented proxies are never
automatically released.

Checkout never automatically releases a rental. If setup fails after an ID is
known, the original error retains that ID. A lost creation response before an ID
means the outcome is unknown: check inventory before retrying. Checkout
failures do not imply that payment failed: the resource stays allocated and
`PaymentOutcomeUnknown` from `mobilerun.errors` exposes `resource_id` and
`wait_until_paid()` on the same open run. Check payment before releasing it.
`PaymentRequired` likewise leaves the purchase allocated. Charges may still
apply after release.

**Files:**

| File | Purpose |
| --- | --- |
| `checkout.py` | Polls checkout and activation status. |
| `payment_flow.py` | Implements payment and readiness polling. |
| `creation_outcome.py` | Explains lost creation responses and recovery. |
| `mailboxes.py`, `numbers.py` | Included capacity and country information. |
| `proxies.py` | Dedicated rentals and included-capacity catalogue reads. |

Core performs paid writes once without retries or redirects. The SDK receipt
identifies the resource. The phone CLI keeps successful phones when the run closes.

See [cloud clients](../README.md) and [clients](../../README.md).

Failed rental purchases are not automatically released.
