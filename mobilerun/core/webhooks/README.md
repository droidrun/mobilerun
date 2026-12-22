# Cloud webhook endpoints

Webhook endpoint management lives in `mobilerun-core`. Use `run.webhooks` inside
an `AsyncMobilerun` context; see the [core documentation](https://github.com/droidrun/mobilerun-core#resources)
for the resource API.

```python
from mobilerun_core import AsyncMobilerun
from mobilerun_core.config import DEFAULT_WEBHOOK_EVENT

async with AsyncMobilerun() as run:
    registration = await run.webhooks.create(
        url="https://receiver.example/results",
        event_types=[DEFAULT_WEBHOOK_EVENT],
    )
    # Store registration.secret securely; it is available only on creation.
    delivered, http_status = await run.webhooks.ping(registration.endpoint.id)
```

Registration creates an account endpoint; delete it explicitly with
`await run.webhooks.delete(registration.endpoint.id)` when no longer needed.
`run.webhooks.list()`, `connect()`, and `find_by_url()` return endpoint metadata,
not signing secrets. The [webhook CLI](../../cli/README.md#webhook) displays a
new signing secret once at registration.
