# Cloud resource adapters

**Purpose:** Framework adapters for cloud account resources. Shared connection ownership and error mapping live alongside these adapters.

**Read-only example:**

```python
from mobilerun.clients.cloud.resources.numbers import Numbers

countries = await Numbers(billing="no_commerce").countries()
```

**Files:**

| File | Purpose |
| --- | --- |
| `base.py` | `CloudResource` binds billing and connection settings. |
| `api_keys.py` | Validates account API keys. |
| `mailboxes.py` | Manages account mailboxes and messages. |
| `numbers.py` | Manages phone numbers and SMS. |
| `proxies.py` | Manages account Connect proxies. |
| `secrets.py` | Manages vault credentials. |
| `tasks.py` | Submits jobs and retrieves task results. |

See [cloud clients](../README.md) and [clients](../../README.md).
Every resource method accepts a per-call `billing=` override; the minimum comes from [`billing/operations.py`](../billing/operations.py).
