# Cloud transport

**Purpose:** Shared account SDK, authorization, HTTP transfer, request options, and cloud error mapping.

**Example:**

```python
from mobilerun.clients.cloud.transport.client import cloud_client

async with cloud_client() as client:
    ...
```

**Files:**

| File | Purpose |
| --- | --- |
| `client.py` | Creates caller-owned account SDK clients and authenticated core sessions. |
| `device_flow.py` | Device authorization and session access. |
| `presigned_transfer.py` | Raw transfer clients for signed URLs. |
| `error_mapper.py` | Maps cloud errors into framework errors. |
| `errors.py` | Removes SDK exception chains and preserves resource IDs on account errors. |
| `request_options.py` | Request option TypedDicts. |

See [cloud clients](../README.md) and [clients](../../README.md).
