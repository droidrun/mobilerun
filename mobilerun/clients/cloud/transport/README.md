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
| `client.py` | Creates caller-owned account SDK clients; `use_cloud_client` can also borrow a supplied client. |
| `device_flow.py` | Device authorization and session access. |
| `presigned_transfer.py` | Raw transfer clients for signed URLs. |
| `error_mapper.py` | Maps cloud errors into framework errors. |
| `request_options.py` | Request option TypedDicts. |

See [cloud clients](../README.md) and [clients](../../README.md).
