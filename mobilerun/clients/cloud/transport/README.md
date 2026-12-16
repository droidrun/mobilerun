# Cloud transport

**Purpose:** Shared account SDK, authorization, HTTP transfer, request options, and cloud error mapping.

**Example:**

```python
from mobilerun.clients.cloud.transport.client import cloud_client

async with cloud_client() as client:
    ...
```

`core_session()` is an async context manager. It creates a guarded SDK client,
passes it to core, and closes both when the context exits. Connected-device
requests use that SDK client's timeout and retry settings, subject to core's
operation-specific overrides:

```python
from mobilerun.clients.cloud.transport.client import core_session

async with core_session() as run:
    phones = await run.list_cloud_devices()
```

**Files:**

| File | Purpose |
| --- | --- |
| `client.py` | Creates caller-owned account SDK clients and authenticated core sessions. |
| `device_flow.py` | Device authorization and session access. |
| `presigned_transfer.py` | Raw transfer clients for signed URLs. |
| `error_mapper.py` | Maps cloud errors into framework errors. |
| `request_options.py` | Request option TypedDicts. |

See [cloud clients](../README.md) and [clients](../../README.md).
