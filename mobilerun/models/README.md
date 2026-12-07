# models/

Shared framework values for account resources, billing, credentials, tasks and recordings.
Feature packages keep their own models. Get phone values such as `Element`,
`Observation`, `InstalledApp`, `FileEntry`, `Location` and `ProxyStatus` from
`mobilerun_core`, not from framework models.

## Files

| File | Purpose |
| --- | --- |
| `apps.py`, `files.py` | Account library apps and files, not phone-side values. |
| `billing.py`, `checkout.py` | Account billing, allocation plans and payment state. For cloud phone plans use `mobilerun_core.CloudPlan`. |
| `cloud_task.py`, `context.py`, `results.py` | Cloud task inputs and references, extension context and typed results. |
| `credentials.py` | Credential records, public metadata and host masking/approval rules. |
| `proxy.py` | Account proxy product metadata. |
| `recording.py` | [Run metadata, actions and evidence](../core/runs/README.md) using schema 2. |
| `screen/` | [Model-facing screen values](screen/README.md); core owns native observations. |
| `sms.py` | Immutable SMS message data returned by phone-number services. |
| `tool_call.py` | Extension call metadata. |
| `webhooks.py` | Endpoint metadata with masked URLs and signing secrets. |

```python
from mobilerun.models import Billing

billing = Billing.INCLUDED
```

See [configuration](../config/README.md).

**Depends on / used by:** Python dataclasses, enums and Pydantic; used by cloud clients, recording and agent code.
