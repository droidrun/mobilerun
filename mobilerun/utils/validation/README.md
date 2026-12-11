# Resource input validation

Shared checks for resource identifiers and local timeouts. API-owned limits and
values are validated by the server.

```python
from mobilerun.utils.validation import validate_id

validate_id("mailbox-123", "mailbox_id")
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Validation exports. |
| `resources.py` | Shared input checks. |

See [shared utilities](../README.md) and [cloud resource adapters](../../clients/cloud/resources/README.md).
