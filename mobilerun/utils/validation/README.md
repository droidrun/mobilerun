# Resource input validation

Shared checks for resource identifiers, supported values, positive numbers and
allocation preferences. Invalid inputs raise `InvalidParameter` before a request.

```python
from mobilerun.utils.validation import validate_id

validate_id("mailbox-123", "mailbox_id")
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Validation exports. |
| `resources.py` | Shared input checks. |
| `allocation.py` | Resource allocation preference validation. |

See [shared utilities](../README.md) and [cloud resource adapters](../../clients/cloud/resources/README.md).
