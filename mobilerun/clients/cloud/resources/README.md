# Cloud resource adapters

**Purpose:** Framework adapters for cloud account resources. Shared connection ownership and error mapping live alongside these adapters.

**Read-only example:**

```python
from mobilerun.clients.cloud.resources.numbers import Numbers

countries = await Numbers().countries()
```

**Files:**

| File | Purpose |
| --- | --- |
| `base.py` | `CloudResource` binds connection settings and maps SDK errors. |
| `api_keys.py` | Validates account API keys. |
| `identity.py` | Resolves the current credential's workspace identity. |
| `mailboxes.py` | Manages account mailboxes and messages. |
| `numbers.py` | Manages phone numbers and SMS. |
| `proxies.py` | Manages account Connect proxies. |
| `secrets.py` | Manages vault credentials; `Vault.validate_fields` checks a credential before a multi-request write. |
| `tasks.py` | Submits jobs and retrieves task results. |

See [cloud clients](../README.md) and [clients](../../README.md).
Cloud API keys determine access. Mailbox and number creation accept
`billing_preference="included"` (included quota first, then rent),
`"included_only"` (never rent), or `"rent"` (always rent). When omitted, the
server chooses the default. API-owned limits and values are validated by the API;
HTTP 400/422 responses can include its reason.
