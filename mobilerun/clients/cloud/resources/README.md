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
| `base.py` | `CloudResource` binds connection settings and common input checks. |
| `api_keys.py` | Validates account API keys. |
| `mailboxes.py` | Manages account mailboxes and messages. |
| `numbers.py` | Manages phone numbers and SMS. |
| `proxies.py` | Manages account Connect proxies. |
| `secrets.py` | Manages vault credentials; `Vault.validate_fields` checks a credential before a multi-request write. |
| `tasks.py` | Submits jobs and retrieves task results. |

See [cloud clients](../README.md) and [clients](../../README.md).
Cloud API keys determine access. Mailbox and number creation accept `plan=` to
select included capacity or rental; checkout remains server-driven.
