# errors/

Shared exceptions for account resources, credentials and other
framework failures. Feature packages keep their own errors. Catch native phone
failures such as `UnsupportedOperation` from `mobilerun_core.errors`.

**What belongs here / what doesn't:** Put reusable error definitions here, not recovery workflows or CLI output.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py`, `base.py` | Public exports and shared error hierarchy, including `InvalidParameter` for local input validation |
| `payment_required.py` | Actionable payment and checkout details |
| `payment_outcome_unknown.py` | Resumable error when checkout cannot determine payment state |
| `config.py` | Config loading and schema failures |
| `consent.py` | Missing consent for a CLI action |
| `credentials.py` | Credential lookup, file and policy failures |
| `device.py` | OAuth device-flow login errors (account authentication) |
| `tools.py` | Invocation errors handled by mailbox and phone-number CLI commands |
| `plugins.py` | Plugin API compatibility failures |

## Quick example

```python
from mobilerun_core import AsyncDevice
from mobilerun_core.errors import UnsupportedOperation

async def read_locale(phone: AsyncDevice) -> str | None:
    try:
        return await phone.get_locale()
    except UnsupportedOperation:
        return None
```

See [diagnostics](../diagnostics/README.md).

**Depends on / used by:** Uses standard exception types; used across shared packages and features.

## Cloud errors

SDK errors pass through unchanged. Framework errors describe failures detected
by framework logic. Agent execution and operator plugin errors live in
`mobilerun-agents`.

`PaymentOutcomeUnknown` provides `resource_id` and `wait_until_paid()` for a
purchase whose payment state needs checking. Keep the original run open when
resuming; check the account before releasing the resource.
