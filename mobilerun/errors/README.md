# errors/

Shared exceptions for account resources, credentials, operators, and other
framework failures. Feature packages keep their own errors. Catch native phone
failures such as `UnsupportedOperation` from `mobilerun_core.errors`.

**What belongs here / what doesn't:** Put reusable error definitions here, not recovery workflows or CLI output.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py`, `base.py` | Public exports and shared error hierarchy, including `InvalidParameter` for local input validation |
| `cloud.py` | Cloud API, authentication, checkout and proxy failures |
| `config.py` | Config loading and schema failures |
| `credentials.py` | Credential lookup, file and policy failures |
| `device.py` | OAuth device-flow login errors (account authentication) |
| `operators.py` | Operator, extension and expectation failures |
| `operator_plugins.py`, `tools.py` | Operator plugin and tool failures |
| `plugins.py` | Plugin API compatibility failures shared by the CLI and operators |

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

## Cloud error safety

Construct cloud errors with keyword diagnostic fields, for example
`CloudServiceUnavailable(operation="List SMS messages", status=503)`.
These instances render fixed message templates, known
operation labels, validated HTTP status codes and support request IDs. Raw
`status`, `detail` and other diagnostic attributes remain available for inspection;
they are not arbitrary message text. Do not put credentials in reference fields.

Use `code` for the
supported fixed remediation templates. An extension tool failure reports the
tool name without carrying a provider error message or cause. Direct service
calls do not pass through the tool boundary.

The cloud mapper recognizes credential-reference errors during task submission:
`CloudTaskCredentialInvalid` for invalid references and
`CloudTaskCredentialServiceUnavailable` when the service cannot validate them.
Missing devices and tasks both map to `CloudResourceNotFound` when the service
returns HTTP 404 without a specific code.

Stock cloud errors render a private, write-once message rather than mutable
`.args`. Hint rendering reads static class data without invoking properties.
