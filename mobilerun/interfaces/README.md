# Service interfaces

Import service Protocols from `mobilerun.interfaces` to type code that uses a
service without constructing or owning it. Implementations need not inherit
from these Protocols. Construct, bind, and close resources outside this API.
Use the `Mailbox` and `PhoneNumber` Protocols here for caller annotations.
Subclass [`mobilerun.core.mailbox.Mailbox`](../core/mailbox/README.md) or
[`mobilerun.core.phone_number.PhoneNumber`](../core/phone_number/README.md)
to implement a framework extension with the matching operator context and
lifecycle. The cloud implementations are examples of those subclasses.

The package exports `Mailbox`, `PhoneNumber`, `Credentials`, `Proxy`,
`Webhooks`, `AI`, `Tasks`, and `CloudTasks` (cloud task operator contract with
per-call `billing`). A mailbox address can be `None` before it is
resolved. SMS methods retain the public SDK response types for static typing;
the declarations do not import the SDK at runtime. `Credentials` exposes only
metadata and protected typing, not raw values or storage hooks. The `AI`
contract likewise does not import OpenAI at runtime and has no built-in
implementation. Never put the AI API key in logs or representations.

Architecture tests check the declared methods, async behavior, and signatures
against the built-in implementations. AI is checked as a declaration only.

## Quick example

Accept a mailbox supplied by the caller; this function does not open or close it.

```python
from mobilerun.interfaces import Mailbox

async def read_sign_in_code(mailbox: Mailbox) -> str:
    return await mailbox.wait_for_code(timeout=30)
```

Calling this function with a real mailbox waits for an incoming message.

## Files

| Files | Contracts |
| --- | --- |
| `__init__.py` | Public imports |
| `mailbox.py`, `phone_number.py` | Verification codes and SMS |
| `credentials.py`, `proxy.py`, `webhooks.py` | Credential access, proxy status, and webhook management |
| `ai.py`, `tasks.py` | AI client access and device task execution |

See the [core package guide](../core/README.md) for the resource implementations.
