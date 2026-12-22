# models/

Shared framework values for account resources, credentials and screens.
Feature packages keep their own models. Get phone values such as `Element`,
`Observation`, `InstalledApp`, `FileEntry`, `Location` and `ProxyStatus` from
`mobilerun_core`, not from framework models.

## Files

| File | Purpose |
| --- | --- |
| `apps.py`, `files.py` | Account library apps and files, not phone-side values. |
| `auth.py` | OAuth device authorization response. |
| `billing.py` | CLI billing metadata and cloud phone plans. |
| `checkout.py` | Checkout state and presentation mode. |
| `cli.py` | Interactive selections and command callable types. |
| `paths.py` | Local store path and availability. |
| `credentials.py` | Credential records and public metadata. |
| `diagnostics.py` | Diagnostic results and comparable version tuples. |
| `logging.py` | Logging levels, settings protocol and record data. |
| `proxy.py` | Account proxy product metadata. |
| `screen/` | [Model-facing screen values](screen/README.md); core owns native observations. |
| `sms.py` | Immutable SMS message data returned by phone-number services. |
| `webhooks.py` | Endpoint metadata, URLs and signing secrets. |
| `workspace_info.py` | Current credential's workspace identity. |

Use `pydantic.JsonValue` for JSON-safe values. See [configuration](../config/README.md).

**Depends on / used by:** Python dataclasses, enums and Pydantic; used by cloud clients and agent code.
