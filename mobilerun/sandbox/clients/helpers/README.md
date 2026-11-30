# Transport helpers

Shared support for the [sandbox SDK resource adapters](../README.md). For a
read, `async with sdk_context(billing, client, "List flows") as sdk` opens or
borrows an SDK client and translates failures with that operation name.

| File | Role |
| --- | --- |
| `transport.py` | Client lifetime, paged records, and SDK-to-JSON encoding. |
