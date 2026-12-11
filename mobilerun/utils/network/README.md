# Network utilities

`quiet.py` provides `quiet_transport_logs()` for operations that handle private
URLs or headers. The context leaves diagnostics in concurrent tasks alone.

```python
with quiet_transport_logs():
    response = await client.get(url)
```

| File | Purpose |
| --- | --- |
| `quiet.py` | Scope transport log filtering to the current task. |

See [signed transfers and OAuth](../../clients/cloud/README.md).
