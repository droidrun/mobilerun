# Billing utilities

`retry.py` provides `with_billing_retry()` for a single operation whose billing
check runs before all side effects. It retries once, after explicit or terminal
consent, and returns the result and effective mode.

```python
result, mode = await with_billing_retry(operation, "included")
```

| File | Purpose |
| --- | --- |
| `retry.py` | Retry once after approval and return the effective billing mode. |

See [cloud billing policy](../../clients/cloud/README.md#billing).
