# Cloud resource helpers

Use `proxy_product(row)` to return a Connect product without its credentials.
The projection does no I/O. `account_call` awaits a caller-supplied operation
and strips the exception chain from mapped cloud errors.

| File | Purpose |
| --- | --- |
| `errors.py` | Strip SDK exception chains and preserve known resource IDs on failures |
| `products.py` | Project Connect rows to credential-free product models |

See [cloud extensions](../../core/extensions/README.md).
