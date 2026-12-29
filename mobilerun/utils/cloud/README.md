# Cloud resource helpers

Use `proxy_product(row)` to return a Connect product without its credentials.
These helpers perform no network requests.

| File | Purpose |
| --- | --- |
| `errors.py` | Strip SDK exception chains and preserve known resource IDs on failures |
| `products.py` | Project Connect rows to credential-free product models |

See [cloud extensions](../../core/extensions/README.md).
