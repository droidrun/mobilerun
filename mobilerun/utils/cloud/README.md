# Cloud resource helpers

Internal helpers shared by the framework's cloud resource classes. They do
not open connections or depend on the resource classes.

For example, `mailbox_product(row)` returns only the mailbox ID, address, and
status, not the SDK checkout response. Use `CloudMailbox.get(id)` in caller code.

| File | Purpose |
| --- | --- |
| `errors.py` | Strip SDK exception chains and preserve known resource IDs on failures |
| `products.py` | Project account rows to credential-free product models |

See [cloud extensions](../../core/extensions/README.md#cloud-connections).
