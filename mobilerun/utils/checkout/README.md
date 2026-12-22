# Checkout presentation

Explicitly opt in to printing a checkout URL or opening it in a browser.
`presentation.py` builds a callback; it does not purchase, poll, or cancel
anything. Pass `checkout_callback("print", None)` to a caller that accepts an
`on_checkout` callback to print the URL (which may be sensitive).
CLI JSON mode suppresses the built-in print and browser callbacks and returns
the payment requirement instead. Treat checkout URLs as sensitive.
The `CheckoutMode` type lives in `mobilerun.models.checkout`.

```python
from mobilerun.utils.checkout.presentation import checkout_callback

callback = checkout_callback("error", None)  # Never print or launch a browser.
```

| File | Purpose |
| --- | --- |
| `presentation.py` | Choose how a purchase exposes its checkout URL. |

See [cloud account checkout](../../clients/cloud/README.md) for payment behavior.

`preserve_purchase.py` attaches recovery details to errors after an allocation.
