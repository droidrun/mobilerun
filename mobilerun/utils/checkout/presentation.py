"""Explicitly opted-in checkout presentation handlers."""

import os  # Display variables indicate whether this host can open a browser.
import sys
import webbrowser
from typing import Literal

from mobilerun.errors.base import InvalidParameter
from mobilerun.models.checkout import Checkout, CheckoutCallback

CheckoutMode = Literal["error", "print", "browser"]


def print_checkout(checkout: Checkout) -> None:
    expiry = f" (expires {checkout.expires_at})" if checkout.expires_at else ""
    print(f"Complete payment: {checkout.url}{expiry}")


def browser_checkout(checkout: Checkout) -> None:
    print_checkout(checkout)
    if (
        sys.platform != "linux"
        or os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
    ):
        try:
            webbrowser.open(checkout.url)
        except (OSError, webbrowser.Error):
            pass


def checkout_callback(
    mode: CheckoutMode, callback: CheckoutCallback | None
) -> CheckoutCallback | None:
    if not isinstance(mode, str) or mode not in ("error", "print", "browser"):
        raise InvalidParameter("checkout", "use a supported value")
    if callback is not None and (not callable(callback) or mode != "error"):
        raise InvalidParameter(
            "on_checkout", "use a callback only with error checkout mode"
        )
    return (
        callback
        if mode == "error"
        else print_checkout if mode == "print" else browser_checkout
    )
