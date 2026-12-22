"""Offline proxy picker and checkout validation regressions."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import click
import pytest

from mobilerun.cli.base import choices
from mobilerun.errors import InvalidParameter
from mobilerun.utils.checkout.presentation import checkout_callback
from tests.support.async_listing import listing_mock


def test_create_proxy_choices_exclude_unusable_states(monkeypatch):
    states = ("active", "cancelling", "pending_payment", "ended", "error")
    items = [
        SimpleNamespace(id=s, country="de", status=s, type="mobile") for s in states
    ]
    listing = listing_mock(items)

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(proxies=SimpleNamespace(list=listing))

    monkeypatch.setattr(choices, "open_client", open_client)
    ctx = click.Context(click.Command("test"))
    assert [item.value for item in choices.proxies(ctx, usable_only=True)] == [
        "active",
        "cancelling",
    ]
    assert [item.value for item in choices.proxies(ctx)] == list(states)


@pytest.mark.parametrize(
    "mode,callback",
    [("secret-canary", None), ("error", "not-callable"), ("print", lambda _: None)],
)
def test_checkout_validation_is_safe(mode, callback):
    with pytest.raises(InvalidParameter) as exc:
        checkout_callback(mode, callback)
    assert "secret-canary" not in str(exc.value)
