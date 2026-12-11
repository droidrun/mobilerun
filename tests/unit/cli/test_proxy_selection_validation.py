"""Offline proxy picker and checkout validation regressions."""

from asyncio import run
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest

from mobilerun.cli.base import choices
from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.errors import InvalidParameter
from mobilerun.utils.checkout.presentation import checkout_callback


def test_create_proxy_choices_exclude_unusable_states(monkeypatch):
    items = [
        SimpleNamespace(id=s, country="de", status=s, type="mobile")
        for s in ("active", "cancelling", "pending_payment", "ended", "error")
    ]
    response = SimpleNamespace(items=items, pagination=SimpleNamespace(has_next=False))
    monkeypatch.setattr(choices.Proxies, "list", AsyncMock(return_value=response))
    ctx = click.Context(click.Command("test"))
    assert {item.value for item in choices.proxies(ctx, usable_only=True)} == {
        "active",
        "cancelling",
    }
    assert len(choices.proxies(ctx)) == 5


@pytest.mark.parametrize(
    "mode,callback",
    [("secret-canary", None), ("error", "not-callable"), ("print", lambda _: None)],
)
def test_checkout_validation_is_safe(mode, callback):
    with pytest.raises(InvalidParameter) as exc:
        checkout_callback(mode, callback)
    assert "secret-canary" not in str(exc.value)


def test_catalogue_reads_all_pages_from_borrowed_sdk():
    country = SimpleNamespace(code="de", name="Germany", proxy_types=["mobile"])
    listing = AsyncMock(
        side_effect=[
            SimpleNamespace(items=[country], pagination=SimpleNamespace(has_next=True)),
            SimpleNamespace(
                items=[country], pagination=SimpleNamespace(has_next=False)
            ),
        ]
    )
    sdk = SimpleNamespace(
        connect=SimpleNamespace(countries=SimpleNamespace(list=listing))
    )
    assert run(Proxies(client=sdk).countries("mobile")) == [country, country]
    assert listing.await_count == 2
