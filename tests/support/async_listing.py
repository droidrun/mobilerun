"""Test doubles for Core listing methods."""

from unittest.mock import Mock


async def iterate(items):
    for item in items:
        yield item


def listing_mock(items=()):
    listing = Mock(return_value=items)
    listing.side_effect = lambda *args, **kwargs: iterate(listing.return_value)
    return listing
