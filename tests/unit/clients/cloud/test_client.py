"""Borrowed SDK clients retain their connection settings and ownership."""

import warnings
from unittest.mock import patch

import pytest
from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.resources.base import CloudResource


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("api_key", "base_url"),
    [
        (None, None),
        ("", None),
        (None, ""),
        ("ignored-key", "https://ignored.invalid"),
    ],
)
async def test_borrowed_client_takes_priority(
    api_key: str | None, base_url: str | None
) -> None:
    async with AsyncMobilerun(api_key="fixture") as sdk:
        with (
            patch("mobilerun.clients.cloud.transport.client.cloud_client") as factory,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always", DeprecationWarning)
            resource = CloudResource(client=sdk, api_key=api_key, base_url=base_url)
            for _ in range(2):
                async with resource._request("test") as borrowed:
                    assert borrowed is sdk
        factory.assert_not_called()
        assert not sdk.is_closed()

    if api_key is None and base_url is None:
        assert not caught
        return
    (warning,) = caught
    assert warning.category is DeprecationWarning
    assert "client" in str(warning.message)
    assert "ignored-key" not in str(warning.message)
    assert "ignored.invalid" not in str(warning.message)
