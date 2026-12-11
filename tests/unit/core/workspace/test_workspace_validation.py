"""Workspace input validation tests."""

import asyncio

import pytest

from mobilerun.core.workspace import Workspace
from mobilerun.errors.base import InvalidParameter


@pytest.mark.parametrize(
    "method", ["get_app", "delete_app", "delete_file", "download_file"]
)
def test_blank_id_rejected_before_client(method):
    with pytest.raises(InvalidParameter):
        asyncio.run(getattr(Workspace(client=object()), method)("  "))


@pytest.mark.parametrize("method", ["upload_file", "upload_app"])
def test_invalid_local_path_rejected(method):
    with pytest.raises(InvalidParameter):
        asyncio.run(getattr(Workspace(client=object()), method)(None))
