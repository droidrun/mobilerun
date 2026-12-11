"""Identity lookup stays within the borrowed SDK and returns no credential."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mobilerun.core.workspace import Workspace


def test_info_returns_identity_of_calling_credential():
    me = AsyncMock(
        return_value=SimpleNamespace(
            owner_id="owner-1",
            user_id="user-1",
            auth_method="api_key",
            api_key_id="key-1",
        )
    )
    info = asyncio.run(
        Workspace(client=SimpleNamespace(identity=SimpleNamespace(me=me))).info()
    )
    assert info.owner_id == "owner-1"
    assert info.user_id == "user-1"
    assert info.auth_method == "api_key"
    assert info.api_key_id == "key-1"
