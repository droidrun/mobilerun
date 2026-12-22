"""Framework integration with core workspace and saved authentication."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import AsyncMobilerun
from pydantic import SecretStr

from mobilerun.clients.local.login_store import LoginStore


def test_list_apps_borrows_header_authenticated_sdk_without_login(monkeypatch):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(LoginStore, "resolve_api_key", lambda self: None)
    listing = AsyncMock(
        return_value=SimpleNamespace(
            items=[], pagination=SimpleNamespace(has_next=False)
        )
    )
    sdk = SimpleNamespace(
        api_key=None,
        default_headers={"Authorization": "Bearer test"},
        apps=SimpleNamespace(list=listing),
    )

    async def run():
        async with AsyncMobilerun(client=sdk) as session:
            return await session.workspace.list_apps()

    result = asyncio.run(run())
    assert result == []
    listing.assert_awaited_once_with(page=1, page_size=100)


def test_canonical_api_key_only_and_saved_login_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = LoginStore(tmp_path / "login.json")
    store.save({"api_key": "saved"})
    monkeypatch.setenv("MOBILERUN_CLOUD_API_KEY", "obsolete")
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    assert store.resolve_api_key() == SecretStr("saved")
    monkeypatch.setenv("MOBILERUN_API_KEY", "canonical")
    assert store.resolve_api_key() == SecretStr("canonical")
