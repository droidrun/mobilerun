"""Offline contracts for bound vault, task and API-key operations."""

import asyncio
import traceback
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.resources import api_keys, secrets, tasks
from mobilerun.clients.cloud.transport import client
from mobilerun.errors import BillingError, BillingRequired, CloudPermissionDenied
from mobilerun.models.billing import Billing


def test_api_key_validation_uses_the_explicit_key_v1_path_and_call_timeout(monkeypatch):
    endpoint = AsyncMock()

    def connect(key, base_url, *, billing):
        assert (key, base_url, billing) == (
            "fake-key",
            "https://example.invalid/api/v1",
            Billing.NO_COMMERCE,
        )
        return nullcontext(NS(devices=NS(list=endpoint)))

    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://example.invalid/api/")
    monkeypatch.setenv("MOBILERUN_CLOUD_API_TIMEOUT", "1.25")
    monkeypatch.setattr(client, "cloud_client", connect)
    asyncio.run(api_keys.ApiKeys(api_key="fake-key", billing="no_commerce").validate())
    endpoint.assert_awaited_once_with(page_size=1, timeout=1.25)


def test_api_key_validation_rejects_invalid_billing_before_connection(monkeypatch):
    connect = Mock()
    monkeypatch.setattr(client, "cloud_client", connect)
    resource = api_keys.ApiKeys(api_key="fake-key", billing="no_commerce")
    with pytest.raises(BillingError):
        asyncio.run(resource.validate(billing="invalid"))
    connect.assert_not_called()


def test_bound_task_can_poll_but_cannot_submit_under_no_commerce():
    status = NS(status="running")
    submit = AsyncMock(side_effect=AssertionError("task submission spends credits"))
    resource = tasks.Tasks(
        client=NS(tasks=NS(run=submit, get_status=AsyncMock(return_value=status))),
        billing="no_commerce",
    )
    assert asyncio.run(resource.status("task-id")) is status
    with pytest.raises(BillingRequired, match="requires billing='paid'"):
        asyncio.run(resource.run(device_id="phone", task="do not submit"))
    submit.assert_not_awaited()


def test_bound_vault_write_drops_the_original_sdk_exception():
    canary = "private-vault-write-test-value"
    request = httpx.Request("PATCH", "https://example.invalid")
    error = APIStatusError(
        canary, response=httpx.Response(403, request=request), body={"echo": canary}
    )
    endpoint = AsyncMock(side_effect=error)
    resource = secrets.Vault(
        client=NS(
            credentials=NS(packages=NS(credentials=NS(fields=NS(update=endpoint))))
        ),
        billing="no_commerce",
    )
    with pytest.raises(CloudPermissionDenied) as raised:
        asyncio.run(resource.update("pkg", "login", "password", canary))
    assert raised.value.__cause__ is raised.value.__context__ is None
    assert canary not in "".join(traceback.format_exception(raised.value))
