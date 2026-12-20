"""Explicit cloud number attachment and link ownership, without a transport."""

import asyncio
import json
import traceback
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError

import mobilerun.cli.phone_number as group
from mobilerun.core.phone_number import cloud
from mobilerun.errors import CloudConflict, CloudDeviceNotFound, ExtensionNotSupported
from mobilerun.errors.cloud import NumberAttachmentConflict
from tests.support.devices import FakeDriver, fake_device


class PhoneNumbers:
    def __init__(self, current=None, *, telephony=True):
        self.current = current
        self.telephony = telephony
        self.writes = []
        self.failure = None
        self.client = NS(
            devices=NS(number=self, retrieve_capabilities=self.capabilities),
            numbers=NS(
                retrieve=self.retrieve_number, delete=self.delete, create=self.create
            ),
        )

    async def capabilities(self, device_id):
        assert device_id == "phone"
        return NS(capabilities=NS(telephony=self.telephony))

    async def retrieve(self, device_id):
        assert device_id == "phone"
        return NS(
            binding=(
                NS(number_id=self.current, phone_number="+15555550123")
                if self.current
                else None
            )
        )

    async def bind(self, device_id, *, number_id):
        assert device_id == "phone" and self.current is None
        self.writes.append(("attach", number_id))
        if self.failure is not None and number_id == "new":
            raise self.failure
        self.current = number_id
        return await self.retrieve(device_id)

    async def unbind(self, device_id):
        assert device_id == "phone"
        self.writes.append(("detach", self.current))
        self.current = None

    async def retrieve_number(self, number_id, **kwargs):
        return NS(
            data=NS(
                device_binding=(
                    NS(device_id="phone") if number_id == self.current else None
                ),
                phone_number="+15555550123",
                state="active",
                checkout_url=None,
            )
        )

    async def delete(self, number_id, **kwargs):
        self.writes.append(("release", number_id))

    async def create(self, **kwargs):
        self.writes.append(("purchase", None))
        return NS(data=NS(number_id="new", state="active", checkout_url=None))


@pytest.fixture
def phone(monkeypatch):
    driver = FakeDriver(device_id="phone")
    device = fake_device(driver=driver)
    # The shared fake is a caller driver, not core's optional real CloudDriver.
    info = device.info()
    monkeypatch.setattr(device, "info", lambda: replace(info, backend="cloud"))
    yield device
    assert driver.calls == []


def test_attach_and_detach_update_the_server(phone):
    async def run():
        sdk = PhoneNumbers()
        client = sdk.client
        await cloud.attach("new", phone, client=client)
        assert sdk.current == "new"
        assert await cloud.detach("new", device_id="phone", client=client) is True
        assert sdk.current is None
        assert sdk.writes == [("attach", "new"), ("detach", "new")]

    asyncio.run(run())


def test_attach_and_detach_close_owned_clients(phone, monkeypatch):
    from mobilerun.clients.cloud.transport import client as transport

    sdk = PhoneNumbers()
    events = []

    @asynccontextmanager
    async def open_client(api_key, base_url):
        assert api_key is None and base_url is None
        events.append("open")
        try:
            yield sdk.client
        finally:
            events.append("close")

    monkeypatch.setattr(transport, "cloud_client", open_client)

    async def run():
        client = None
        await cloud.attach("new", phone, client=client)
        assert await cloud.detach("new", device_id="phone", client=client) is True

    asyncio.run(run())
    assert sdk.writes == [("attach", "new"), ("detach", "new")]
    assert events == ["open", "close", "open", "close"]


def test_occupied_phone_requires_explicit_replace(phone, caplog):
    async def run():
        sdk = PhoneNumbers("old")
        client = sdk.client
        with pytest.raises(NumberAttachmentConflict, match="already has") as caught:
            await cloud.attach("new", phone, client=client)
        assert "+15555550123" not in str(caught.value) + caplog.text
        assert sdk.current == "old" and sdk.writes == []
        await cloud.attach("new", phone, client=client, replace=True)
        assert sdk.current == "new"
        assert sdk.writes == [("detach", "old"), ("attach", "new")]

    asyncio.run(run())


def test_existing_link_is_borrowed(phone):
    async def run():
        sdk = PhoneNumbers("new")
        client = sdk.client
        assert not await cloud.attach("new", phone, client=client)
        assert sdk.current == "new" and sdk.writes == []

    asyncio.run(run())


def test_detach_is_idempotent_and_never_releases_the_number(phone):
    async def run():
        sdk = PhoneNumbers()
        client = sdk.client
        assert await cloud.attach("new", phone, client=client)
        assert await cloud.detach("new", device_id="phone", client=client)
        assert not await cloud.detach("new", device_id="phone", client=client)
        assert sdk.current is None
        assert sdk.writes == [("attach", "new"), ("detach", "new")]

    asyncio.run(run())


def test_detach_does_not_clear_someone_elses_number(phone):
    async def run():
        sdk = PhoneNumbers()
        client = sdk.client
        await cloud.attach("new", phone, client=client)
        sdk.current = "other"
        assert await cloud.detach("new", device_id="phone", client=client) is False
        assert sdk.current == "other"
        assert sdk.writes == [("attach", "new")]

    asyncio.run(run())


def test_local_device_rejected_before_telephony_requests():
    async def run():
        client = object()
        with pytest.raises(ExtensionNotSupported, match="cloud telephony"):
            await cloud.attach("new", fake_device(), client=client)

    asyncio.run(run())


def test_missing_phone_in_capabilities_preflight_is_a_device_error(phone):
    async def run():
        sdk = PhoneNumbers()

        async def missing(device_id):
            raise APIStatusError(
                "private response",
                response=httpx.Response(
                    404, request=httpx.Request("GET", "https://example.invalid")
                ),
                body=None,
            )

        sdk.client.devices.retrieve_capabilities = missing
        client = sdk.client
        with pytest.raises(CloudDeviceNotFound) as caught:
            await cloud.attach("new", phone, client=client)
        assert caught.value.status == 404
        assert caught.value.operation == "Retrieve cloud phone capabilities"
        assert caught.value.__cause__ is None and caught.value.__context__ is None
        assert sdk.writes == []

    asyncio.run(run())


def test_rejected_replacement_restores_the_displaced_number(phone):
    async def run():
        sdk = PhoneNumbers("old")
        canary = "PRIVATE-TELEPHONY-RESPONSE"
        sdk.failure = APIStatusError(
            canary,
            response=httpx.Response(
                409,
                request=httpx.Request("POST", "https://example.invalid"),
                headers={"x-request-id": "support-id"},
            ),
            body={"detail": canary},
        )
        client = sdk.client
        with pytest.raises(CloudConflict) as caught:
            await cloud.attach("new", phone, client=client, replace=True)
        error = caught.value
        assert error.status == 409
        assert error.operation == "Bind phone number"
        assert error.request_id is None and "support-id" not in str(error)
        assert error.__cause__ is None and error.__context__ is None
        assert canary not in "".join(traceback.format_exception(error))
        assert sdk.current == "old"
        assert sdk.writes == [("detach", "old"), ("attach", "new"), ("attach", "old")]

    asyncio.run(run())


def test_cancelled_replacement_does_not_replay_a_write(phone):
    async def run():
        sdk = PhoneNumbers("old")
        sdk.failure = asyncio.CancelledError()
        client = sdk.client
        with pytest.raises(asyncio.CancelledError):
            await cloud.attach("new", phone, client=client, replace=True)
        assert sdk.writes == [("detach", "old"), ("attach", "new")]

    asyncio.run(run())


def test_cli_attachment_and_detachment_without_ui_or_prompt(monkeypatch):
    sdk = PhoneNumbers()
    monkeypatch.setattr(group, "cloud_client", lambda **kwargs: nullcontext(sdk.client))
    runner = CliRunner()
    result = runner.invoke(group.number, ["bind", "new", "phone", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": "new",
        "device_id": "phone",
        "number_id": "new",
        "status": "bound",
    }
    result = runner.invoke(group.number, ["unbind", "new", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [{"id": "new", "status": "unbound"}]
    assert sdk.writes == [("attach", "new"), ("detach", "new")]


def test_extension_attach_and_detach_update_the_server(phone):
    async def run():
        sdk = PhoneNumbers()
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        await number.attach(phone)
        assert number.device_id == "phone" and sdk.current == "new"
        assert await number.detach() is True
        assert number.device_id is None and sdk.current is None
        await number.close()
        assert sdk.writes == [("attach", "new"), ("detach", "new")]

    asyncio.run(run())


def test_extension_occupied_phone_requires_explicit_replace(phone, caplog):
    async def run():
        sdk = PhoneNumbers("old")
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        with pytest.raises(NumberAttachmentConflict, match="already has") as caught:
            await number.attach(phone)
        assert "+15555550123" not in str(caught.value) + caplog.text
        assert sdk.current == "old" and sdk.writes == []
        await number.attach(phone, replace=True)
        assert sdk.current == "new"
        assert sdk.writes == [("detach", "old"), ("attach", "new")]

    asyncio.run(run())


def test_extension_close_leaves_existing_server_link_when_not_created_here(phone):
    async def run():
        sdk = PhoneNumbers("new")
        number = await cloud.CloudPhoneNumber("new", client=sdk.client)
        await number.attach(phone)
        assert number.device_id == "phone"
        await number.close()
        assert number.device_id is None
        assert sdk.current == "new" and sdk.writes == []

    asyncio.run(run())


@pytest.mark.parametrize("owned", [False, True])
def test_extension_close_only_releases_owned_number(phone, owned):
    async def run():
        sdk = PhoneNumbers()
        number = await cloud.CloudPhoneNumber(
            None if owned else "new", client=sdk.client
        )
        await number.attach(phone)
        await number.close()
        await number.close()
        assert sdk.current is None
        assert sdk.writes == ([("purchase", None)] if owned else []) + [
            ("attach", "new"),
            ("detach", "new"),
        ] + ([("release", "new")] if owned else [])

    asyncio.run(run())


def test_extension_detach_does_not_clear_someone_elses_number(phone):
    async def run():
        sdk = PhoneNumbers()
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        await number.attach(phone)
        sdk.current = "other"
        assert await number.detach() is False
        assert number.device_id is None and sdk.current == "other"
        assert sdk.writes == [("attach", "new")]

    asyncio.run(run())


def test_extension_local_device_rejected_before_telephony_requests():
    async def run():
        number = cloud.CloudPhoneNumber("new", client=object())
        with pytest.raises(ExtensionNotSupported, match="cloud telephony"):
            await number.attach(fake_device())

    asyncio.run(run())


def test_extension_missing_phone_in_capabilities_preflight_is_a_device_error(phone):
    async def run():
        sdk = PhoneNumbers()

        async def missing(device_id):
            raise APIStatusError(
                "private response",
                response=httpx.Response(
                    404, request=httpx.Request("GET", "https://example.invalid")
                ),
                body=None,
            )

        sdk.client.devices.retrieve_capabilities = missing
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        with pytest.raises(CloudDeviceNotFound) as caught:
            await number.attach(phone)
        assert caught.value.status == 404
        assert caught.value.operation == "Retrieve cloud phone capabilities"
        assert caught.value.__cause__ is None and caught.value.__context__ is None
        assert sdk.writes == []

    asyncio.run(run())


def test_extension_rejected_replacement_restores_the_displaced_number(phone):
    async def run():
        sdk = PhoneNumbers("old")
        canary = "PRIVATE-TELEPHONY-RESPONSE"
        sdk.failure = APIStatusError(
            canary,
            response=httpx.Response(
                409,
                request=httpx.Request("POST", "https://example.invalid"),
                headers={"x-request-id": "support-id"},
            ),
            body={"detail": canary},
        )
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        with pytest.raises(CloudConflict) as caught:
            await number.attach(phone, replace=True)
        error = caught.value
        assert error.status == 409
        assert error.operation == "Bind phone number"
        assert error.request_id is None and "support-id" not in str(error)
        assert error.__cause__ is None and error.__context__ is None
        assert canary not in "".join(traceback.format_exception(error))
        assert sdk.current == "old"
        assert sdk.writes == [("detach", "old"), ("attach", "new"), ("attach", "old")]

    asyncio.run(run())


def test_extension_cancelled_replacement_does_not_replay_a_write(phone):
    async def run():
        sdk = PhoneNumbers("old")
        sdk.failure = asyncio.CancelledError()
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        with pytest.raises(asyncio.CancelledError):
            await number.attach(phone, replace=True)
        await number.close()
        assert sdk.writes == [("detach", "old"), ("attach", "new")]

    asyncio.run(run())


def test_close_can_retry_binding_read_before_unbind(phone, monkeypatch):
    from unittest.mock import AsyncMock

    async def run():
        sdk = PhoneNumbers()
        number = cloud.CloudPhoneNumber("new", client=sdk.client)
        await number.attach(phone)
        with monkeypatch.context() as patch:
            patch.setattr(sdk, "retrieve", AsyncMock(side_effect=TimeoutError))
            with pytest.raises(TimeoutError):
                await number.close()
        await number.close()
        assert sdk.writes == [("attach", "new"), ("detach", "new")]

    asyncio.run(run())
