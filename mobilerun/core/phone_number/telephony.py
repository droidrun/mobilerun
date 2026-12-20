"""Explicit host actions for existing numbers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from mobilerun_core import Device
from mobilerun_sdk import APIError
from mobilerun_sdk.types import NumberRetrieveResponse

from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, use_cloud_client
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.config.settings import get_settings
from mobilerun.core.phone_number.messages import to_sms
from mobilerun.errors import (
    CloudError,
    ExtensionNotSupported,
)
from mobilerun.errors.cloud import CloudAPIError, NumberAttachmentConflict
from mobilerun.models import SmsMessage
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.tools.dispatch import authorize_tool

logger = logging.getLogger("mobilerun.core.phone_number.cloud")
_T = TypeVar("_T")


async def wait_ready(
    number_id: str,
    *,
    timeout: float | None = None,
    client: AsyncMobilerun | None = None,
) -> NumberRetrieveResponse:
    """Wait for GET number data.state=active; payment is never handled here."""
    return await wait_for_activation(
        number_id, timeout, Numbers(client=client).retrieve
    )


async def wait_for_activation(
    number_id: str,
    timeout: float | None,
    retrieve: Callable[[str], Awaitable[NumberRetrieveResponse]],
) -> NumberRetrieveResponse:
    timeout = (
        get_settings().MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS
        if timeout is None
        else timeout
    )
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    loop = asyncio.get_running_loop()
    started = loop.time()
    state = "unknown"
    try:
        async with asyncio.timeout(timeout):
            while True:
                result = await retrieve(number_id)
                state = result.data.state
                logger.debug(
                    "Number %s readiness state=%s elapsed=%.1fs",
                    number_id,
                    state,
                    loop.time() - started,
                )
                if state == "active":
                    return result
                if state != "provisioning":
                    raise CloudError(code="number_unready", status=state)
                await asyncio.sleep(2)
    except TimeoutError as exc:
        raise TimeoutError(
            f"Number {number_id} did not become active within {timeout:g}s; last state={state}"
        ) from exc


async def send(
    number_id: str, to: str, text: str, *, client: AsyncMobilerun | None = None
) -> SmsMessage:
    """Send an SMS message to a phone number."""
    label = "extensions.phone_number_send"
    authorize_tool(ToolCallInfo(label, label))
    response = await account_call(Numbers(client=client).send(number_id, to, text))
    return to_sms(response)


async def _telephony_request(request: Awaitable[_T], operation: str) -> _T:
    try:
        return await request
    except APIError as exc:
        failure = CloudErrorMapper.from_exception(exc, label=operation, device=True)
    raise failure from None


async def attach(
    number_id: str,
    device: Device | str,
    *,
    replace: bool = False,
    client: AsyncMobilerun | None = None,
) -> bool:
    """Return whether this call created the link. A matching existing link stays borrowed."""
    device_id = device if isinstance(device, str) else cloud_device_id(device)
    created, _ = await attach_number(number_id, device_id, replace, client)
    return created


def cloud_device_id(device: Device) -> str:
    info = device.info()
    if info.backend != "cloud" or not info.id:
        raise ExtensionNotSupported("This device does not support cloud telephony")
    return info.id


async def attach_number(
    number_id: str,
    device_id: str,
    replace: bool,
    client: AsyncMobilerun | None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[bool, str | None]:
    async with use_cloud_client(client, api_key, base_url) as client:
        capabilities = await _telephony_request(
            client.devices.retrieve_capabilities(device_id),
            "Retrieve cloud phone capabilities",
        )
        if not capabilities.capabilities.telephony:
            raise ExtensionNotSupported("This device does not support cloud telephony")
        number = client.devices.number
        current = (
            await _telephony_request(
                number.retrieve(device_id), "Retrieve phone number binding"
            )
        ).binding
        if current is not None:
            if current.number_id == number_id:
                return False, current.phone_number
            if not replace:
                raise NumberAttachmentConflict(
                    operation="Bind phone number", status=409
                )
            await _telephony_request(number.unbind(device_id), "Unbind phone number")
        try:
            result = await _telephony_request(
                number.bind(device_id, number_id=number_id), "Bind phone number"
            )
        except CloudAPIError as exc:
            # The SDK has no atomic replace. Compensate only after a definite
            # rejection, and only if the displaced slot is still empty.
            if current is not None and exc.status in {400, 404, 409, 422}:
                try:
                    if (
                        await _telephony_request(
                            number.retrieve(device_id),
                            "Retrieve phone number binding",
                        )
                    ).binding is None:
                        await _telephony_request(
                            number.bind(device_id, number_id=current.number_id),
                            "Bind phone number",
                        )
                except Exception:
                    exc.add_note(
                        "The previous number could not be restored; check the phone's current attachment."
                    )
            raise
    return True, result.binding.phone_number if result.binding else None


async def detach(
    number_id: str,
    *,
    device_id: str | None = None,
    client: AsyncMobilerun | None = None,
) -> bool:
    """Remove only a matching link, looking up the current phone if unspecified."""
    async with use_cloud_client(client, None, None) as client:
        return await detach_number(number_id, device_id, client)


async def detach_number(
    number_id: str,
    device_id: str | None,
    client: AsyncMobilerun,
    forget: Callable[[], None] | None = None,
) -> bool:
    if device_id is None:
        data = (await Numbers(client=client).retrieve(number_id)).data
        if data.device_binding is not None:
            device_id = data.device_binding.device_id
    if device_id is None:
        if forget is not None:
            forget()
        return False
    number = client.devices.number
    current = (
        await _telephony_request(
            number.retrieve(device_id), "Retrieve phone number binding"
        )
    ).binding
    # Keep ownership if a read failed, but never replay an ambiguous write on close.
    if forget is not None:
        forget()
    if current is None or current.number_id != number_id:
        return False
    await _telephony_request(number.unbind(device_id), "Unbind phone number")
    return True
