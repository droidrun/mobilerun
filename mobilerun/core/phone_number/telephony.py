"""Explicit host actions for existing numbers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from mobilerun_core.domains.cloud import CloudClient, NumberRetrieveResponse

from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.config.settings import get_settings
from mobilerun.core.phone_number.messages import to_sms
from mobilerun.errors import CloudError
from mobilerun.models import SmsMessage
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.tools.dispatch import authorize_tool

logger = logging.getLogger("mobilerun.core.phone_number.cloud")


async def wait_ready(
    number_id: str,
    *,
    timeout: float | None = None,
    client: CloudClient | None = None,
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
    number_id: str, to: str, text: str, *, client: CloudClient | None = None
) -> SmsMessage:
    """Send an SMS message to a phone number."""
    label = "extensions.phone_number_send"
    authorize_tool(ToolCallInfo(label, label))
    response = await account_call(Numbers(client=client).send(number_id, to, text))
    return to_sms(response)
