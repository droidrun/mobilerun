"""Inbound SMS from a borrowed number, using the SDK's pager."""

from collections.abc import Awaitable, Callable
from copy import copy
from datetime import datetime, timezone
from typing import Any

from mobilerun_core.domains import PhoneNumber
from mobilerun_sdk import AsyncPhoneNumber, AsyncPhoneNumberManager, omit
from mobilerun_sdk.types.numbers.message_list_response import Item

from mobilerun.clients.cloud.resources.numbers import MessageSendResponse
from mobilerun.models import SmsMessage
from mobilerun.utils import codes
from mobilerun.utils.timestamps import to_api_timestamp


def bind_number(number: Any, identifier: str) -> PhoneNumber:
    """Give the SDK pager a private owner while preserving the binding's loop."""
    if isinstance(number, AsyncPhoneNumber):
        return AsyncPhoneNumberManager(number.api).from_id(identifier)
    bound = copy(number)
    if hasattr(number, "__wrapped__"):
        if bound is number:
            raise TypeError("Cannot isolate the phone number binding")
        bound.__wrapped__ = bind_number(number.__wrapped__, identifier)
    return bound


async def messages(
    number: PhoneNumber, *, after: datetime | None = None
) -> list[SmsMessage]:
    """List inbound messages received by this number."""
    since = omit if after is None else to_api_timestamp(after)
    result = []
    async for message in number.messages.list(direction="inbound", since=since):
        item = message.info
        if not isinstance(item, Item) or item.direction != "inbound":
            continue
        result.append(to_sms(item))
    return result


def to_sms(message: Item | MessageSendResponse) -> SmsMessage:
    """Project sent and received SDK messages onto the framework result."""
    item = message if isinstance(message, Item) else message.data
    return SmsMessage(
        id=item.id,
        direction=item.direction,
        status=item.status,
        occurred_at=item.occurred_at,
        body=item.body,
        peer_number=item.peer_number,
        detected_sender=item.detected_sender,
    )


async def wait_for_code(
    number: PhoneNumber,
    *,
    sender: str | None = None,
    timeout: float = 60,
    after: datetime | None = None,
) -> str:
    """Wait for a new inbound verification code, optionally from one sender."""
    return await poll_code(
        lambda start: messages(number, after=start), sender, timeout, after
    )


async def poll_code(
    read: Callable[[datetime], Awaitable[list[SmsMessage]]],
    sender: str | None,
    timeout: float,
    after: datetime | None,
) -> str:
    """Use one cutoff and sender filter across all pages and polling attempts."""
    start = after if after is not None else datetime.now(timezone.utc)

    async def fetch(sender: str | None) -> str | None:
        for message in await read(start):
            if sender and not any(
                sender.casefold() in (value or "").casefold()
                for value in (message.detected_sender, message.peer_number)
            ):
                continue
            code = codes.extract_code(message.body)
            if code:
                return code
        return None

    return await codes.wait_for_code(fetch, timeout=timeout, sender=sender)
