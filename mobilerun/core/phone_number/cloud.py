"""Cloud number lifetime, explicit phone attachment and SMS."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from datetime import datetime, timezone
from functools import partial
from types import TracebackType
from typing import Any, Self, TypeVar

from mobilerun_core import AsyncDevice
from mobilerun_sdk import APIError
from mobilerun_sdk.types.numbers.message_list_response import Item as HistoryMessage
from mobilerun_sdk.types.numbers.message_send_response import Data as SentMessage

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.numbers import NumberCreateOptions, Numbers
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, use_cloud_client
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import function
from mobilerun.core.phone_number.base import PhoneNumber
from mobilerun.errors import (
    CloudError,
    ExtensionClosed,
    ExtensionNotSupported,
    PaymentRequired,
    PurchaseInProgress,
)
from mobilerun.errors.cloud import CloudAPIError, NumberAttachmentConflict
from mobilerun.models import SmsMessage
from mobilerun.models.checkout import (
    AWAITING_PAYMENT_STATUSES,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.models.context import ContextItem
from mobilerun.models.phone_number import NumberProduct
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.cloud.errors import account_call, resource_recovery
from mobilerun.utils.cloud.products import phone_number_product
from mobilerun.utils.codes import extract_code, wait_for_code
from mobilerun.utils.tools.dispatch import authorize_tool

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class CloudPhoneNumber(PhoneNumber):
    is_cloud = True

    def __init__(
        self,
        number_id: str,
        *,
        client: AsyncMobilerun | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        if not isinstance(number_id, str) or not number_id.strip():
            raise ValueError("Resource id must not be empty")
        self._id = number_id
        self._sdk = client
        self._numbers = Numbers(client=client)
        self._phone_number: str | None = None
        self._loaded = False
        self._device_id: str | None = None
        self._attached_device_id: str | None = None
        self._resource_closed = False
        self._lock = asyncio.Lock()

    @property
    def id(self) -> str:
        return self._id

    @property
    def phone_number(self) -> str | None:
        return self._phone_number

    @property
    def device_id(self) -> str | None:
        return self._device_id

    def __await__(self) -> Generator[Any, None, Self]:
        return self._ready().__await__()

    async def _ready(self) -> Self:
        async with self._lock:
            self._ensure_open()
            if not self._loaded:
                data = (await self._numbers.retrieve(self.id)).data
                self._phone_number = data.phone_number
                self._device_id = (
                    data.device_binding.device_id if data.device_binding else None
                )
        return self

    async def _payment_state(self) -> PaymentSnapshot:
        self._ensure_open()
        data = (await self._numbers.retrieve(self.id)).data
        self._phone_number = data.phone_number
        if data.state == "active":
            self._device_id = (
                data.device_binding.device_id if data.device_binding else None
            )
            self._loaded = True
        return PaymentSnapshot(data.state, data.checkout_url)

    async def wait_until_paid(self, timeout: float = 600) -> Self:
        self._ensure_open()
        await PaymentFlow(
            "phone number", self.id, self._payment_state
        ).wait_until_active(timeout=timeout)
        return self

    async def __aenter__(self) -> Self:
        return await self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def context(self) -> tuple[ContextItem, ...]:
        return (ContextItem(self.name, "phone_number", {"number": self.phone_number}),)

    async def wait_ready(self, *, timeout: float | None = None) -> Self:
        """Wait for GET number data.state=active; payment is never automated."""
        self._ensure_open()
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
                    async with self._lock:
                        self._ensure_open()
                        data = (await self._numbers.retrieve(self.id)).data
                    state = data.state
                    snapshot = await PaymentFlow(
                        "phone number", self.id, self._payment_state
                    ).wait_for_payment(
                        PaymentSnapshot(data.state, data.checkout_url),
                        resume=self.wait_until_paid,
                    )
                    state = snapshot.status
                    logger.debug(
                        "Number %s readiness state=%s elapsed=%.1fs",
                        self.id,
                        state,
                        loop.time() - started,
                    )
                    if state == "active":
                        if data.state == "active":
                            self._phone_number = data.phone_number
                        return self
                    if state != "provisioning":
                        raise CloudError(code="number_unready", status=state)
                    await asyncio.sleep(2)
        except TimeoutError as exc:
            raise TimeoutError(
                f"Number {self.id} did not become active within {timeout:g}s; last state={state}"
            ) from exc

    @function
    async def messages(self, *, after: datetime | None = None) -> list[SmsMessage]:
        """List inbound messages received by this number."""
        async with self._lock:
            self._ensure_open()
            return await self._incoming_messages(after)

    async def _incoming_messages(self, after: datetime | None) -> list[SmsMessage]:
        items = await self._numbers.messages(
            self.id,
            after=after,
            direction="inbound",
        )
        return [self._to_sms(item) for item in items]

    @staticmethod
    def _to_sms(item: HistoryMessage | SentMessage) -> SmsMessage:
        return SmsMessage(
            id=item.id,
            direction=item.direction,
            status=item.status,
            occurred_at=item.occurred_at,
            body=item.body,
            peer_number=item.peer_number,
            detected_sender=item.detected_sender,
        )

    async def send(self, to: str, text: str) -> SmsMessage:
        """Send an SMS message to a phone number."""
        label = f"{self.name}.send"
        authorize_tool(ToolCallInfo(label, label))
        async with self._lock:
            self._ensure_open()
            try:
                response = await self._numbers.send(self.id, to, text)
                message = self._to_sms(response.data)
            except CloudAPIError as exc:
                failure = exc
            else:
                return message
        # Preserve cloud error types, without the SDK error body.
        failure.__context__ = None
        raise failure.with_traceback(None) from None

    @function
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str:
        """Wait for a verification code sent to this number."""
        after = after if after is not None else datetime.now(timezone.utc)

        async def fetch(sender: str | None) -> str | None:
            for message in await self._incoming_messages(after):
                if sender and not any(
                    sender.casefold() in (value or "").casefold()
                    for value in (message.detected_sender, message.peer_number)
                ):
                    continue
                code = extract_code(message.body)
                if code:
                    return code
            return None

        async with self._lock:
            self._ensure_open()
            return await wait_for_code(fetch, timeout=timeout, sender=sender)

    def _ensure_open(self) -> None:
        if self._resource_closed:
            raise ExtensionClosed("Phone number is closed")

    @staticmethod
    async def _telephony_request(request: Awaitable[_T], operation: str) -> _T:
        try:
            return await request
        except APIError as exc:
            failure = CloudErrorMapper.from_exception(exc, label=operation, device=True)
        raise failure from None

    async def attach(self, device: AsyncDevice, *, replace: bool = False) -> None:
        """Attach to a core cloud device using its public identity."""
        info = device.info()
        if info.backend != "cloud" or not info.device_id:
            raise ExtensionNotSupported("This device does not support cloud telephony")
        await self.attach_to_cloud_phone(info.device_id, replace=replace)

    async def attach_to_cloud_phone(
        self, device_id: str, *, replace: bool = False
    ) -> None:
        """Attach by cloud ID without opening a UI transport (e.g. in the CLI)."""
        async with self._lock:
            self._ensure_open()
            number_id = self.id
            async with use_cloud_client(self._sdk, None, None) as client:
                info = await self._telephony_request(
                    client.devices.retrieve_capabilities(device_id),
                    "Retrieve cloud phone capabilities",
                )
                if not info.capabilities.telephony:
                    raise ExtensionNotSupported(
                        "This device does not support cloud telephony"
                    )
                number = client.devices.number
                current = (
                    await self._telephony_request(
                        number.retrieve(device_id), "Retrieve phone number binding"
                    )
                ).binding
                if current is not None:
                    if current.number_id == number_id:
                        self._device_id = device_id
                        self._phone_number = current.phone_number
                        return  # Observing a link does not claim ownership of it.
                    if not replace:
                        raise NumberAttachmentConflict(
                            operation="Bind phone number", status=409
                        )
                    await self._telephony_request(
                        number.unbind(device_id), "Unbind phone number"
                    )
                try:
                    result = await self._telephony_request(
                        number.bind(device_id, number_id=number_id), "Bind phone number"
                    )
                except CloudAPIError as exc:
                    # The SDK has no atomic replace. Compensate only after a definite
                    # rejection, and only if the displaced slot is still empty.
                    if current is not None and exc.status in {400, 404, 409, 422}:
                        try:
                            if (
                                await self._telephony_request(
                                    number.retrieve(device_id),
                                    "Retrieve phone number binding",
                                )
                            ).binding is None:
                                await self._telephony_request(
                                    number.bind(device_id, number_id=current.number_id),
                                    "Bind phone number",
                                )
                        except Exception:
                            exc.add_note(
                                "The previous number could not be restored; check the phone's current attachment."
                            )
                    raise
                self._device_id = self._attached_device_id = device_id
                if result.binding is not None:
                    self._phone_number = result.binding.phone_number

    async def detach(self) -> bool:
        """Detach this number if currently attached; return whether a link was removed."""
        async with self._lock:
            self._ensure_open()
            return await self._detach(self._attached_device_id, lookup=True)

    async def _detach(self, device_id: str | None, *, lookup: bool) -> bool:
        async with use_cloud_client(self._sdk, None, None) as client:
            if device_id is None and lookup:
                data = (await Numbers(client=client).retrieve(self.id)).data
                if data.device_binding is not None:
                    device_id = data.device_binding.device_id
            if device_id is not None:
                number = client.devices.number
                current = (
                    await self._telephony_request(
                        number.retrieve(device_id), "Retrieve phone number binding"
                    )
                ).binding
                if current is not None and current.number_id == self.id:
                    # Do not retry this write automatically if the response is lost.
                    self._attached_device_id = self._device_id = None
                    await self._telephony_request(
                        number.unbind(device_id), "Unbind phone number"
                    )
                    return True
            self._attached_device_id = self._device_id = None
            return False

    async def on_close(self) -> None:
        async with self._lock:
            if self._attached_device_id is not None:
                await self._detach(self._attached_device_id, lookup=False)
            self._device_id = None
            self._resource_closed = True

    @classmethod
    async def list(
        cls, *, client: AsyncMobilerun | None = None
    ) -> AsyncIterator[NumberProduct]:
        """List account numbers across all pages without checkout details."""
        for row in await account_call(Numbers(client=client).list()):
            yield phone_number_product(row)

    @classmethod
    async def get(
        cls, number_id: str, *, client: AsyncMobilerun | None = None
    ) -> NumberProduct:
        return phone_number_product(
            (await account_call(Numbers(client=client).retrieve(number_id))).data
        )

    @classmethod
    async def included_available(
        cls, country: str, *, client: AsyncMobilerun | None = None
    ) -> int:
        """Return how many numbers the plan still includes for this country."""
        data = (
            await account_call(Numbers(client=client).capacity(country.strip().upper()))
        ).data
        return 0 if data.status == "not_included" else data.remaining

    @classmethod
    async def create(
        cls,
        country: str | None = None,
        *,
        billing_preference: str | None = None,
        label: str | None = None,
        name: str | None = None,
        client: AsyncMobilerun | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        on_checkout: CheckoutCallback | None = None,
        _on_created: Callable[[str], None] | None = None,
    ) -> Self:
        """Purchase and load a cloud number; this may incur charges."""
        numbers = Numbers(client=client)
        callback = checkout_callback(checkout, on_checkout)

        async def state(number_id: str) -> PaymentSnapshot:
            data = (await account_call(numbers.retrieve(number_id))).data
            return PaymentSnapshot(data.state, data.checkout_url)

        async def resume(number_id: str, timeout: float) -> Self:
            with resource_recovery("phone number", lambda: number_id):
                number = cls(number_id, client=client, name=name)
                return await account_call(number.wait_until_paid(timeout))

        params: NumberCreateOptions = {}
        if country is not None:
            params["country"] = country.strip().upper()
        if label is not None:
            params["label"] = label
        resource_id: str | None = None
        loop = asyncio.get_running_loop()
        deadline = asyncio.timeout(None)

        def remember(number_id: str) -> None:
            nonlocal resource_id
            resource_id = number_id
            deadline.reschedule(loop.time() + payment_timeout)
            if _on_created is not None:
                _on_created(number_id)

        try:
            with resource_recovery("phone number", lambda: resource_id):
                async with deadline:
                    try:
                        result = await account_call(
                            numbers.create(
                                billing_preference=billing_preference,
                                on_checkout=callback,
                                payment_timeout=payment_timeout,
                                _on_created=remember,
                                **params,
                            )
                        )
                    except PurchaseInProgress as exc:
                        if not exc.resource_id:
                            raise
                        number_id = resource_id = exc.resource_id
                        # An existing purchase isn't owned by this call.
                        deadline.reschedule(loop.time() + payment_timeout)
                        if exc.checkout is None:
                            initial = await state(number_id)
                            if initial.status in AWAITING_PAYMENT_STATUSES:
                                await PaymentFlow(
                                    "phone number", number_id, partial(state, number_id)
                                ).wait_for_payment(
                                    initial,
                                    resume=partial(resume, number_id),
                                    on_checkout=callback,
                                    timeout=payment_timeout,
                                )
                        elif callback is None:
                            raise PaymentRequired(
                                exc.checkout, partial(resume, number_id)
                            ) from None
                        else:
                            outcome = callback(exc.checkout)
                            if inspect.isawaitable(outcome):
                                await outcome
                    else:
                        number_id = result.data.number_id
                        if resource_id is None:
                            remember(number_id)
                    number = cls(number_id, client=client, name=name)
                    return await account_call(number.wait_until_paid(payment_timeout))
        except PaymentRequired as exc:
            pending_checkout = exc.checkout

        async def wait(timeout: float) -> Self:
            number_id = pending_checkout.resource_id
            if not number_id:
                raise ValueError("Checkout is missing a number id")
            return await resume(number_id, timeout)

        raise PaymentRequired(pending_checkout, wait) from None

    async def release(self) -> str:
        """Explicitly release this resource; closing alone never releases it."""
        return (await account_call(self._numbers.delete(self.id))).data.state
