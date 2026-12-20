"""Framework 1.x cloud phone extension."""

from __future__ import annotations

import asyncio
import builtins
import inspect
from collections.abc import Generator
from datetime import datetime
from types import TracebackType
from typing import Any, Self

from mobilerun_core import Device

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.numbers import NumberRetrieveResponse, Numbers
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, use_cloud_client
from mobilerun.core.extensions import tool
from mobilerun.core.phone_number import telephony
from mobilerun.core.phone_number.legacy.base import PhoneNumber
from mobilerun.core.phone_number.messages import poll_code, to_sms
from mobilerun.errors import (
    ExtensionClosed,
    PaymentRequired,
    PurchaseInProgress,
)
from mobilerun.models import SmsMessage
from mobilerun.models.checkout import (
    AWAITING_PAYMENT,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.models.context import ContextItem
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.tools.dispatch import authorize_tool


class CloudPhoneNumber(PhoneNumber):
    """Manage a cloud number and only the phone link created by this extension."""

    def __init__(
        self,
        number_id: str | None = None,
        *,
        country: str | None = None,
        billing_preference: str | None = None,
        label: str | None = None,
        keep: bool = False,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        name: str | None = None,
        **connection: Any,
    ) -> None:
        super().__init__(name=name)
        self._numbers = Numbers(**connection)
        if number_id == "":
            raise ValueError("Resource id must not be empty")
        self._id = number_id
        self._billing_preference = billing_preference
        self._sdk: AsyncMobilerun | None = connection.get("client")
        self._api_key: str | None = connection.get("api_key")
        self._base_url: str | None = connection.get("base_url")
        self._params: dict[str, Any] = {
            key: value
            for key, value in {
                "country": (
                    country.strip().upper() if isinstance(country, str) else country
                ),
                "label": label,
            }.items()
            if value is not None
        }
        self._keep = keep
        self._on_checkout = checkout_callback(checkout, on_checkout)
        self._payment_timeout = payment_timeout
        self._owned = False
        self.resumed_existing = False
        self._phone_number: str | None = None
        self._device_id: str | None = None
        self._attached_device_id: str | None = None
        self._resource_closed = False
        self._lock = asyncio.Lock()

    @property
    def id(self) -> str:
        if self._id is None:
            raise RuntimeError("Await CloudPhoneNumber(...) before using it")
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
            if self._id is None:
                try:
                    response = await self._numbers.create(
                        billing_preference=self._billing_preference,
                        on_checkout=self._on_checkout,
                        payment_timeout=self._payment_timeout,
                        _on_created=self._remember_created,
                        **self._params,
                    )
                except PurchaseInProgress as exc:
                    if self._on_checkout is None or exc.checkout is None:
                        raise
                    self._id = exc.resource_id
                    self.resumed_existing = True
                    async with asyncio.timeout(self._payment_timeout):
                        result = self._on_checkout(exc.checkout)
                        if inspect.isawaitable(result):
                            await result
                        await self.wait_until_paid(timeout=self._payment_timeout)
                    return self
                except PaymentRequired as exc:
                    self._remember_created(exc.checkout.resource_id)
                    raise PaymentRequired(exc.checkout, self.wait_until_paid) from exc
                created = response.data
                self._remember_created(created.number_id)
                state = PaymentSnapshot(created.state, created.checkout_url)
                self._phone_number = None
                if self._on_checkout is not None and created.state == AWAITING_PAYMENT:
                    ready = (await self._numbers.retrieve(self.id)).data
                    self._phone_number = ready.phone_number
                    state = PaymentSnapshot(ready.state, ready.checkout_url)
                self._device_id = None
            else:
                data = (await self._numbers.retrieve(self.id)).data
                state = PaymentSnapshot(data.state, data.checkout_url)
                self._phone_number = data.phone_number
                binding = data.device_binding
                self._device_id = binding.device_id if binding else None
        if state.status == AWAITING_PAYMENT:
            await PaymentFlow(
                "phone number",
                self.id,
                self._payment_state,
            ).wait_for_payment(
                state,
                resume=self.wait_until_paid,
                on_checkout=self._on_checkout,
                timeout=self._payment_timeout,
            )
        return self

    def _remember_created(self, resource_id: str) -> None:
        self._id = resource_id
        self._owned = True

    async def _payment_state(self) -> PaymentSnapshot:
        self._ensure_open()
        data = (await self._numbers.retrieve(self.id)).data
        self._phone_number = data.phone_number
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

        async def retrieve(number_id: str) -> NumberRetrieveResponse:
            async with self._lock:
                self._ensure_open()
                result = await self._numbers.retrieve(number_id)
            data = result.data
            if data.state != AWAITING_PAYMENT:
                return result

            async def refresh() -> PaymentSnapshot:
                nonlocal result
                self._ensure_open()
                result = await self._numbers.retrieve(number_id)
                self._phone_number = result.data.phone_number
                return PaymentSnapshot(result.data.state, result.data.checkout_url)

            await PaymentFlow("phone number", number_id, refresh).wait_for_payment(
                PaymentSnapshot(data.state, data.checkout_url),
                resume=self.wait_until_paid,
            )
            return result

        result = await telephony.wait_for_activation(self.id, timeout, retrieve)
        self._phone_number = result.data.phone_number
        return self

    @classmethod
    async def included_available(cls, country: str, **connection: Any) -> int:
        """Return a capacity snapshot, not a reservation."""
        data = (
            await Numbers(**connection).capacity(
                country.strip().upper() if isinstance(country, str) else country
            )
        ).data
        return 0 if data.status == "not_included" else data.remaining

    @classmethod
    async def list(cls, **connection: Any) -> list[Self]:
        result = []
        account = Numbers(**connection)
        connection = account.listed_connection(connection)
        for item in await account.list():
            number = cls(item.id, **connection)
            number._phone_number = item.phone_number
            binding = item.device_binding
            number._device_id = binding.device_id if binding else None
            result.append(number)
        return result

    @tool
    async def messages(
        self, *, after: datetime | None = None
    ) -> builtins.list[SmsMessage]:
        """List inbound messages received by this number."""
        async with self._lock:
            self._ensure_open()
            return await self._incoming_messages(after)

    async def _incoming_messages(
        self, after: datetime | None
    ) -> builtins.list[SmsMessage]:
        items = await self._numbers.messages(
            self.id,
            after=after,
            direction="inbound",
        )
        return [to_sms(item) for item in items if item.direction == "inbound"]

    async def send(self, to: str, text: str) -> SmsMessage:
        """Send an SMS message to a phone number."""
        label = f"{self.name}.send"
        authorize_tool(ToolCallInfo(label, label))
        async with self._lock:
            self._ensure_open()
            response = await account_call(self._numbers.send(self.id, to, text))
            return to_sms(response)

    @tool
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str:
        """Wait for a verification code sent to this number."""
        async with self._lock:
            self._ensure_open()
            return await poll_code(self._incoming_messages, sender, timeout, after)

    def _ensure_open(self) -> None:
        if self._resource_closed:
            raise ExtensionClosed("Phone number is closed")

    async def attach(self, device: Device, *, replace: bool = False) -> None:
        """Attach to a cloud device using its public identity."""
        await self.attach_to_cloud_phone(
            telephony.cloud_device_id(device), replace=replace
        )

    async def attach_to_cloud_phone(
        self, device_id: str, *, replace: bool = False
    ) -> None:
        """Attach by cloud ID without opening a device transport."""
        async with self._lock:
            self._ensure_open()
            created, phone_number = await telephony.attach_number(
                self.id, device_id, replace, self._sdk, self._api_key, self._base_url
            )
            self._device_id = device_id
            if created:
                self._attached_device_id = device_id
            if phone_number is not None:
                self._phone_number = phone_number

    async def detach(self) -> bool:
        """Detach this number if it is still attached."""
        async with self._lock:
            self._ensure_open()
            return await self._detach()

    async def _detach(self) -> bool:
        async with use_cloud_client(self._sdk, self._api_key, self._base_url) as client:
            return await telephony.detach_number(
                self.id, self._attached_device_id, client, self._forget_link
            )

    def _forget_link(self) -> None:
        self._attached_device_id = self._device_id = None

    async def release(self) -> Any:
        async with self._lock:
            self._ensure_open()
            if self._attached_device_id is not None:
                await self._detach()
            result = await self._numbers.delete(self.id)
            self._owned = False
            return result

    async def on_close(self) -> None:
        async with self._lock:
            if self._attached_device_id is not None:
                await self._detach()
            if self._owned and not self._keep:
                await self._numbers.delete(self.id)
                self._owned = False
            self._device_id = None
            self._resource_closed = True
