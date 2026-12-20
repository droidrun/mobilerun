"""Cloud phone extensions and explicit host actions for existing numbers."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import logging
from collections.abc import Awaitable, Callable, Generator
from datetime import datetime
from types import TracebackType
from typing import Any, Self, TypeVar

from mobilerun_core import Device
from mobilerun_sdk import APIError
from mobilerun_sdk.types import NumberRetrieveResponse

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, use_cloud_client
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import tool
from mobilerun.core.phone_number.base import PhoneNumber
from mobilerun.core.phone_number.messages import poll_code, to_sms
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
    AWAITING_PAYMENT,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.models.context import ContextItem
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.tools.dispatch import authorize_tool

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


async def wait_ready(
    number_id: str,
    *,
    timeout: float | None = None,
    client: AsyncMobilerun | None = None,
) -> NumberRetrieveResponse:
    """Wait for GET number data.state=active; payment is never handled here."""
    return await _wait_ready(number_id, timeout, Numbers(client=client).retrieve)


async def _wait_ready(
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
    device_id = device if isinstance(device, str) else _cloud_id(device)
    created, _ = await _attach(number_id, device_id, replace, client)
    return created


def _cloud_id(device: Device) -> str:
    info = device.info()
    if info.backend != "cloud" or not info.id:
        raise ExtensionNotSupported("This device does not support cloud telephony")
    return info.id


async def _attach(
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
        return await _detach(number_id, device_id, client)


async def _detach(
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

        result = await _wait_ready(self.id, timeout, retrieve)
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
        await self.attach_to_cloud_phone(_cloud_id(device), replace=replace)

    async def attach_to_cloud_phone(
        self, device_id: str, *, replace: bool = False
    ) -> None:
        """Attach by cloud ID without opening a device transport."""
        async with self._lock:
            self._ensure_open()
            created, phone_number = await _attach(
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
            return await _detach(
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
