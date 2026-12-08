"""Cloud number lifetime, explicit phone attachment and SMS."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Generator
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Self, TypeVar

from mobilerun_core import AsyncDevice
from mobilerun_sdk import APIError
from mobilerun_sdk.types.numbers.message_list_response import Item as HistoryMessage
from mobilerun_sdk.types.numbers.message_send_response import Data as SentMessage

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.billing.policy import validate_billing
from mobilerun.clients.cloud.resources.numbers import Numbers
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
from mobilerun.models.billing import Billing, ResourcePlan
from mobilerun.models.checkout import (
    AWAITING_PAYMENT,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.models.context import ContextItem
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback
from mobilerun.utils.codes import extract_code, verification_read_codes, wait_for_code
from mobilerun.utils.redaction import remember_scoped_secrets, secret_scope
from mobilerun.utils.tools.dispatch import authorize_tool

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class CloudPhoneNumber(PhoneNumber):
    def __init__(
        self,
        number_id: str | None = None,
        *,
        country: str | None = None,
        billing: Billing | str | None = None,
        plan: ResourcePlan | str | None = None,
        label: str | None = None,
        keep: bool = False,
        on_checkout: CheckoutCallback | None = None,
        checkout: CheckoutMode = "error",
        payment_timeout: float = 600,
        name: str | None = None,
        **connection: Any,
    ) -> None:
        super().__init__(name=name)
        unknown = connection.keys() - {"client", "api_key", "base_url"}
        if unknown:
            raise TypeError(
                f"Unexpected connection options: {', '.join(sorted(unknown))}"
            )
        if number_id == "":
            raise ValueError("Resource id must not be empty")
        self._id = number_id
        self._billing = validate_billing(billing)
        if plan is not None:
            ResourcePlan(plan)
        self._plan = plan
        self._sdk: AsyncMobilerun | None = connection.get("client")
        self._api_key: str | None = connection.get("api_key")
        self._base_url: str | None = connection.get("base_url")
        self._numbers = Numbers(billing=self._billing, **connection)
        self._params: dict[str, Any] = {
            key: value
            for key, value in {"country": country, "label": label}.items()
            if value is not None
        }
        self._keep = keep
        self._on_checkout = checkout_callback(checkout, on_checkout)
        self._payment_timeout = payment_timeout
        self._owned = False
        self.resumed_existing = False
        self._phone_number = None
        self._device_id = None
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
                        plan=self._plan,
                        on_checkout=self._on_checkout,
                        payment_timeout=self._payment_timeout,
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
                    self._id = exc.checkout.resource_id
                    self._owned = True
                    raise PaymentRequired(exc.checkout, self.wait_until_paid) from exc
                data = response.data
                self._id = data.number_id
                self._owned = True
                self._phone_number = None
                if self._on_checkout is not None and data.state == AWAITING_PAYMENT:
                    ready = (await self._numbers.retrieve(self.id)).data
                    self._phone_number = ready.phone_number
                    data = ready
                self._device_id = None
            else:
                response = await self._numbers.retrieve(self.id)
                data = response.data
                self._phone_number = data.phone_number
                binding = data.device_binding
                self._device_id = binding.device_id if binding else None
        if data.state == AWAITING_PAYMENT:
            await PaymentFlow(
                "phone number",
                self.id,
                self._payment_state,
            ).wait_for_payment(
                PaymentSnapshot(data.state, data.checkout_url),
                resume=self.wait_until_paid,
                on_checkout=self._on_checkout,
                timeout=self._payment_timeout,
            )
        return self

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

    @classmethod
    async def included_available(
        cls, country: str, *, billing: Billing | str | None = None, **connection: Any
    ) -> int:
        """Return a capacity snapshot, not a reservation."""
        data = (await Numbers(billing=billing, **connection).capacity(country)).data
        return 0 if data.status == "not_included" else data.remaining

    @classmethod
    async def list(
        cls, *, billing: Billing | str | None = None, **connection: Any
    ) -> list[Self]:
        billing = validate_billing(billing)
        result = []
        for item in await Numbers(billing=billing, **connection).list():
            number = cls(item.id, billing=billing, **connection)
            number._phone_number = item.phone_number
            binding = item.device_binding
            number._device_id = binding.device_id if binding else None
            result.append(number)
        return result

    @function
    async def messages(self, *, after: datetime | None = None) -> list[SmsMessage]:
        """List inbound messages received by this number."""
        async with self._lock:
            self._ensure_open()
            history = await self._incoming_messages(after)
            remember_scoped_secrets(
                *verification_read_codes("phone_number", "messages", history)
            )
            return history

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

    async def send(
        self, to: str, text: str, *, billing: Billing | str | None = None
    ) -> SmsMessage:
        """Send an SMS message to a phone number."""
        label = f"{self.name}.send"
        authorize_tool(ToolCallInfo(label, label, frozenset({"to", "text"})))
        async with self._lock:
            self._ensure_open()
            try:
                with secret_scope(to, text):
                    response = await self._numbers.send(
                        self.id, to, text, billing=billing
                    )
                    message = self._to_sms(response.data)
            except CloudAPIError as exc:
                failure = exc
            else:
                remember_scoped_secrets(
                    *(value for value in (message.body, message.peer_number) if value),
                    include_enclosing=True,
                )
                return message
        # Preserve billing and cloud error types, without the SDK error body.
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
            code = await wait_for_code(fetch, timeout=timeout, sender=sender)
            remember_scoped_secrets(code)
            return code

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
            async with use_cloud_client(
                self._sdk, self._api_key, self._base_url, billing=Billing.NO_COMMERCE
            ) as client:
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
        async with use_cloud_client(
            self._sdk, self._api_key, self._base_url, billing=Billing.NO_COMMERCE
        ) as client:
            if device_id is None and lookup:
                data = (
                    await Numbers(billing=self._billing, client=client).retrieve(
                        self.id
                    )
                ).data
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

    async def release(self) -> Any:
        async with self._lock:
            self._ensure_open()
            if self._attached_device_id is not None:
                await self._detach(self._attached_device_id, lookup=False)
            result = await self._numbers.delete(self.id)
            self._owned = False
            return result

    async def on_close(self) -> None:
        async with self._lock:
            if self._attached_device_id is not None:
                await self._detach(self._attached_device_id, lookup=False)
            if self._owned and not self._keep:
                await self._numbers.delete(self.id)
                self._owned = False
            self._device_id = None
            self._resource_closed = True
