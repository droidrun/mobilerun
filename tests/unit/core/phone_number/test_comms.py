"""Phone number and mailbox policy, ownership, polling, and SDK contracts."""

import asyncio
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError

import mobilerun.cli.phone_number as group
from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.core.extensions import (
    ToolInvocationError,
    compile_tools,
)
from mobilerun.core.mailbox import CloudMailbox as Mailbox
from mobilerun.core.mailbox import create_mailbox, delete_mailbox, list_mailboxes
from mobilerun.core.phone_number import CloudPhoneNumber as PhoneNumber
from mobilerun.errors import CloudConflict, ExtensionClosed
from mobilerun.errors.cloud import CloudAPIError
from mobilerun.models import SmsMessage
from mobilerun.utils import codes
from mobilerun.utils.codes import extract_code
from mobilerun.utils.tools.dispatch import tool_dispatch_guard


def run(coro):
    async def execute():
        return await coro

    return asyncio.run(execute())


def test_shared_code_poller_returns_code_for_sender():

    async def fetch(sender):
        return "123456" if sender == "example" else None

    assert run(codes.wait_for_code(fetch, sender="example")) == "123456"


def page(items, has_next=False):
    return NS(items=items, pagination=NS(has_next=has_next))


@pytest.fixture
def polling_clock(monkeypatch):
    # Advance only the poller's clock, not the event loop's monotonic clock.
    clock = NS(now=0.0)

    async def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(codes, "time", NS(monotonic=lambda: clock.now))
    monkeypatch.setattr(codes, "asyncio", NS(sleep=sleep, wait_for=asyncio.wait_for))
    return clock


def test_delayed_empty_reply_spends_original_deadline(polling_clock):
    async def delayed_reply(sender):
        assert polling_clock.now == 0, "fetch retried after the original deadline"
        polling_clock.now += 2.5
        return ""

    fetch = AsyncMock(side_effect=delayed_reply)
    with pytest.raises(TimeoutError, match="verification code"):
        run(codes.wait_for_code(fetch, timeout=3, sender="bank"))
    fetch.assert_awaited_once_with("bank")
    assert polling_clock.now == 3


def test_retry_preserves_sender_after_empty_reply(polling_clock):
    fetch = AsyncMock(side_effect=["", "001234"])
    assert run(codes.wait_for_code(fetch, timeout=3, sender="bank")) == "001234"
    assert [call.args for call in fetch.await_args_list] == [("bank",), ("bank",)]


def test_cancelling_poller_cancels_inflight_fetch_without_retry():
    async def exercise():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def pending(sender):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        fetch = AsyncMock(side_effect=pending)
        task = asyncio.create_task(codes.wait_for_code(fetch, timeout=1, sender="bank"))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        fetch.assert_awaited_once_with("bank")

    run(exercise())


@pytest.fixture
def sdk():
    numbers = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(number_id="number-id", state="provisioning", checkout_url=None)
            )
        ),
        retrieve=AsyncMock(
            return_value=NS(
                data=NS(
                    device_binding=None,
                    phone_number=None,
                    state="active",
                    checkout_url=None,
                )
            )
        ),
        list=AsyncMock(
            return_value=page(
                [NS(id="existing-number", phone_number=None, device_binding=None)]
            )
        ),
        delete=AsyncMock(),
        update=AsyncMock(),
        countries=AsyncMock(),
        capacity=AsyncMock(),
        messages=NS(list=AsyncMock(return_value=page([])), send=AsyncMock()),
    )
    mailboxes = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(
                    id="mailbox-id",
                    address="test@example.com",
                    status="active",
                    checkout_url=None,
                )
            )
        ),
        retrieve=AsyncMock(
            return_value=NS(
                data=NS(
                    id="existing",
                    address="test@example.com",
                    status="active",
                    checkout_url=None,
                )
            )
        ),
        list=AsyncMock(
            return_value=page(
                [NS(id="existing-mailbox", address=None, status="active")]
            )
        ),
        delete=AsyncMock(),
        capacity=AsyncMock(),
        restart=AsyncMock(),
        otp=AsyncMock(return_value=NS(data=None)),
        messages=NS(list=AsyncMock(return_value=NS(items=[], next_cursor=None))),
    )
    binding = NS(
        retrieve=AsyncMock(return_value=NS(binding=None)),
        bind=AsyncMock(),
        unbind=AsyncMock(),
    )
    return NS(
        numbers=numbers,
        mailboxes=mailboxes,
        devices=NS(
            number=binding,
            retrieve_capabilities=AsyncMock(
                return_value=NS(capabilities=NS(telephony=True, proxy=True))
            ),
        ),
    )


@pytest.mark.parametrize("resource", [Mailbox])
def test_create_omits_default_billing_preference(sdk, resource):
    item = run(create_mailbox(client=sdk))
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    adapter.create.assert_awaited_once_with()
    assert item.id


def test_number_country_is_normalized_before_create(sdk):
    from mobilerun.core.phone_number import purchase_number

    run(purchase_number(client=sdk, country=" us "))
    assert sdk.numbers.create.await_args.kwargs["country"] == "US"


def test_number_purchase_omits_default_billing_preference(sdk):
    from mobilerun.core.phone_number import purchase_number

    item = run(purchase_number(client=sdk))
    sdk.numbers.create.assert_awaited_once_with()
    assert item.id == "number-id"


def test_number_included_only_failure_does_not_retry(sdk):
    from mobilerun.core.phone_number import purchase_number

    response = httpx.Response(
        402, request=httpx.Request("POST", "https://example.invalid")
    )
    sdk.numbers.create.side_effect = APIStatusError(
        "capacity unavailable", response=response, body={}
    )
    with pytest.raises(CloudAPIError):
        run(purchase_number(client=sdk, billing_preference="included_only"))
    assert sdk.numbers.create.await_count == 1


def test_existing_number_is_retrieved_and_never_released_on_close(sdk):
    async def exercise():
        item = await PhoneNumber("existing", client=sdk)
        assert item.id == "existing"
        await item.close()
        await item.close()

    run(exercise())
    sdk.numbers.retrieve.assert_awaited_once_with("existing")
    sdk.numbers.create.assert_not_awaited()
    sdk.numbers.delete.assert_not_awaited()


@pytest.mark.parametrize("resource", [Mailbox])
def test_no_paid_fallback_and_actionable_error(sdk, resource):
    response = httpx.Response(
        402, request=httpx.Request("POST", "https://example.invalid")
    )
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    adapter.create.side_effect = APIStatusError(
        "capacity unavailable", response=response, body={}
    )
    with pytest.raises(
        CloudAPIError,
    ):
        run(create_mailbox(client=sdk, billing_preference="included_only"))
    assert adapter.create.await_count == 1


@pytest.mark.parametrize("resource", [Mailbox])
def test_resource_requires_id_get_verifies_and_list_is_full(sdk, resource):
    with pytest.raises(TypeError):
        resource()
    with pytest.raises(ValueError):
        resource("")
    assert resource("existing").id == "existing"
    item = run(resource("existing", client=sdk))
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    adapter.retrieve.assert_awaited_once_with("existing")
    assert item.id == "existing"

    async def listing():
        return [entry async for entry in list_mailboxes(client=sdk)]

    assert run(listing())[0].id.startswith("existing-")
    run(delete_mailbox(item.id, client=sdk))
    adapter.delete.assert_awaited_once_with("existing")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Code: 0123", "0123"),
        ("code 12345678!", "12345678"),
        ("Code: 1 2 3 4", None),
        ("Your code: 12 34 56 10 minutes", None),
        ("Support: 021 555 12 34", None),
        ("2026-11-27 10:30", "2026"),
        ("Paid 12.34 56 times", None),
        ("Your code 123456 10 minutes", "123456"),
        ("code 123456 5 min", "123456"),
        ("1234 56", "1234"),
        ("call 555 123 4567 ext 12", "4567"),
        ("123456789", None),
        ("123", None),
        ("no code", None),
    ],
)
def test_extract_code(text, expected):
    assert extract_code(text) == expected


def sms_item(**fields):
    aliases = {"peer_number": "peerNumber", "detected_sender": "detectedSender"}
    return numbers.MessageItem.model_construct(
        **(
            {
                "id": "m1",
                "direction": "inbound",
                "status": "received",
                "createdAt": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "occurredAt": datetime(2026, 1, 1, tzinfo=timezone.utc),
            }
            | {aliases.get(name, name): value for name, value in fields.items()}
        )
    )


def test_send_returns_sms_message(sdk):
    item = sms_item(
        direction="outbound", status="queued", body="hello", peer_number="destination"
    )
    sdk.numbers.messages.send.return_value = NS(data=item)
    assert run(
        PhoneNumber("number-id", client=sdk).send("destination", "hello")
    ) == SmsMessage(
        id="m1",
        direction="outbound",
        status="queued",
        occurred_at=item.occurred_at,
        body="hello",
        peer_number="destination",
    )


def test_messages_map_inbound_items(sdk):
    item = sms_item(body="hello", peer_number="origin", detected_sender="Example")
    sdk.numbers.messages.list.return_value = page([item])
    assert run(PhoneNumber("number-id", client=sdk).messages()) == [
        SmsMessage(
            id="m1",
            direction="inbound",
            status="received",
            occurred_at=item.occurred_at,
            body="hello",
            peer_number="origin",
            detected_sender="Example",
        )
    ]


def test_messages_passes_datetime_to_adapter(sdk):
    after = datetime(2026, 1, 1, tzinfo=timezone.utc)
    listing = AsyncMock(return_value=[])
    with patch.object(numbers.Numbers, "messages", listing):
        assert run(PhoneNumber("number-id", client=sdk).messages(after=after)) == []
    listing.assert_awaited_once_with("number-id", after=after, direction="inbound")


@pytest.mark.parametrize(
    "optional", [{}, dict(body=None, peer_number=None, detected_sender=None)]
)
def test_mapping_tolerates_missing_optional_fields(sdk, optional):
    item = sms_item(**optional)
    sdk.numbers.messages.list.return_value = page([item])
    (result,) = run(PhoneNumber("number-id", client=sdk).messages())
    assert result == SmsMessage(
        id="m1", direction="inbound", status="received", occurred_at=item.occurred_at
    )


def test_mapping_ignores_unknown_status_and_extra_fields(sdk):
    item = sms_item(status="new-provider-status", extra="provider-only")
    sdk.numbers.messages.list.return_value = page([item])
    (result,) = run(PhoneNumber("number-id", client=sdk).messages())
    assert result == SmsMessage(
        id="m1",
        direction="inbound",
        status="new-provider-status",
        occurred_at=item.occurred_at,
    )


def test_wait_for_code_reads_mapped_body(sdk):
    after = datetime.now(timezone.utc)
    message = {
        "id": "id",
        "createdAt": after,
        "occurredAt": after,
        "direction": "inbound",
        "status": "received",
    }
    sdk.numbers.messages.list.return_value = page(
        [
            sms_item(detected_sender="Example", body=None),
            numbers.MessageItem.model_validate(
                {**message, "detectedSender": "Other", "body": "Code 1111"}
            ),
            numbers.MessageItem.model_validate(
                {**message, "detectedSender": "Example", "body": "Code 012345"}
            ),
        ]
    )
    sdk.numbers.messages.send.return_value = numbers.MessageSendResponse.model_validate(
        {"data": message}
    )
    number = PhoneNumber("number-id", client=sdk)
    assert run(number.wait_for_code(sender="example", after=after)) == "012345"
    sdk.numbers.messages.list.assert_awaited_once_with(
        "number-id",
        page=1,
        page_size=100,
        direction="inbound",
        since=after.isoformat().replace("+00:00", "Z"),
    )
    run(number.send("destination", "body"))
    sdk.numbers.messages.send.assert_awaited_once_with(
        "number-id", to="destination", body="body"
    )


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_wait_timeout_is_safe(sdk, resource):
    item = resource("id", client=sdk)
    with pytest.raises(ToolInvocationError, match="failed") as caught:
        run(item.wait_for_code(timeout=0.001))
    assert caught.value.__context__ is None


def test_mailbox_otp_filters_and_cursor_messages(sdk):
    sdk.mailboxes.otp.return_value = NS(data=NS(code="012345"))
    mailbox = Mailbox("id", client=sdk)
    assert run(mailbox.wait_for_code(sender="example")) == "012345"
    assert sdk.mailboxes.otp.call_args.kwargs["sender"] == "example"
    assert sdk.mailboxes.otp.call_args.kwargs["min_length"] == 4


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
@pytest.mark.parametrize(
    "message,typed",
    [
        pytest.param(
            "Code 843791 and backup 126 408",
            ("843791", "126408", "126 408"),
            id="existing",
        ),
        pytest.param(
            "Verification code: 12 34 56", ("123456", "12 34 56"), id="spaces"
        ),
        pytest.param(
            "Verification code: 12-34-56", ("123456", "12-34-56"), id="hyphens"
        ),
        pytest.param(
            "Verification code: 12\t34\t56", ("123456", "12\t34\t56"), id="tabs"
        ),
        pytest.param("Your code 123456 10 minutes", ("123456",), id="trailing-number"),
        pytest.param("1234 56", ("1234", "123456", "1234 56"), id="ambiguous"),
        pytest.param(
            "Your code: 123-456 10 minutes",
            ("123456", "123-456"),
            id="grouped-expiry-10",
        ),
        pytest.param(
            "Your code: 123-456 5 minutes", ("123456", "123-456"), id="grouped-expiry-5"
        ),
        pytest.param(
            "Backup codes: 123-456,789-012",
            ("123456", "123-456", "789012", "789-012"),
            id="comma-separated-backups",
        ),
        pytest.param(
            "Your code: 12 34 56 10 minutes",
            ("123456", "12 34 56"),
            id="same-width-expiry",
        ),
        pytest.param("No code here", (), id="no-code"),
    ],
)
def test_history_preserves_message_content(sdk, resource, message, typed, tmp_path):
    if resource is PhoneNumber:
        sdk.numbers.messages.list.return_value = page([sms_item(body=message)])
        field = "body"
    else:
        sdk.mailboxes.messages.list.return_value = NS(
            items=[NS(preview=message)], next_cursor=None
        )
        field = "preview"

    async def exercise():
        item = resource("known-id", client=sdk)
        history = await item.messages()
        assert [getattr(entry, field) for entry in history] == [message]

    run(exercise())


def test_sms_wait_does_not_guess_a_code_from_a_grouped_message(sdk):
    sdk.numbers.messages.list.return_value = page(
        [sms_item(body="Your code: 12 34 56 10 minutes")]
    )
    with pytest.raises(ToolInvocationError, match="failed"):
        run(PhoneNumber("known-id", client=sdk).wait_for_code(timeout=0.05))


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_cloud_context_and_aexit_still_work(sdk, resource):
    number = resource is PhoneNumber

    async def exercise():
        provider = resource("known-id", client=sdk)
        ready = AsyncMock(return_value=provider)
        close = AsyncMock(wraps=provider.close)
        with (
            patch.object(provider, "_ready", ready),
            patch.object(provider, "close", close),
        ):
            async with provider as opened:
                assert opened is provider
                (item,) = await provider.context()
                assert (item.source, item.kind, item.data) == (
                    ("sms", "phone_number", {"number": None})
                    if number
                    else ("email", "mailbox", {"address": None})
                )
            close.assert_awaited_once_with()

    run(exercise())


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_wait_for_code_returns_the_code(sdk, resource, tmp_path):
    if resource is PhoneNumber:
        sdk.numbers.messages.list.return_value = page(
            [
                sms_item(body="Support: 021 555 12 34"),
                sms_item(body="Your code: 938271"),
            ]
        )
        expected = "938271"
    else:
        expected = "93 -\t82 - 71"
        sdk.mailboxes.otp.return_value = NS(data=NS(code=expected))

    async def exercise():
        item = resource("known-id", client=sdk)
        assert await item.wait_for_code(timeout=0.05) == expected

    run(exercise())


@pytest.mark.parametrize("resource", [Mailbox])
@pytest.mark.parametrize("resource_id", ["existing"])
@pytest.mark.parametrize("operation", ["enter", "await", "messages", "wait_for_code"])
def test_closed_uninitialized_handle_cannot_enter_or_access_backend(
    sdk, resource, resource_id, operation
):
    async def exercise():
        item = resource(resource_id, client=sdk)
        await item.close()
        with pytest.raises((ExtensionClosed, ToolInvocationError)):
            if operation == "enter":
                async with item:
                    pass
            elif operation == "await":
                await item
            else:
                await getattr(item, operation)()

    run(exercise())
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    for endpoint in (adapter.create, adapter.retrieve, adapter.delete):
        assert endpoint.call_args_list == []


def test_closed_number_cannot_poll_readiness(sdk):
    async def exercise():
        number = PhoneNumber("existing", client=sdk)
        await number.close()
        with pytest.raises(ExtensionClosed):
            await number.wait_ready()

    run(exercise())
    assert sdk.numbers.retrieve.call_args_list == []


def test_thin_adapter_pagination_and_metadata(sdk):
    sdk.numbers.list.side_effect = [page([NS(id="one")], True), page([NS(id="two")])]
    assert [item.id for item in run(numbers.Numbers(client=sdk).list())] == [
        "one",
        "two",
    ]
    run(numbers.Numbers(client=sdk).countries())
    run(numbers.Numbers(client=sdk).capacity("US"))
    sdk.numbers.capacity.assert_awaited_once_with(country="US")


def test_sms_tools_read_without_exposing_send_or_recording_codes(caplog):

    async def run():
        now = datetime.now(timezone.utc)
        item = {
            "id": "one",
            "createdAt": now,
            "occurredAt": now,
            "direction": "inbound",
            "status": "received",
            "detectedSender": "Example",
            "body": "Code 012345",
        }
        number = PhoneNumber("number")
        tools = {tool.name: tool for tool in compile_tools([number])}
        assert set(tools) == {"sms.messages", "sms.wait_for_code"}
        with (
            patch(
                "mobilerun.clients.cloud.resources.numbers.Numbers.messages",
                AsyncMock(return_value=[numbers.MessageItem.model_validate(item)]),
            ),
            patch(
                "mobilerun.clients.cloud.resources.numbers.Numbers.send",
                AsyncMock(
                    return_value=numbers.MessageSendResponse.model_validate(
                        {"data": item}
                    )
                ),
            ),
        ):
            assert (
                await tools["sms.wait_for_code"].invoke({"sender": "example"})
                == "012345"
            )
            history = await tools["sms.messages"].invoke({})
            assert isinstance(history, list) and history[0]["body"] == "Code 012345"
            assert (await number.send("to", "body")).id == "one"
            assert "012345" not in repr(await number.context()) + caplog.text

    asyncio.run(run())


def test_send_returns_message_body_and_recipient(sdk):
    text = "Code 012345"
    outbound_body = f"{text} — sent"
    recipient = "+15551234567"
    number = PhoneNumber("number-id", client=sdk)
    sdk.numbers.messages.send.return_value = NS(
        data=sms_item(direction="outbound", body=outbound_body, peer_number=recipient)
    )

    result = run(number.send("destination", text))
    assert result.id == "m1" and result.body == outbound_body
    assert result.peer_number == recipient


def test_denied_send_never_calls_backend(sdk):
    recipient, body = "+15551234567", "Code 012345"

    def deny(_):
        raise PermissionError("SMS disabled")

    with tool_dispatch_guard(deny):
        with pytest.raises(PermissionError, match="SMS disabled"):
            run(PhoneNumber("number", client=sdk).send(recipient, body))
    sdk.numbers.messages.send.assert_not_awaited()


def test_send_does_not_disclose_recipient_or_sms_body(sdk, caplog):
    target, body = "+15551234567", "code-canary-092132"

    async def error(number_id, *, to, body):
        raise APIStatusError(
            f"Provider rejected {to}: {body}",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://test.invalid")
            ),
            body={"message": body},
        )

    sdk.numbers.messages.send.side_effect = error
    with pytest.raises(CloudAPIError) as caught:
        run(PhoneNumber("number", client=sdk).send(target, body))
    output = "".join(traceback.format_exception(caught.value))
    assert target not in output
    assert body not in output  # The provider may echo the body in its error.
    assert target not in caplog.text and body not in caplog.text
    assert caught.value.__context__ is None and caught.value.__cause__ is None


def sdk_status_error(body, *, status=409):
    response = httpx.Response(
        status, request=httpx.Request("DELETE", "https://example.test")
    )
    return APIStatusError("server secret", response=response, body=body)


def test_not_cancellable_number_release_has_specific_safe_message():
    error = CloudErrorMapper.from_exception(
        sdk_status_error({"code": "not_cancellable", "message": "server secret"}),
        "Numbers.delete",
        label="Release number",
    )
    assert isinstance(error, CloudConflict)
    assert str(error) == (
        "Release number failed (HTTP 409). This number can't be released: "
        "only unpaid pending purchases and active rented numbers can be cancelled."
    )


@pytest.mark.parametrize("body", [None, "invalid json", [], {}, {"code": "other"}])
def test_other_conflicts_keep_generic_message(body):
    error = CloudErrorMapper.from_exception(
        sdk_status_error(body), "Numbers.delete", label="Release number"
    )
    assert type(error) is CloudConflict
    assert str(error) == (
        "Release number failed (HTTP 409). "
        "Wait for the current operation to finish and retry."
    )


def test_not_cancellable_code_for_other_operation_stays_generic():
    error = CloudErrorMapper.from_exception(
        sdk_status_error({"code": "not_cancellable"}), "Mailboxes.delete"
    )
    assert type(error) is CloudConflict


def test_number_create_without_country_reaches_api():
    endpoint = NS(
        create=AsyncMock(
            return_value=NS(data=NS(number_id="n1", state="active", checkout_url=None))
        )
    )
    asyncio.run(numbers.Numbers(client=NS(numbers=endpoint)).create())
    endpoint.create.assert_awaited_once_with()


def test_known_validation_code_is_safe_and_actionable():

    exc = sdk_status_error(
        {"code": "unsupported_country", "message": "SECRET"}, status=422
    )
    error = CloudErrorMapper.from_exception(exc, "Numbers.create")
    assert error.code == "unsupported_number_country"
    assert "mobilerun number countries" in repr(error)
    assert error.server_reason == "SECRET"


def test_unknown_validation_code_keeps_server_reason():

    exc = sdk_status_error({"code": "SECRET", "message": "SECRET"}, status=422)
    error = CloudErrorMapper.from_exception(exc, "Numbers.create")
    assert error.code == "request_failed"
    assert error.server_reason == "SECRET"


def test_known_device_validation_code_is_safe():

    exc = sdk_status_error(
        {"code": "DEVICE_TYPE_UNAVAILABLE", "message": "SECRET"}, status=422
    )
    error = CloudErrorMapper.from_exception(exc, "AsyncMobilerun.create_cloud")
    assert error.code == "device_type_unavailable"
    assert "cloud phone type is unavailable" in repr(error)
    assert error.server_reason == "SECRET"


def test_noninteractive_create_forwards_missing_country(monkeypatch):
    monkeypatch.setattr(group, "is_interactive", lambda: False)
    created = []

    async def phone(**kwargs):
        created.append(kwargs)
        return NS(id="n1", state="active", phone_number="+1")

    monkeypatch.setattr(group, "purchase_number", phone)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--yes"])
    assert result.exit_code == 0, result.output
    assert created[0]["country"] is None


def test_number_create_prompts_for_supported_country(monkeypatch):
    @asynccontextmanager
    async def client(**kwargs):
        yield object()

    monkeypatch.setattr(group, "cloud_client", client)
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(
        group.Numbers,
        "countries",
        AsyncMock(
            return_value=NS(
                data=NS(items=[NS(country="US", name="United States", in_stock=True)])
            )
        ),
    )
    monkeypatch.setattr(group, "select_prompt", AsyncMock(return_value="US"))
    created = []

    async def phone(**kwargs):
        created.append(kwargs)
        return NS(id="n1", state="active", phone_number="+1")

    monkeypatch.setattr(group, "included_available", AsyncMock(return_value=1))
    monkeypatch.setattr(group, "purchase_number", phone)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--yes"])
    assert result.exit_code == 0, result.output
    assert created[0]["country"] == "US"
    assert created[0]["checkout"] == "browser"


@pytest.mark.parametrize("resource", [Mailbox])
def test_context_ownership_and_idempotent_close(resource):
    adapter = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(
                    number_id="new",
                    id="new",
                    address="demo@example.test",
                    state="provisioning",
                    status="active",
                    checkout_url=None,
                )
            )
        ),
        retrieve=AsyncMock(
            return_value=NS(
                data=NS(
                    device_binding=None,
                    phone_number=None,
                    address="demo@example.test",
                    state="active",
                    status="active",
                    checkout_url=None,
                )
            )
        ),
        delete=AsyncMock(),
    )

    async def exercise():
        instance = resource(
            "existing",
            client=NS(
                **{"numbers" if resource is PhoneNumber else "mailboxes": adapter}
            ),
        )
        async with instance as ready:
            assert ready is instance
            assert instance.id == "existing"
        await instance.close()

    asyncio.run(exercise())
    adapter.create.assert_not_awaited()
    adapter.delete.assert_not_awaited()


@pytest.mark.parametrize("resource", [Mailbox])
def test_unawaited_creation_cannot_be_used(resource):
    instance = resource("existing")
    assert instance.id == "existing"
    assert not hasattr(instance, "release")
    assert not hasattr(resource, "create")


@pytest.mark.parametrize("resource", [Mailbox])
def test_creation_failure_does_not_claim_ownership(resource):
    adapter = NS(
        create=AsyncMock(side_effect=ValueError("blocked")), delete=AsyncMock()
    )

    async def exercise():
        with pytest.raises(ValueError, match="blocked"):
            await create_mailbox(client=NS(mailboxes=adapter))

    asyncio.run(exercise())
    adapter.delete.assert_not_awaited()
