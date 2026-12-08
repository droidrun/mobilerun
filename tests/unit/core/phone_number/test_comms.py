"""Phone number and mailbox policy, ownership, polling, and SDK contracts."""

import asyncio
import json
import logging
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
from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import (
    Extension,
    ToolInvocationError,
    compile_tools,
    function,
)
from mobilerun.core.mailbox import CloudMailbox as Mailbox
from mobilerun.core.phone_number import CloudPhoneNumber as PhoneNumber
from mobilerun.core.runs import ActionRecording
from mobilerun.errors import CloudConflict, ExtensionClosed
from mobilerun.errors.base import is_value_safe
from mobilerun.errors.cloud import CloudAPIError
from mobilerun.models import SmsMessage
from mobilerun.models.billing import Billing
from mobilerun.utils import codes
from mobilerun.utils.codes import extract_code
from mobilerun.utils.json.redaction import safe_json
from mobilerun.utils.redaction import Redactor, secret_scope
from mobilerun.utils.tools.dispatch import tool_dispatch_guard
from tests.support.devices import fake_device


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
                data=NS(address="test@example.com", status="active", checkout_url=None)
            )
        ),
        list=AsyncMock(return_value=page([NS(id="existing-mailbox", address=None)])),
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


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
@pytest.mark.parametrize(
    "billing,enabled,expected",
    [
        (None, "included", "included_only"),
        (None, "paid", "included"),
        ("paid", "no_commerce", "included"),
        ("included", "no_commerce", "included_only"),
        ("included", "paid", "included_only"),
    ],
)
def test_create_billing(sdk, monkeypatch, resource, billing, enabled, expected):
    monkeypatch.setenv("MOBILERUN_BILLING", enabled)
    assert get_settings().MOBILERUN_BILLING == enabled
    item = run(resource(client=sdk, billing=billing))
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    adapter.create.assert_awaited_once_with(billing_preference=expected)
    assert item.id


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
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
        run(resource(client=sdk, billing="included"))
    assert adapter.create.await_count == 1


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_resource_requires_id_get_verifies_and_list_is_full(sdk, resource):
    with pytest.raises(RuntimeError, match="Await"):
        _ = resource().id
    with pytest.raises(ValueError):
        resource("")
    assert resource("existing").id == "existing"
    item = run(resource("existing", client=sdk))
    adapter = sdk.numbers if resource is PhoneNumber else sdk.mailboxes
    adapter.retrieve.assert_awaited_once_with("existing")
    assert item.id == "existing"
    assert run(resource.list(client=sdk))[0].id.startswith("existing-")
    run(item.release())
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
def test_history_masks_codes_in_direct_recording(
    sdk, resource, message, typed, tmp_path
):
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
        async with (
            fake_device() as device,
            ActionRecording(device, runs_dir=tmp_path) as recording,
        ):
            history = await item.messages()
            assert [getattr(entry, field) for entry in history] == [message]
            if not typed:
                assert not recording.redactor
                return
            for text in typed:
                await device.type(text)
            recording.finish("succeeded")
        rows = (recording.run_dir / "steps.jsonl").read_text().splitlines()
        if [json.loads(row)["args"]["text"] for row in rows] != ["***"] * len(typed):
            pytest.fail(
                "Message history codes leaked into recorded typing", pytrace=False
            )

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
def test_wait_for_code_masks_the_returned_code(sdk, resource, tmp_path):
    if resource is PhoneNumber:
        sdk.numbers.messages.list.return_value = page(
            [
                sms_item(body="Support: 021 555 12 34"),
                sms_item(body="Your code: 938271"),
            ]
        )
        expected, grouped = "938271", "938 271"
    else:
        expected, grouped = "93 -\t82 - 71", "93 -\t82 - 71"
        sdk.mailboxes.otp.return_value = NS(data=NS(code=expected))

    async def exercise():
        item = resource("known-id", client=sdk)
        async with (
            fake_device() as device,
            ActionRecording(device, runs_dir=tmp_path) as recording,
        ):
            assert await item.wait_for_code(timeout=0.05) == expected
            await device.type("938271")
            await device.type(grouped)
            recording.finish("succeeded")
        rows = (recording.run_dir / "steps.jsonl").read_text().splitlines()
        if [json.loads(row)["args"]["text"] for row in rows] != ["***", "***"]:
            pytest.fail("Polled code leaked into recorded typing", pytrace=False)

    run(exercise())


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
@pytest.mark.parametrize("resource_id", [None, "existing"], ids=["new", "existing"])
@pytest.mark.parametrize("operation", ["enter", "await", "wait_until_paid", "release"])
def test_closed_uninitialized_handle_cannot_enter_or_access_backend(
    sdk, resource, resource_id, operation
):
    async def exercise():
        item = resource(resource_id, client=sdk)
        await item.close()
        with pytest.raises(ExtensionClosed):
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
    assert [
        item.id
        for item in run(numbers.Numbers(billing=Billing.INCLUDED, client=sdk).list())
    ] == [
        "one",
        "two",
    ]
    run(numbers.Numbers(billing=Billing.INCLUDED, client=sdk).countries())
    run(numbers.Numbers(billing=Billing.INCLUDED, client=sdk).capacity("US"))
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


def test_send_tool_result_serializes_and_masks_code(sdk):
    text = "Code 012345"
    outbound_body = f"{text} — sent"
    recipient = "+15551234567"
    number = PhoneNumber("number-id", client=sdk)
    sdk.numbers.messages.send.return_value = NS(
        data=sms_item(direction="outbound", body=outbound_body, peer_number=recipient)
    )

    class Caller(Extension):
        @function
        async def send(self) -> SmsMessage:
            message = await number.send("destination", text)
            assert message.body == outbound_body and message.peer_number == recipient
            return message

    (tool,) = compile_tools([Caller()])
    with secret_scope() as redactor:
        result = run(tool.invoke({}))
        assert isinstance(result, dict)
        assert result["id"] == "m1" and result["body"] == outbound_body
        assert result["peer_number"] == recipient
        assert result["occurred_at"] == "2026-01-01T00:00:00Z"
        assert safe_json(result, redactor) == {
            **result,
            "body": "***",
            "peer_number": "***",
        }


@pytest.mark.parametrize("isolated", [False, True], ids=["enclosing", "isolated"])
def test_sensitive_tool_send_masks_result_only_in_its_run(sdk, isolated):
    body, recipient = "Your code is 482913", "+15551234567"
    number = PhoneNumber("number-id", client=sdk, billing="paid")
    sdk.numbers.messages.send.return_value = NS(
        data=sms_item(direction="outbound", body=body, peer_number=recipient)
    )

    class Caller(Extension):
        @function(sensitive_parameters=("target",))
        async def send(self, target: str) -> SmsMessage:
            return await number.send(target, "message")

    (tool,) = compile_tools([Caller()])
    with secret_scope() as enclosing:
        with secret_scope(redactor=Redactor() if isolated else None) as active:
            result = run(tool.invoke({"target": "original-target"}))
            assert isinstance(result, dict)
            assert result["body"] == body and result["peer_number"] == recipient
            masked = {**result, "body": "***", "peer_number": "***"}
            assert safe_json(result, active) == masked
            assert active.redact("original-target") == "original-target"
        assert safe_json(result, enclosing) == (result if isolated else masked)


def test_send_masks_body_and_recipient_in_recorder_outside_isolated_scope(
    sdk, tmp_path
):
    body, recipient = "ok", "+15551234567"
    sdk.numbers.messages.send.return_value = NS(
        data=sms_item(direction="outbound", body=body, peer_number=recipient)
    )

    async def exercise():
        async with (
            fake_device() as device,
            ActionRecording(device, runs_dir=tmp_path) as recorder,
        ):
            with secret_scope(redactor=Redactor()):
                await PhoneNumber("number", billing="paid", client=sdk).send(
                    recipient, body
                )
            await device.type(body)
            await device.type(recipient)
        return recorder.run_dir

    directory = run(exercise())
    rows = (directory / "steps.jsonl").read_text().splitlines()
    assert [json.loads(row)["args"]["text"] for row in rows] == ["***", "***"]


def test_denied_send_does_not_register_secrets(sdk):
    recipient, body = "+15551234567", "Code 012345"

    def deny(_):
        raise PermissionError("SMS disabled")

    with secret_scope() as redactor, tool_dispatch_guard(deny):
        with pytest.raises(PermissionError, match="SMS disabled"):
            run(PhoneNumber("number", billing="paid", client=sdk).send(recipient, body))
        assert not redactor
    sdk.numbers.messages.send.assert_not_awaited()


def test_send_does_not_disclose_recipient_or_sms_body(sdk, caplog):
    target, body = "+15551234567", "code-canary-092132"

    async def error(number_id, *, to, body):
        logging.getLogger(__name__).warning("SMS to %s: %s", to, body)
        raise APIStatusError(
            f"Provider rejected {to}: {body}",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://test.invalid")
            ),
            body={"message": body},
        )

    sdk.numbers.messages.send.side_effect = error
    with secret_scope() as redactor:
        with pytest.raises(CloudAPIError) as caught:
            run(PhoneNumber("number", billing="paid", client=sdk).send(target, body))
        assert not redactor
    output = "".join(traceback.format_exception(caught.value)) + caplog.text
    assert target not in output and body not in output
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
    )
    assert isinstance(error, CloudConflict)
    assert str(error) == (
        "Release number failed (HTTP 409). This number can't be released: "
        "only unpaid pending purchases and active rented numbers can be cancelled."
    )
    assert is_value_safe(error)


@pytest.mark.parametrize("body", [None, "invalid json", [], {}, {"code": "other"}])
def test_other_conflicts_keep_generic_message(body):
    error = CloudErrorMapper.from_exception(sdk_status_error(body), "Numbers.delete")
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
    asyncio.run(
        numbers.Numbers(billing=Billing.PAID, client=NS(numbers=endpoint)).create()
    )
    endpoint.create.assert_awaited_once_with(billing_preference="included")


def test_known_validation_code_is_safe_and_actionable():

    exc = sdk_status_error(
        {"code": "unsupported_country", "message": "SECRET"}, status=422
    )
    error = CloudErrorMapper.from_exception(exc, "Numbers.create")
    assert "mobilerun number countries" in str(error)
    assert "SECRET" not in str(error)


def test_unknown_validation_code_does_not_leak():

    exc = sdk_status_error({"code": "SECRET", "message": "SECRET"}, status=422)
    assert "SECRET" not in str(CloudErrorMapper.from_exception(exc, "Numbers.create"))


def test_known_device_validation_code_is_safe():

    exc = sdk_status_error(
        {"code": "DEVICE_TYPE_UNAVAILABLE", "message": "SECRET"}, status=422
    )
    result = str(CloudErrorMapper.from_exception(exc, "AsyncMobilerun.create_cloud"))
    assert "cloud phone type is unavailable" in result
    assert "SECRET" not in result


def test_noninteractive_create_forwards_missing_country(monkeypatch):
    monkeypatch.setattr(group, "is_interactive", lambda: False)
    created = []

    async def phone(**kwargs):
        created.append(kwargs)
        return NS(id="n1")

    monkeypatch.setattr(group, "PhoneNumber", phone)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--billing", "paid", "--yes"])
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
        return NS(id="n1")

    phone.included_available = AsyncMock(return_value=1)
    monkeypatch.setattr(group, "PhoneNumber", phone)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--billing", "paid", "--yes"])
    assert result.exit_code == 0, result.output
    assert created[0]["country"] == "US"
    assert created[0]["checkout"] == "browser"


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("keep", [False, True])
def test_context_ownership_and_idempotent_close(resource, existing, keep):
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
            "existing" if existing else None,
            client=NS(
                **{"numbers" if resource is PhoneNumber else "mailboxes": adapter}
            ),
            billing="paid",
            keep=keep,
        )
        async with instance as ready:
            assert ready is instance
            assert instance.id == ("existing" if existing else "new")
        await instance.close()

    asyncio.run(exercise())
    assert adapter.create.await_count == (0 if existing else 1)
    assert adapter.delete.await_count == (1 if not existing and not keep else 0)


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_unawaited_creation_cannot_be_used(resource):
    instance = resource()
    with pytest.raises(RuntimeError, match="Await"):
        _ = instance.id
    with pytest.raises(RuntimeError, match="Await"):
        asyncio.run(instance.release())
    assert not hasattr(resource, "create")


@pytest.mark.parametrize("resource", [PhoneNumber, Mailbox])
def test_creation_failure_does_not_claim_ownership(resource):
    adapter = NS(
        create=AsyncMock(side_effect=ValueError("blocked")), delete=AsyncMock()
    )

    async def exercise():
        instance = resource(
            client=NS(
                **{"numbers" if resource is PhoneNumber else "mailboxes": adapter}
            ),
            billing="paid",
        )
        with pytest.raises(ValueError, match="blocked"):
            await instance
        await instance.close()

    asyncio.run(exercise())
    adapter.delete.assert_not_awaited()
