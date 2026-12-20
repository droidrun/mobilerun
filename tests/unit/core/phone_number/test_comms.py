"""Phone number and mailbox policy, ownership, polling, and SDK contracts."""

import asyncio
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError, AsyncMobilerun, AsyncPhoneNumber

import mobilerun.cli.phone_number as group
from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.core.operator import Operator
from mobilerun.core.phone_number import cloud, messages, wait_for_code
from mobilerun.errors import CloudConflict
from mobilerun.errors.cloud import CloudAPIError
from mobilerun.models import SmsMessage
from mobilerun.utils import codes
from mobilerun.utils.checkout import presentation
from mobilerun.utils.codes import extract_code
from mobilerun.utils.tools.dispatch import tool_dispatch_guard
from tests.support.cloud import REQUEST_DEFAULTS


def run(coro):
    async def execute():
        return await coro

    return asyncio.run(execute())


def test_shared_code_poller_returns_code_for_sender():

    async def fetch(sender):
        return "123456" if sender == "example" else None

    assert run(codes.wait_for_code(fetch, sender="example")) == "123456"


def page(items, has_next=False):
    return NS(items=items, pagination=NS(page=1, pages=1, has_next=has_next))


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
                "kind": "message",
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
        cloud.send("number-id", "destination", "hello", client=sdk)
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
    assert run(messages(AsyncPhoneNumber(sdk, "number-id"))) == [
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
    assert run(messages(AsyncPhoneNumber(sdk, "number-id"), after=after)) == []
    assert (
        sdk.numbers.messages.list.await_args.kwargs["since"] == "2026-01-01T00:00:00Z"
    )


@pytest.mark.parametrize(
    "optional", [{}, dict(body=None, peer_number=None, detected_sender=None)]
)
def test_mapping_tolerates_missing_optional_fields(sdk, optional):
    item = sms_item(**optional)
    sdk.numbers.messages.list.return_value = page([item])
    (result,) = run(messages(AsyncPhoneNumber(sdk, "number-id")))
    assert result == SmsMessage(
        id="m1", direction="inbound", status="received", occurred_at=item.occurred_at
    )


def test_mapping_ignores_unknown_status_and_extra_fields(sdk):
    item = sms_item(status="new-provider-status", extra="provider-only")
    sdk.numbers.messages.list.return_value = page([item])
    (result,) = run(messages(AsyncPhoneNumber(sdk, "number-id")))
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
        "kind": "message",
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
    number = AsyncPhoneNumber(sdk, "number-id")
    assert run(wait_for_code(number, sender="example", after=after)) == "012345"
    args = sdk.numbers.messages.list.await_args
    assert args.args == ("number-id",)
    assert args.kwargs["direction"] == "inbound"
    assert args.kwargs["since"] == after.isoformat().replace("+00:00", "Z")


def test_wait_timeout_is_safe(sdk):
    item = AsyncPhoneNumber(sdk, "id")
    with pytest.raises(TimeoutError):
        run(wait_for_code(item, timeout=0.001))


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
def test_history_preserves_message_content(sdk, message, typed, tmp_path):
    sdk.numbers.messages.list.return_value = page([sms_item(body=message)])

    async def exercise():
        history = await messages(AsyncPhoneNumber(sdk, "known-id"))
        assert [entry.body for entry in history] == [message]

    run(exercise())


def test_sms_wait_does_not_guess_a_code_from_a_grouped_message(sdk):
    sdk.numbers.messages.list.return_value = page(
        [sms_item(body="Your code: 12 34 56 10 minutes")]
    )
    with pytest.raises(TimeoutError):
        run(wait_for_code(AsyncPhoneNumber(sdk, "known-id"), timeout=0.05))


def test_wait_for_code_returns_the_code(sdk, tmp_path):
    sdk.numbers.messages.list.return_value = page(
        [
            sms_item(body="Support: 021 555 12 34"),
            sms_item(body="Your code: 938271"),
        ]
    )

    async def exercise():
        item = AsyncPhoneNumber(sdk, "known-id")
        assert await wait_for_code(item, timeout=0.05) == "938271"

    run(exercise())


def test_thin_adapter_pagination_and_metadata(sdk):
    sdk.numbers.list.side_effect = [page([NS(id="one")], True), page([NS(id="two")])]
    assert [item.id for item in run(numbers.Numbers(client=sdk).list())] == [
        "one",
        "two",
    ]
    run(numbers.Numbers(client=sdk).countries())
    run(numbers.Numbers(client=sdk).capacity("US"))
    sdk.numbers.capacity.assert_awaited_once_with(country="US", **REQUEST_DEFAULTS)


def test_send_returns_message_body_and_recipient(sdk):
    text = "Code 012345"
    outbound_body = f"{text} — sent"
    recipient = "+15551234567"
    number = AsyncPhoneNumber(sdk, "number-id")
    sdk.numbers.messages.send.return_value = NS(
        data=sms_item(direction="outbound", body=outbound_body, peer_number=recipient)
    )

    result = run(cloud.send(number.id, "destination", text, client=sdk))
    assert result.id == "m1" and result.body == outbound_body
    assert result.peer_number == recipient


def test_denied_send_never_calls_backend(sdk):
    recipient, body = "+15551234567", "Code 012345"

    def deny(_):
        raise PermissionError("SMS disabled")

    with tool_dispatch_guard(deny):
        with pytest.raises(PermissionError, match="SMS disabled"):
            run(cloud.send("number", recipient, body, client=sdk))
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
        run(cloud.send("number", target, body, client=sdk))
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

    async def buy(country, plan, payment_timeout):
        created.append(country)
        return "n1"

    monkeypatch.setattr(group, "_buy_number", buy)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--yes"])
    assert result.exit_code == 0, result.output
    assert created == [None]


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
    monkeypatch.setattr(group, "_included_remaining", AsyncMock(return_value=1))
    created = []

    async def buy(country, plan, payment_timeout):
        created.append((country, plan, payment_timeout))
        return "n1"

    monkeypatch.setattr(group, "_buy_number", buy)
    monkeypatch.setattr(
        group.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1"))),
    )
    result = CliRunner().invoke(group.number, ["create", "--yes"])
    assert result.exit_code == 0, result.output
    assert created == [("US", None, 600)]


def test_buy_number_normalizes_country_and_opens_browser_checkout(monkeypatch):
    create = AsyncMock(return_value=NS(data=NS(number_id="n1")))
    monkeypatch.setattr(group.Numbers, "create", create)
    assert asyncio.run(group._buy_number(" us ", "rent", 30)) == "n1"
    assert create.await_args.kwargs == {
        "billing_preference": "rent",
        "on_checkout": presentation.browser_checkout,
        "payment_timeout": 30,
        "country": "US",
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "wrapped", [False, pytest.param(True, marks=pytest.mark.functions)]
)
async def test_sdk_inbound_pager_and_code_tools(caplog, polling_clock, wrapped):
    from mobilerun.macro import MacroPlayer, MacroStep
    from tests.support.devices import fake_device

    loop = asyncio.get_running_loop()
    calls = []

    def respond(request):
        assert request.method == "GET"
        assert request.url.params["direction"] == "inbound"
        assert asyncio.get_running_loop() is loop
        calls.append(request)
        number.id = "changed"
        page = int(request.url.params.get("page", "1"))
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": str(page),
                        "kind": "message",
                        "direction": "inbound",
                        "status": "received",
                        "createdAt": "2026-01-01T00:00:00Z",
                        "occurredAt": "2026-01-01T00:00:00Z",
                        "body": "Code 012345" if page == 2 else "Code 9876",
                        "detectedSender": (
                            "Bank" if polling_clock.now == 1 and page == 2 else "Other"
                        ),
                    }
                ],
                "pagination": {
                    "page": page,
                    "pages": 2,
                    "hasNext": page == 1,
                    "pageSize": 1,
                    "total": 2,
                },
            },
        )

    async with AsyncMobilerun(
        api_key="offline",
        base_url="https://example.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        number = AsyncPhoneNumber(client, "line")
        selected = number
        if wrapped:
            from mobilerun_functions._internal.bindings import bind
            from mobilerun_functions._internal.common import LoopOwner

            selected = bind(number, LoopOwner(loop))
        operator = Operator(extensions=[selected, AsyncPhoneNumber(client, "other")])
        tools = {t.name: t for t in operator.tools()}
        assert set(tools) == {"phone_number_messages", "phone_number_wait_for_code"}
        assert not calls
        args = {"id": "line", "after": "2026-01-01T00:00:00Z"}

        async def poll():
            return await tools["phone_number_wait_for_code"].invoke(
                {**args, "sender": "bank", "timeout": 3}
            )

        code = (
            await asyncio.to_thread(lambda: asyncio.run(poll()))
            if wrapped
            else await poll()
        )
        assert code == "012345"
        assert polling_clock.now == 1
        history = await tools["phone_number_messages"].invoke(args)
        assert [m["id"] for m in history] == ["1", "2"]
        step = MacroStep(
            schema_version=3,
            i=1,
            action="extension_call",
            args={"name": "extensions.phone_number_messages", "arguments": args},
        )
        await MacroPlayer(fake_device(), extensions=operator.extensions).play_step(step)
        assert [int(r.url.params.get("page", "1")) for r in calls] == [1, 2] * 4
        assert [r.url.path for r in calls] == ["/numbers/phones/line/messages"] * 8
        assert all(r.url.params["since"] == args["after"] for r in calls)
        assert "012345" not in repr(await operator.context()) + caplog.text
        assert not client.is_closed()


def test_mixed_grant_denies_host_sms_before_dispatch(sdk):
    from tests.support.devices import fake_device

    operator = Operator(extensions=[AsyncPhoneNumber(sdk, "number"), fake_device().tap])

    def guard(call):
        if call.canonical_name in operator.blocked_sends():
            raise PermissionError("SMS disabled")

    with (
        tool_dispatch_guard(guard),
        pytest.raises(PermissionError, match="SMS disabled"),
    ):
        run(cloud.send("number", "recipient", "body", client=sdk))
    sdk.numbers.messages.send.assert_not_awaited()
