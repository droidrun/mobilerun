"""Cloud commerce policy, offline SDK transport, and public error contracts."""

import ast
import asyncio
import traceback
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncMobilerun,
)

from mobilerun.clients.cloud import client as cloud_connection
from mobilerun.clients.cloud import (
    mailboxes,
    numbers,
    proxies,
    secrets,
    tasks,
)
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.core.workspace import Workspace
from mobilerun.errors import (
    BillingError,
    CloudAPIError,
    CloudAuthenticationError,
    CloudConflict,
    CloudConnectionError,
    CloudPermissionDenied,
    CloudRateLimited,
    CloudResourceNotFound,
    CloudServiceUnavailable,
    CloudTimeout,
    CloudValidationError,
    CredentialFormatError,
    CredentialReadError,
)
from mobilerun.errors.cloud import (
    CloudTaskCredentialInvalid,
    CloudTaskCredentialServiceUnavailable,
)
from mobilerun.models.billing import Billing
from tests.support.paths import REPO_ROOT


def test_sdk_factory_requires_valid_explicit_billing_before_transport():
    with pytest.raises(TypeError, match="billing"):
        cloud_connection.cloud_client("fake")
    with pytest.raises(
        BillingError, match="cloud_client.*given.*requires.*MOBILERUN_BILLING"
    ):
        cloud_connection.cloud_client("fake", billing="invalid")


class _TransportReached(BaseException):
    pass


@pytest.mark.parametrize("mode", [Billing.NO_COMMERCE, Billing.INCLUDED])
def test_paid_proxy_refuses_lower_modes_before_transport(mode):
    with pytest.raises(
        BillingError, match="Buy Connect proxy.*requires billing='paid'"
    ):
        asyncio.run(proxies.Proxies(billing=mode).buy("US"))


def test_free_boundaries_accept_no_commerce():
    retrieve = AsyncMock(return_value="result")
    client = NS(
        numbers=NS(retrieve=retrieve),
        credentials=NS(packages=NS(list=AsyncMock(return_value=NS(data=[])))),
    )

    async def run():
        assert (
            await numbers.Numbers(client=client, billing=Billing.NO_COMMERCE).retrieve(
                "id"
            )
            == "result"
        )
        assert (
            await secrets.Vault(
                client=client, billing=Billing.NO_COMMERCE
            ).list_package("package")
            == []
        )

    asyncio.run(run())


def test_core_objects_snapshot_settings_billing(monkeypatch):
    from mobilerun.core.credentials import CloudCredentials
    from mobilerun.core.mailbox import CloudMailbox as Mailbox
    from mobilerun.core.operator.cloud import CloudTaskOperator
    from mobilerun.core.phone_number import CloudPhoneNumber as PhoneNumber

    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
    assert get_settings().MOBILERUN_BILLING is Billing.PAID
    instances = [
        CloudTaskOperator(client=AsyncMock(spec=AsyncMobilerun)),
        PhoneNumber("existing"),
        CloudCredentials(api_key="fake"),
    ]
    mailbox = Mailbox("existing")
    modes = []

    @asynccontextmanager
    async def sdk(*args, billing):
        modes.append(billing)
        yield NS(
            mailboxes=NS(
                retrieve=AsyncMock(
                    return_value=NS(
                        data=NS(status="active", address="test@example.test")
                    )
                )
            )
        )

    monkeypatch.setattr(cloud_connection, "cloud_client", sdk)
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    assert all(instance._billing is Billing.PAID for instance in instances)

    async def open_mailbox():
        return await mailbox

    assert asyncio.run(open_mailbox()).address == "test@example.test"
    assert modes == [Billing.PAID]


@pytest.mark.parametrize(
    "resource",
    ["numbers", "mailboxes", "Connect proxies"],
)
@pytest.mark.parametrize("setting", list(Billing))
@pytest.mark.parametrize(
    "explicit", [None, *Billing, "paid", "included", "no_commerce"]
)
def test_policy_matrix(monkeypatch, resource, setting, explicit):
    monkeypatch.setenv("MOBILERUN_BILLING", setting)
    effective = setting if explicit is None else Billing(explicit)
    blocked = effective is Billing.NO_COMMERCE or (
        effective is Billing.INCLUDED and resource == "Connect proxies"
    )
    if resource == "Connect proxies":
        # Stop at the client factory, even when the purchase is authorized.
        def client(*args, **kwargs):
            raise _TransportReached

        monkeypatch.setattr(cloud_connection, "cloud_client", client)
        if not blocked:
            with pytest.raises(_TransportReached):
                asyncio.run(proxies.Proxies(billing=explicit).buy("US"))
            return

        def call():
            return proxies.Proxies(billing=explicit).buy("US")

    else:
        adapter = {"numbers": numbers, "mailboxes": mailboxes}[resource]
        endpoint = AsyncMock(
            return_value=NS(
                id="created",
                data=NS(
                    number_id="created",
                    id="created",
                    state="active",
                    status="active",
                    checkout_url=None,
                ),
            )
        )
        client = NS(**{resource: NS(create=endpoint)})

        def call():
            return _creator(adapter, client, explicit)()

    if blocked:
        with pytest.raises(BillingError, match="given.*requires.*MOBILERUN_BILLING"):
            asyncio.run(call())
        if resource != "Connect proxies":
            endpoint.assert_not_called()
    else:
        expected = "included_only" if effective is Billing.INCLUDED else "included"
        asyncio.run(call())
        assert endpoint.call_args.kwargs["billing_preference"] == expected


@pytest.mark.parametrize(
    "adapter,resource",
    [(numbers, "numbers"), (mailboxes, "mailboxes")],
)
@pytest.mark.parametrize("mode", list(Billing))
def test_resource_calls_cannot_skip_policy(adapter, resource, mode):
    create = AsyncMock(
        return_value=NS(
            id="created",
            data=NS(
                number_id="created",
                id="created",
                state="active",
                status="active",
                checkout_url=None,
            ),
        )
    )
    client = NS(**{resource: NS(create=create)})
    if mode is Billing.NO_COMMERCE:
        with pytest.raises(ValueError):
            asyncio.run(_creator(adapter, client, mode)())
        create.assert_not_awaited()
    else:
        asyncio.run(_creator(adapter, client, mode)())
        expected = "included_only" if mode is Billing.INCLUDED else "included"
        create.assert_awaited_once_with(billing_preference=expected)


@pytest.mark.parametrize(
    "adapter,resource",
    [(numbers, "numbers"), (mailboxes, "mailboxes")],
)
@pytest.mark.parametrize(
    "field", ["billing", "billingPreference", "billing_preference", "proxy"]
)
def test_extra_body_cannot_override_commerce_policy(adapter, resource, field):
    create = AsyncMock()
    client = NS(**{resource: NS(create=create)})
    with pytest.raises(ValueError):
        asyncio.run(_creator(adapter, client, "included")(extra_body={field: "rent"}))
    create.assert_not_awaited()


def _offline_sdk(handler):
    return AsyncMobilerun(
        api_key="test",
        base_url="https://sdk.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _creator(adapter, client, billing):
    resource = numbers.Numbers if adapter is numbers else mailboxes.Mailboxes
    return resource(client=client, billing=billing).create


@pytest.mark.parametrize("adapter", [numbers, mailboxes])
@pytest.mark.parametrize(
    "field", ["billing", "billingPreference", "billing_preference", "proxy"]
)
def test_extra_body_cannot_reach_transport(adapter, field):
    seen = []

    async def run():
        async with _offline_sdk(
            lambda request: seen.append(request) or httpx.Response(400)
        ) as client:
            with pytest.raises(ValueError):
                await _creator(adapter, client, "included")(extra_body={field: "rent"})

    asyncio.run(run())
    assert not seen


def test_policy_rejects_invalid_billing_without_exposing_value() -> None:
    canary = "invalid-billing-canary"
    with pytest.raises(BillingError) as error:
        BillingPolicy(canary).require(Billing.PAID, "Create cloud phone")
    assert error.value.code == "invalid_billing"
    assert canary not in str(error.value)
    assert canary not in "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None and error.value.__context__ is None
    assert error.value.detail is None


def test_core_billing_boundaries_redact_invalid_values():
    from mobilerun.core.credentials import CloudCredentials
    from mobilerun.core.mailbox import CloudMailbox
    from mobilerun.core.operator.cloud import CloudTaskOperator
    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.core.proxy.account import purchase_connect_proxy
    from mobilerun.core.webhooks.cloud import CloudWebhooks

    canary = "invalid-billing-canary"
    for call in (
        lambda: CloudMailbox("id", billing=canary),
        lambda: CloudPhoneNumber("id", billing=canary),
        lambda: CloudTaskOperator(client=NS(), billing=canary),
        lambda: CloudCredentials(billing=canary),
        lambda: CloudWebhooks(billing=canary),
        lambda: asyncio.run(CloudMailbox.list(billing=canary)),
        lambda: asyncio.run(CloudPhoneNumber.included_available("US", billing=canary)),
        lambda: asyncio.run(purchase_connect_proxy("US", billing=canary)),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        assert canary not in "".join(traceback.format_exception(caught.value)), call
        assert isinstance(caught.value, BillingError)


@pytest.mark.parametrize("adapter", [numbers, mailboxes])
@pytest.mark.parametrize(
    "mode,expected", [("included", "included_only"), ("paid", "included")]
)
def test_number_and_mailbox_billing_serialized(adapter, mode, expected):
    import json

    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400, json={"message": "test rejection"})

    async def run():
        async with _offline_sdk(handler) as client:
            with pytest.raises(CloudAPIError):
                await _creator(adapter, client, mode)()

    asyncio.run(run())
    assert bodies[0]["billingPreference"] == expected


@pytest.mark.parametrize("resource", ["number", "mailbox", "buy"])
@pytest.mark.parametrize("extra", ["extra_body", "extra_query"])
@pytest.mark.parametrize(
    "field", ["proxy", "connect", "billing", "billingPreference", "billingMode"]
)
def test_commerce_fields_in_extras_never_reach_real_transport(
    monkeypatch, resource, extra, field
):
    seen = []

    async def run():
        async with _offline_sdk(
            lambda request: seen.append(request) or httpx.Response(400)
        ) as client:
            extras = {extra: {field: {"country": "DE"}}}
            # Deliberately send invalid fields to exercise runtime commerce guards.
            with pytest.raises(ValueError):
                if resource == "number":
                    await cast(
                        Callable[..., Awaitable[object]],
                        numbers.Numbers(client=client, billing=Billing.PAID).create,
                    )(**extras)
                elif resource == "mailbox":
                    await cast(
                        Callable[..., Awaitable[object]],
                        mailboxes.Mailboxes(client=client, billing=Billing.PAID).create,
                    )(**extras)
                else:
                    await cast(
                        Callable[..., Awaitable[object]],
                        proxies.Proxies(client=client, billing=Billing.PAID).buy,
                    )("DE", **extras)

    asyncio.run(run())
    assert not seen


def test_cloud_helpers_do_not_import_sdk():
    """Checkout and error helpers are not independent transport boundaries."""
    # The error mapper recognizes SDK exceptions but does not make requests.
    for name in ("payments", "device_flow", "signed_http"):
        path = REPO_ROOT / "mobilerun/clients/cloud" / f"{name}.py"
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith("mobilerun_sdk") for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("mobilerun_sdk")


def test_sdk_cloud_boundaries_enforce_billing_minimum():
    for path in (REPO_ROOT / "mobilerun/clients/cloud").glob("*.py"):
        if path.stem in {
            "billing_policy",
            "errors",
            "payments",
            "resource",
        }:
            continue  # Helpers do not expose billable cloud operations.
        tree = ast.parse(path.read_text())
        for adapter in (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and any(ast.unparse(base) == "CloudResource" for base in node.bases)
        ):
            for method in adapter.body:
                if isinstance(
                    method, ast.AsyncFunctionDef
                ) and not method.name.startswith("_"):
                    assert any(
                        isinstance(call, ast.Call)
                        and (
                            ast.unparse(call.func)
                            == "self._billing_policy(billing).require_task_run"
                            or (
                                ast.unparse(call.func)
                                in {"self._request", "policy.require"}
                                and any(
                                    ast.unparse(arg).startswith("Billing.")
                                    for arg in call.args
                                )
                            )
                        )
                        for call in ast.walk(method)
                    ), (path, method.name)
        assert "mobilerun.core" not in path.read_text(), path


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (422, "credential_reference_invalid", CloudTaskCredentialInvalid),
        (503, "credential_service_unavailable", CloudTaskCredentialServiceUnavailable),
    ],
)
def test_task_run_raises_typed_credential_error(status, code, expected):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://example.test/tasks")
    )
    remote = APIStatusError("private detail", response=response, body={"code": code})
    sdk = NS(tasks=NS(run=AsyncMock(side_effect=remote)))
    with pytest.raises(expected) as caught:
        asyncio.run(tasks.Tasks(client=sdk, billing="paid").run())
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert "private detail" not in str(caught.value)


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, CloudAuthenticationError),
        (403, CloudPermissionDenied),
        (404, CloudResourceNotFound),
        (409, CloudConflict),
        (400, CloudValidationError),
        (422, CloudValidationError),
        (429, CloudRateLimited),
        (500, CloudServiceUnavailable),
        (503, CloudServiceUnavailable),
    ],
)
@pytest.mark.parametrize("boundary", ["number", "mailbox", "vault", "task", "app"])
def test_sdk_errors_are_typed_and_detached(status, expected, boundary, monkeypatch):
    response = httpx.Response(
        status,
        headers={"x-request-id": "req-safe"},
        request=httpx.Request("GET", "https://private.test/signed?token=secret"),
    )
    error = APIStatusError(
        "secret request body", response=response, body={"password": "secret"}
    )
    endpoint = AsyncMock(side_effect=error)
    if boundary == "number":
        coroutine = numbers.Numbers(
            billing="included", client=NS(numbers=NS(retrieve=endpoint))
        ).retrieve("id")
    elif boundary == "mailbox":
        coroutine = mailboxes.Mailboxes(
            billing="included", client=NS(mailboxes=NS(retrieve=endpoint))
        ).retrieve("id")
    elif boundary == "vault":
        coroutine = secrets.Vault(
            client=NS(credentials=NS(packages=NS(list=endpoint))), billing="included"
        ).list_package("package")
    elif boundary == "task":
        coroutine = tasks.Tasks(
            client=NS(tasks=NS(get_status=endpoint)), billing="included"
        ).status("id")
    else:
        from contextlib import nullcontext

        monkeypatch.setattr(
            cloud_connection,
            "cloud_client",
            lambda *a, **kw: nullcontext(NS(apps=NS(retrieve=endpoint))),
        )
        coroutine = Workspace(billing=Billing.INCLUDED).get_app("id")
    with pytest.raises(expected) as raised:
        asyncio.run(coroutine)
    assert isinstance(raised.value, CloudAPIError)
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    message = str(raised.value)
    assert f"HTTP {status}" in message
    rendered = "".join(traceback.format_exception(raised.value))
    assert "req-safe" not in rendered and "secret request body" not in rendered
    assert "private.test" not in rendered


@pytest.mark.parametrize(
    "error_type,expected",
    [(APIConnectionError, CloudConnectionError), (APITimeoutError, CloudTimeout)],
)
def test_transport_errors(error_type, expected):
    error = error_type(request=httpx.Request("GET", "https://private.test"))
    client = NS(tasks=NS(get_status=AsyncMock(side_effect=error)))
    with pytest.raises(expected) as raised:
        asyncio.run(tasks.Tasks(client=client, billing="included").status("id"))
    assert raised.value.__cause__ is None and raised.value.__context__ is None


@pytest.mark.parametrize("content", ["{broken", "[]", '{"api_key": 123}'])
def test_corrupt_credentials_are_not_silent_logout(tmp_path, content):
    path = tmp_path / "credentials.json"
    path.write_text(content)
    with pytest.raises(CredentialFormatError):
        LoginStore(path).load()


def test_unreadable_credentials_are_not_silent_logout(tmp_path):
    with pytest.raises(CredentialReadError):
        LoginStore(tmp_path).load()


def test_missing_credentials_are_logged_out(tmp_path):
    assert LoginStore(tmp_path / "missing").load() is None


def test_stream_failure_is_sanitized_and_detached():
    error = httpx.ReadError("signed URL containing private token")

    class Stream:
        async def iter_lines(self):
            yield "data: {}"
            raise error

    @asynccontextmanager
    async def attach(*args, **kwargs):
        yield Stream()

    client = NS(tasks=NS(with_streaming_response=NS(attach=attach)))

    async def consume():
        return [
            line
            async for line in tasks.Tasks(client=client, billing="included").progress(
                "id"
            )
        ]

    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(consume())
    assert "private" not in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__context__ is None
