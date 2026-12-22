"""Existing account proxies are explicit grants for the preflight device."""

from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef, HttpProxy
from mobilerun_sdk import AsyncConnectProxy, AsyncPhoneNumber

from mobilerun.core.operator import Operator
from mobilerun.core.proxy import apply_proxy
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.errors.tools import ToolArgumentsError, ToolInvocationError
from tests.support.devices import fake_device


@pytest.mark.anyio
async def test_sdk_proxy_and_number_grants(monkeypatch):
    proxy = AsyncConnectProxy(
        None,
        "existing",
        dict(name="http://private", status="active", password="secret"),
    )
    number = AsyncPhoneNumber(None, "line")
    phone = fake_device()
    operator = Operator(extensions=[proxy, apply_proxy(proxy), number, phone.tap])
    tools = {t.name: t for t in operator.tools()}
    assert set(tools) == {
        "proxy_apply",
        "proxy_status",
        "phone_number_messages",
        "phone_number_wait_for_code",
    }
    assert "extensions.phone_number_send" in operator.blocked_sends()
    assert "private" not in repr(await operator.context())
    assert "secret" not in repr(await operator.context())
    assert await tools["proxy_status"].invoke({"id": "existing"}) == "active"
    apply = tools["proxy_apply"]
    assert list(apply.input_schema["properties"]) == ["id"]
    with pytest.raises(ToolInvocationError):
        await apply.invoke({"id": "existing"})
    monkeypatch.setattr(phone, "supports", lambda name: name in {"tap", "set_proxy"})
    monkeypatch.setattr(phone, "proxy_types", (HttpProxy,))
    with pytest.raises(ExtensionBindError, match="ConnectProxyRef"):
        operator.preflight(phone)
    monkeypatch.setattr(phone, "proxy_types", (ConnectProxyRef,))
    monkeypatch.setattr(phone, "supports", lambda name: False)
    with pytest.raises(ExtensionBindError, match="set_proxy"):
        operator.preflight(phone)
    monkeypatch.setattr(phone, "supports", lambda name: name in {"tap", "set_proxy"})
    setter = AsyncMock()
    monkeypatch.setattr(phone, "set_proxy", setter)
    operator.preflight(phone)
    with pytest.raises(ExtensionBindError):
        operator.preflight(fake_device())
    for args in (
        {"id": "other"},
        {"id": "existing", "replace": True},
        {"id": "existing", "device": "other"},
    ):
        with pytest.raises(ToolArgumentsError):
            await apply.invoke(args)
    proxy.id = "foreign"
    setter.assert_not_awaited()
    await apply.invoke({"id": "existing"})
    setter.assert_awaited_once_with(ConnectProxyRef("existing"))


def test_sdk_mutations_are_not_grants():
    number = AsyncPhoneNumber(None, "line")
    proxy = AsyncConnectProxy(None, "existing")
    for method in (number.update, number.messages.delete, proxy.update, proxy.refresh):
        with pytest.raises(TypeError):
            Operator(extensions=[method])


@pytest.mark.anyio
async def test_proxy_replay_rejects_foreign_device_and_does_not_refresh(monkeypatch):
    import httpx
    from mobilerun_sdk import AsyncConnectProxyManager, AsyncMobilerun

    from mobilerun.macro import MacroPlayer, MacroPreflightError, MacroStep

    requests = []

    def respond(request):
        requests.append(request)
        assert request.method == "GET"
        return httpx.Response(
            200,
            json={
                "id": "p1",
                "status": "active",
                "name": "http://private",
                "password": "canary",
            },
        )

    async with AsyncMobilerun(
        api_key="offline",
        base_url="https://example.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        proxy = await AsyncConnectProxyManager(client).get("p1")
        operator = Operator(extensions=[proxy, apply_proxy(proxy)])
        phone = fake_device()
        monkeypatch.setattr(phone, "supports", lambda name: name == "set_proxy")
        monkeypatch.setattr(phone, "proxy_types", (ConnectProxyRef,))
        setter = AsyncMock()
        monkeypatch.setattr(phone, "set_proxy", setter)
        operator.preflight(phone)
        step = MacroStep(
            schema_version=3,
            i=1,
            action="extension_call",
            args={"name": "extensions.proxy_apply", "arguments": {"id": "p1"}},
        )
        with pytest.raises(MacroPreflightError):
            await MacroPlayer(fake_device(), extensions=operator.extensions).play_step(
                step
            )
        setter.assert_not_awaited()
        await MacroPlayer(phone, extensions=operator.extensions).play_step(step)
        setter.assert_awaited_once_with(ConnectProxyRef("p1"))
        tools = {t.name: t for t in operator.tools()}
        assert await tools["proxy_status"].invoke({"id": "p1"}) == "active"
        evidence = repr((await operator.context(), operator.tools()))
        assert "canary" not in evidence and "private" not in evidence
        assert len(requests) == 1


def test_default_proxy_is_read_only_without_device_requirements():
    proxy = AsyncConnectProxy(None, "existing")
    phone = fake_device()
    operator = Operator(extensions=[proxy])
    operator.preflight(phone)
    (tool,) = operator.tools()
    assert tool.canonical_name == "extensions.proxy_status"
    assert [
        a.name
        for a in operator.bound_actions(phone, native_names=None, wait_duration=1)
    ] == [
        a.name
        for a in Operator().bound_actions(phone, native_names=None, wait_duration=1)
    ]


@pytest.mark.anyio
async def test_apply_only_and_mixed_grants_do_not_share_ids(monkeypatch):
    from copy import copy
    from functools import partial

    read = AsyncConnectProxy(None, "read")
    write = AsyncConnectProxy(None, "write", {"status": "active"})
    grant = apply_proxy(write)
    assert type(grant) is partial
    only = Operator(extensions=[grant])
    (tool,) = only.tools()
    assert tool.canonical_name == "extensions.proxy_apply"
    assert "active" not in repr(await only.context())

    original = Operator(extensions=[grant, read])
    first, second = fake_device(), fake_device()
    for phone in (first, second):
        monkeypatch.setattr(phone, "proxy_types", (ConnectProxyRef,))
        monkeypatch.setattr(phone, "supports", lambda name: True)
        monkeypatch.setattr(phone, "set_proxy", AsyncMock())
    original.preflight(first)
    assert list(original.bound_actions(first, native_names=None, wait_duration=1))
    cloned = copy(original)
    tools = {t.name: t for t in cloned.tools()}
    with pytest.raises(ToolInvocationError):
        await tools["proxy_apply"].invoke({"id": "write"})
    cloned.preflight(second)
    with pytest.raises(ToolArgumentsError):
        await tools["proxy_apply"].invoke({"id": "read"})
    with pytest.raises(ToolArgumentsError):
        await tools["proxy_status"].invoke({"id": "write"})
    second.set_proxy.assert_not_awaited()
    await tools["proxy_apply"].invoke({"id": "write"})
    second.set_proxy.assert_awaited_once_with(ConnectProxyRef("write"))
    first.set_proxy.assert_not_awaited()
    write.id = "read"
    with pytest.raises(ExtensionBindError, match="resource IDs changed"):
        copy(original)


def test_only_exact_proxy_apply_selection_is_accepted():
    from functools import partial

    proxy = AsyncConnectProxy(None, "existing")
    with pytest.raises(TypeError):
        apply_proxy(AsyncPhoneNumber(None, "line"))
    operation = apply_proxy(proxy).func
    for invalid in (
        partial(proxy.refresh),
        partial(lambda value: value, proxy),
        partial(operation),
        partial(operation, proxy, proxy),
        partial(operation, proxy, device=fake_device()),
        partial(operation, "existing"),
        partial(operation, AsyncPhoneNumber(None, "line")),
        partial(operation, ConnectProxyRef("existing")),
    ):
        with pytest.raises(TypeError):
            Operator(extensions=[invalid])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "wrapped", [False, pytest.param(True, marks=pytest.mark.functions)]
)
@pytest.mark.parametrize("change", ["status", "copy_proxy", "copy_number"])
async def test_mixed_read_grants_keep_original_ids_on_invoke_and_copy(wrapped, change):
    from copy import copy

    number = AsyncPhoneNumber(None, "line")
    read = AsyncConnectProxy(None, "read")
    write = AsyncConnectProxy(None, "write")
    reads = [number, read]
    if wrapped:
        from mobilerun_functions._internal.bindings import bind
        from mobilerun_functions._internal.common import LoopOwner

        reads = [bind(item, LoopOwner()) for item in reads]
    operator = Operator(extensions=[*reads, apply_proxy(write)])
    tools = {t.name: t for t in copy(operator).tools()}
    assert await tools["proxy_status"].invoke({"id": "read"}) is None
    if change == "copy_number":
        number.id = "other"
    else:
        read.id = "write"
    if change == "status":
        with pytest.raises(ToolInvocationError):
            await tools["proxy_status"].invoke({"id": "read"})
    else:
        with pytest.raises(ExtensionBindError):
            copy(operator)
