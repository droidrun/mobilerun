"""Proxy extension tests at the public core device boundary."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import (
    ConnectProxyRef,
    HttpProxy,
    ProxyAlreadyConfigured,
    ProxyStatus,
    UnsupportedOperation,
)

from mobilerun.core.extensions import compile_tools, tool_dispatch_guard
from mobilerun.core.proxy import CloudFixedProxy, CloudSocks5Proxy, Proxy
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.errors.tools import ToolInvocationError
from tests.support.devices import FakeDriver, fake_device


def test_minimal_proxy_extension_compiles_without_device() -> None:
    class LocalProxy(Proxy[HttpProxy]):
        pass

    value = HttpProxy("example.test", 8080)
    proxy = LocalProxy(value)
    assert proxy.as_device_proxy() is value
    assert {tool.name for tool in compile_tools([proxy])} == {
        "proxy.apply",
        "proxy.clear",
        "proxy.status",
    }


@pytest.mark.parametrize("binding", ["same", "different", "unbound", "wrong_type"])
def test_proxy_pairing_checks_handle_and_value_type(monkeypatch, binding) -> None:
    phone = fake_device()
    monkeypatch.setattr(phone, "supports", {"set_proxy", "proxy_status"}.__contains__)
    monkeypatch.setattr(phone, "proxy_types", (HttpProxy,))
    if binding == "wrong_type":
        proxy = Proxy(ConnectProxyRef("borrowed"), device=phone)
        with pytest.raises(ExtensionBindError, match="ConnectProxyRef"):
            proxy.check_bind(phone)
    else:
        target = {"same": phone, "different": fake_device()}.get(binding)
        proxy = Proxy(HttpProxy("example.test", 8080), device=target)
        if binding == "same":
            proxy.check_bind(phone)
        else:
            with pytest.raises(
                ExtensionBindError, match="bound to the supplied device"
            ):
                proxy.check_bind(phone)


def test_proxy_tools_and_explicit_replacement_reach_core_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_proxy = AsyncMock(side_effect=[None, ProxyAlreadyConfigured(), None])
    clear_proxy = AsyncMock()
    proxy_status = AsyncMock(
        side_effect=[
            ProxyStatus(True, "socks5", "one"),
            ProxyStatus(True, "socks5", "two"),
            ProxyStatus(False, None, None),
        ]
    )

    async def scenario() -> None:
        async with fake_device() as phone:
            monkeypatch.setattr(phone, "set_proxy", set_proxy)
            monkeypatch.setattr(phone, "clear_proxy", clear_proxy)
            monkeypatch.setattr(phone, "proxy_status", proxy_status)
            first = CloudFixedProxy(ConnectProxyRef("one"), name="first", device=phone)
            second = CloudFixedProxy(ConnectProxyRef("two"), device=phone)
            tools = {tool.name: tool for tool in compile_tools([first])}
            assert set(tools) == {"first.apply", "first.clear", "first.status"}
            await tools["first.apply"].invoke({})
            assert await tools["first.status"].invoke({}) == {
                "connected": True,
                "protocol": "socks5",
                "reference": "one",
            }
            with pytest.raises(ProxyAlreadyConfigured):
                await second.apply()
            await second.apply(replace=True)
            assert await second.status() == ProxyStatus(True, "socks5", "two")
            await tools["first.clear"].invoke({})
            assert await second.status() == ProxyStatus(False, None, None)

    asyncio.run(scenario())
    assert [(call.args, call.kwargs) for call in set_proxy.await_args_list] == [
        ((ConnectProxyRef("one"),), {"replace": False}),
        ((ConnectProxyRef("two"),), {"replace": False}),
        ((ConnectProxyRef("two"),), {"replace": True}),
    ]
    clear_proxy.assert_awaited_once_with()


def test_unsupported_caller_driver_uses_core_error() -> None:
    driver = FakeDriver(supported={"set_proxy", "proxy_status", "clear_proxy"})

    async def scenario() -> None:
        async with fake_device(driver=driver) as phone:
            proxy = CloudFixedProxy(ConnectProxyRef("borrowed"), device=phone)
            assert proxy.as_device_proxy() == ConnectProxyRef("borrowed")
            tools = {tool.name: tool for tool in compile_tools([proxy])}
            checked = []
            with tool_dispatch_guard(checked.append):
                for verb, call in (
                    ("set_proxy", proxy.apply),
                    ("proxy_status", proxy.status),
                    ("clear_proxy", proxy.clear),
                ):
                    with pytest.raises(UnsupportedOperation) as raised:
                        await call()
                    assert raised.value.verb == verb
                    with pytest.raises(ToolInvocationError) as tool_error:
                        await tools[f"proxy.{call.__name__}"].invoke({})
                    assert tool_error.value.__context__ is None
            assert [info.name for info in checked] == [
                "proxy.apply",
                "proxy.status",
                "proxy.clear",
            ]

    asyncio.run(scenario())
    assert driver.calls == []


def test_status_tool_respects_product_override() -> None:
    class Product(CloudFixedProxy):
        async def status(self) -> ProxyStatus:
            return ProxyStatus(True, "socks5", "borrowed")

    status = next(
        tool
        for tool in compile_tools([Product("borrowed")])
        if tool.name == "proxy.status"
    )
    assert asyncio.run(status.invoke({})) == {
        "connected": True,
        "protocol": "socks5",
        "reference": "borrowed",
    }


def test_socks5_dispatch_applies_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    phone = fake_device()
    proxy = CloudSocks5Proxy.from_url(
        "socks5://user-canary:password-canary@example.test:1080", device=phone
    )

    async def set_proxy(value: object, *, replace: bool = False) -> None:
        assert value is proxy.as_device_proxy()

    monkeypatch.setattr(phone, "set_proxy", set_proxy)
    asyncio.run(proxy.apply())
