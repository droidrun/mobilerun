"""Offline resource demos: consent, ownership and cleanup."""

import asyncio
from argparse import Namespace
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef, ProxyOperationError, ProxyStatus

from tests.demos import mailbox_demo, phone_demo, proxy_demo
from tests.support.devices import FakeDriver, fake_device


@pytest.fixture
def mailbox_client(monkeypatch):
    """Offline client context plus a recorded delete on the mailbox adapter."""
    client = object()
    delete = AsyncMock()

    @asynccontextmanager
    async def fake_client():
        yield client

    monkeypatch.setattr(mailbox_demo, "cloud_client", fake_client)
    monkeypatch.setattr(
        mailbox_demo, "Mailboxes", lambda client: SimpleNamespace(delete=delete)
    )
    return SimpleNamespace(client=client, delete=delete)


def fake_mailbox(wait_for_code):
    from mobilerun_sdk.types.mailbox_otp_response import Data

    if isinstance(wait_for_code.return_value, str):
        wait_for_code.return_value = Data.model_construct(
            code=wait_for_code.return_value
        )
    return SimpleNamespace(
        id="box-1", address="test@example.com", wait_for_otp=wait_for_code
    )


def mailbox_args(**kwargs):
    values = {"payment_timeout": 600, "yes": True, "keep": False, "timeout": 1}
    return Namespace(**{**values, **kwargs})


def test_payment_checkout_is_printed(monkeypatch, capsys, mailbox_client):
    from mobilerun.errors import PaymentRequired
    from mobilerun.models.checkout import Checkout

    error = PaymentRequired(
        Checkout("https://checkout.test", None, "mailbox", "id"), AsyncMock()
    )
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", AsyncMock(side_effect=error))
    asyncio.run(mailbox_demo.main(mailbox_args()))
    assert "https://checkout.test" in capsys.readouterr().out
    mailbox_client.delete.assert_not_awaited()


def test_declines_before_creating(monkeypatch, mailbox_client):
    rent = AsyncMock()
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", rent)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    asyncio.run(mailbox_demo.main(mailbox_args(yes=False, timeout=180)))
    rent.assert_not_called()


def rented(monkeypatch, mailbox):
    """Rent returns the ID; opening it by that ID returns the fake mailbox."""
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", AsyncMock(return_value="box-1"))
    monkeypatch.setattr(mailbox_demo, "open_mailbox", AsyncMock(return_value=mailbox))


def test_confirmation_accepts_y(monkeypatch, capsys, mailbox_client):
    rent = AsyncMock(return_value="box-1")
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", rent)
    monkeypatch.setattr(
        mailbox_demo,
        "open_mailbox",
        AsyncMock(return_value=fake_mailbox(AsyncMock(return_value="1234"))),
    )

    def confirm(prompt):
        print(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", confirm)
    asyncio.run(mailbox_demo.main(mailbox_args(yes=False)))
    assert "This may incur charges. Continue? [y/N]" in capsys.readouterr().out
    rent.assert_awaited_once_with(mailbox_client.client, 600)


def test_yes_receives_code_and_releases(monkeypatch, capsys, mailbox_client):
    mailbox = fake_mailbox(AsyncMock(return_value="123456"))
    rented(monkeypatch, mailbox)
    asyncio.run(mailbox_demo.main(mailbox_args(timeout=25)))
    assert mailbox.wait_for_otp.await_args.kwargs["timeout"] == 25
    mailbox_client.delete.assert_awaited_once_with("box-1")
    output = capsys.readouterr().out
    assert "test@example.com" in output and "123456" in output
    assert "Released mailbox box-1." in output


def test_timeout_still_releases(monkeypatch, mailbox_client):
    mailbox = fake_mailbox(AsyncMock(side_effect=TimeoutError))
    rented(monkeypatch, mailbox)
    with pytest.raises(TimeoutError):
        asyncio.run(mailbox_demo.main(mailbox_args()))
    mailbox_client.delete.assert_awaited_once_with("box-1")


def test_keep_leaves_the_mailbox(monkeypatch, capsys, mailbox_client):
    mailbox = fake_mailbox(AsyncMock(return_value="1234"))
    rented(monkeypatch, mailbox)
    asyncio.run(mailbox_demo.main(mailbox_args(keep=True)))
    mailbox_client.delete.assert_not_awaited()
    assert "Kept mailbox box-1" in capsys.readouterr().out


def test_rent_mailbox_returns_the_id_without_another_read(monkeypatch):
    client = object()
    created = SimpleNamespace(data=SimpleNamespace(id="box-1"))
    create = AsyncMock(return_value=created)
    monkeypatch.setattr(
        mailbox_demo, "Mailboxes", lambda client: SimpleNamespace(create=create)
    )
    ready = AsyncMock()
    monkeypatch.setattr(mailbox_demo, "_wait_until_ready", ready)
    assert asyncio.run(mailbox_demo.rent_mailbox(client, 30)) == "box-1"
    create.assert_awaited_once_with(checkout="print", payment_timeout=30)
    ready.assert_not_awaited()


def test_open_mailbox_waits_then_opens_by_id(monkeypatch):
    client = object()
    ready = AsyncMock()
    opened = AsyncMock(return_value="core-mailbox")
    monkeypatch.setattr(mailbox_demo, "_wait_until_ready", ready)
    monkeypatch.setattr(
        mailbox_demo, "AsyncMailboxManager", lambda client: SimpleNamespace(get=opened)
    )
    assert asyncio.run(mailbox_demo.open_mailbox(client, "box-1")) == "core-mailbox"
    ready.assert_awaited_once_with("box-1")
    opened.assert_awaited_once_with("box-1")


def test_read_failure_after_rent_still_releases_by_id(
    monkeypatch, capsys, mailbox_client
):
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", AsyncMock(return_value="box-1"))
    monkeypatch.setattr(
        mailbox_demo, "open_mailbox", AsyncMock(side_effect=RuntimeError("read"))
    )
    with pytest.raises(RuntimeError, match="read"):
        asyncio.run(mailbox_demo.main(mailbox_args()))
    mailbox_client.delete.assert_awaited_once_with("box-1")
    assert "Released mailbox box-1." in capsys.readouterr().out


def test_read_failure_with_keep_names_the_retained_id(
    monkeypatch, capsys, mailbox_client
):
    monkeypatch.setattr(mailbox_demo, "rent_mailbox", AsyncMock(return_value="box-1"))
    monkeypatch.setattr(
        mailbox_demo, "open_mailbox", AsyncMock(side_effect=RuntimeError("read"))
    )
    with pytest.raises(RuntimeError, match="read"):
        asyncio.run(mailbox_demo.main(mailbox_args(keep=True)))
    mailbox_client.delete.assert_not_awaited()
    assert "Kept mailbox box-1" in capsys.readouterr().out


def test_failed_release_names_the_retained_id(monkeypatch, capsys, mailbox_client):
    rented(monkeypatch, fake_mailbox(AsyncMock(return_value="1234")))
    mailbox_client.delete.side_effect = RuntimeError("delete")
    with pytest.raises(RuntimeError, match="delete"):
        asyncio.run(mailbox_demo.main(mailbox_args()))
    assert "Could not release mailbox box-1" in capsys.readouterr().out


def phone_args(**kwargs):
    return Namespace(
        yes=kwargs.get("yes", True),
        country=kwargs.get("country", None),
        keep=kwargs.get("keep", False),
        bind=kwargs.get("bind", False),
        number_id=kwargs.get("number_id"),
        timeout=30,
    )


@pytest.fixture
def phone_setup(monkeypatch):
    number = SimpleNamespace(
        id="number-1",
        phone_number="+15555550100",
        wait_ready=AsyncMock(),
        wait_for_code=AsyncMock(return_value="123456"),
        attach=AsyncMock(return_value=True),
        detach=AsyncMock(),
        release=AsyncMock(),
    )
    from contextlib import nullcontext

    monkeypatch.setattr(phone_demo, "cloud_client", lambda: nullcontext(object()))
    monkeypatch.setattr(phone_demo, "AsyncPhoneNumber", lambda *args: number)
    monkeypatch.setattr(phone_demo, "wait_for_code", number.wait_for_code)
    for name in ("wait_ready", "attach", "detach"):
        monkeypatch.setattr(phone_demo.cloud, name, getattr(number, name))
    create = AsyncMock(
        return_value=SimpleNamespace(data=SimpleNamespace(number_id="number-1"))
    )
    monkeypatch.setattr(phone_demo.Numbers, "create", create)
    monkeypatch.setattr(phone_demo.Numbers, "delete", number.release)
    return number, create


def test_supplied_number_is_not_released(phone_setup, capsys):
    number, create = phone_setup
    asyncio.run(phone_demo.main(phone_args(number_id="number-1")))
    create.assert_not_awaited()
    number.wait_ready.assert_awaited_once_with("number-1")
    number.release.assert_not_awaited()
    assert "Preserved existing number number-1" in capsys.readouterr().out


def test_empty_number_id_does_not_rent_number(phone_setup):
    _, create = phone_setup
    with pytest.raises(ValueError, match="--number-id"):
        asyncio.run(phone_demo.main(phone_args(number_id="")))
    create.assert_not_called()


def test_borrowed_number_waits_without_deleting(monkeypatch, capsys):
    from contextlib import nullcontext

    from mobilerun.clients.cloud.resources.numbers import Numbers

    monkeypatch.setattr(phone_demo, "cloud_client", lambda: nullcontext(object()))
    monkeypatch.setattr(
        phone_demo, "AsyncPhoneNumber", lambda client, identifier, ready: ready.data
    )

    read = AsyncMock(
        return_value=SimpleNamespace(
            data=SimpleNamespace(
                state="active",
                phone_number="+15555550100",
                device_binding=None,
                checkout_url=None,
            )
        )
    )
    delete = AsyncMock()
    monkeypatch.setattr(Numbers, "retrieve", read)
    monkeypatch.setattr(Numbers, "delete", delete)
    monkeypatch.setattr(phone_demo, "wait_for_code", AsyncMock(return_value="1234"))
    asyncio.run(phone_demo.main(phone_args(number_id="number-1", yes=False)))
    assert "Received code: 1234" in capsys.readouterr().out
    read.assert_awaited()
    delete.assert_not_awaited()


def test_happy_path(phone_setup, capsys):
    number, create = phone_setup
    asyncio.run(phone_demo.main(phone_args()))
    create.assert_awaited_once_with(country="US", checkout="print")
    number.wait_ready.assert_awaited_once()
    number.wait_for_code.assert_awaited_once_with(number, timeout=30)
    number.release.assert_awaited_once()
    assert "Send an SMS with a code to +15555550100" in capsys.readouterr().out


def test_bind_failure_after_rent_releases_by_id(phone_setup, capsys):
    number, _ = phone_setup
    number.wait_ready.side_effect = RuntimeError("read")
    with pytest.raises(RuntimeError, match="read"):
        asyncio.run(phone_demo.main(phone_args()))
    number.release.assert_awaited_once_with("number-1")
    assert "Released number number-1." in capsys.readouterr().out


def test_bind_failure_with_keep_names_the_retained_id(phone_setup, capsys):
    number, _ = phone_setup
    number.wait_ready.side_effect = RuntimeError("read")
    with pytest.raises(RuntimeError, match="read"):
        asyncio.run(phone_demo.main(phone_args(keep=True)))
    number.release.assert_not_awaited()
    assert "Kept number number-1" in capsys.readouterr().out


def test_failed_release_names_the_retained_number(phone_setup, capsys):
    number, _ = phone_setup
    number.release.side_effect = RuntimeError("release")
    with pytest.raises(RuntimeError, match="release"):
        asyncio.run(phone_demo.main(phone_args()))
    assert "Could not release number number-1" in capsys.readouterr().out


def test_pending_checkout_is_printed(phone_setup, capsys):
    from mobilerun.errors import PurchaseInProgress
    from mobilerun.models.checkout import Checkout

    _, create = phone_setup
    create.side_effect = PurchaseInProgress(
        "id", Checkout("https://checkout.test", None, "phone number", "id")
    )
    asyncio.run(phone_demo.main(phone_args()))
    assert "https://checkout.test" in capsys.readouterr().out


def test_decline_avoids_paid_creation(phone_setup, monkeypatch):
    number, create = phone_setup
    monkeypatch.setattr("builtins.input", lambda _: "n")
    asyncio.run(phone_demo.main(phone_args(yes=False)))
    create.assert_not_called()


def test_timeout_releases_number(phone_setup):
    number, _ = phone_setup
    number.wait_for_code.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        asyncio.run(phone_demo.main(phone_args()))


def test_keep_does_not_release_phone(phone_setup, capsys):
    number, create = phone_setup
    asyncio.run(phone_demo.main(phone_args(keep=True, country="DE")))
    create.assert_awaited_once_with(country="DE", checkout="print")
    number.release.assert_not_awaited()
    assert "Kept number" in capsys.readouterr().out


@pytest.fixture
def phone_device(monkeypatch):
    driver = FakeDriver(device_id="phone")
    phone = fake_device(driver=driver)
    from unittest.mock import Mock

    run = SimpleNamespace(create=Mock(return_value=phone))
    monkeypatch.setattr(phone_demo, "open_smoke_phone", run.create)
    closed = AsyncMock(wraps=phone.aclose)
    monkeypatch.setattr(phone, "aclose", closed)

    @asynccontextmanager
    async def open_client(**kwargs):
        assert kwargs["cloud"] is True
        yield run

    monkeypatch.setattr(phone_demo, "open_client", open_client, raising=False)
    monkeypatch.setattr(
        phone_demo,
        "select_phone_proxy",
        AsyncMock(return_value=ConnectProxyRef("existing-proxy")),
        raising=False,
    )
    return phone, closed, run


@pytest.mark.parametrize("timeout", [False, True])
def test_detaches_before_phone_closes(phone_setup, phone_device, timeout):
    number, _ = phone_setup
    phone, closed, run = phone_device

    async def detach(*args, **kwargs):
        closed.assert_not_awaited()

    number.detach.side_effect = detach
    if timeout:
        number.wait_for_code.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            asyncio.run(phone_demo.main(phone_args(bind=True)))
    else:
        asyncio.run(phone_demo.main(phone_args(bind=True)))
    run.create.assert_called_once()
    assert run.create.call_args.kwargs["name"] == "phone-demo"
    assert run.create.call_args.kwargs["proxy"] == ConnectProxyRef("existing-proxy")
    assert number.attach.await_args.args == ("number-1", phone)
    number.detach.assert_awaited_once()
    closed.assert_awaited_once()


def test_existing_link_stays_attached(phone_setup, phone_device):
    number, _ = phone_setup
    number.attach.return_value = False
    asyncio.run(phone_demo.main(phone_args(bind=True, number_id="number-1")))
    number.detach.assert_not_awaited()
    number.release.assert_not_awaited()


def test_attachment_conflict_never_detaches_borrowed_link(phone_setup, phone_device):
    from mobilerun.errors.cloud import NumberAttachmentConflict

    number, _ = phone_setup
    number.attach.side_effect = NumberAttachmentConflict(operation="Attach", status=409)
    with pytest.raises(NumberAttachmentConflict):
        asyncio.run(phone_demo.main(phone_args(bind=True, number_id="number-1")))
    number.detach.assert_not_awaited()


def test_readiness_failure_releases_number(phone_setup):
    number, _ = phone_setup
    number.wait_ready.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        asyncio.run(phone_demo.main(phone_args()))
    number.wait_for_code.assert_not_awaited()


def test_attachment_refuses_unterminable_phone(phone_setup):
    _, create = phone_setup
    options = phone_args(bind=True)
    options.plan = "subscription"
    with pytest.raises(ValueError, match="temporary.*minute"):
        asyncio.run(phone_demo.main(options))
    create.assert_not_called()


@pytest.mark.parametrize("number_plan", ["auto", "included", "rent"])
def test_number_plan_cli_reaches_the_purchase(
    phone_setup, monkeypatch, capsys, number_plan
):
    _, create = phone_setup
    monkeypatch.setattr(
        "sys.argv", ["phone_demo", "--yes", "--number-plan", number_plan]
    )
    options = phone_demo.parse_args()
    asyncio.run(phone_demo.main(options))
    assert create.await_args.kwargs.get("billing_preference") == (
        None if number_plan == "auto" else number_plan
    )
    assert f"Number plan: {number_plan}" in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--phone-plan", "--plan"])
def test_phone_plan_cli_alias(monkeypatch, flag):
    monkeypatch.setattr("sys.argv", ["phone_demo", "--bind", flag, "minute"])
    assert phone_demo.parse_args().phone_plan == "minute"


@pytest.fixture
def proxy_setup(monkeypatch):
    from mobilerun.models.proxy import ProxyProduct
    from tests.support.devices import fake_device, inventory_rows

    phone = fake_device()
    phone.proxy_status = AsyncMock(return_value=ProxyStatus(True, "socks5", "old-id"))
    phone.set_proxy = AsyncMock()
    phone.aclose = AsyncMock(wraps=phone.aclose)
    run = SimpleNamespace(
        connect=AsyncMock(return_value=phone),
        list_cloud_devices=AsyncMock(
            return_value=[SimpleNamespace(name="tester1", id="phone")]
        ),
    )

    @asynccontextmanager
    async def open_client(*, cloud):
        assert cloud is True
        yield run

    monkeypatch.setattr(proxy_demo.CloudDevices, "get", run.connect)
    monkeypatch.setattr(
        proxy_demo.CloudDevices, "list", inventory_rows(run.list_cloud_devices)
    )
    items = [
        ProxyProduct(
            ConnectProxyRef("old-id"), "old", "US", "active", "residential", None
        ),
        ProxyProduct(
            ConnectProxyRef("new-id"), "new", "DE", "active", "residential", None
        ),
    ]

    async def list_connect_proxies():
        for item in items:
            yield item

    monkeypatch.setattr(proxy_demo, "open_client", open_client, raising=False)
    monkeypatch.setattr(
        proxy_demo, "list_connect_proxies", list_connect_proxies, raising=False
    )
    return phone, run, items


def run_proxy_demo(*args):
    target = [] if "--name" in args else ["--name", "tester1"]
    return asyncio.run(proxy_demo.main(["--live", *target, *args]))


def test_selects_different_existing_proxy_and_closes_without_stopping(
    proxy_setup, capsys
):
    phone, run, _ = proxy_setup
    assert run_proxy_demo("--yes") == 0
    run.connect.assert_awaited_once_with("phone")
    phone.set_proxy.assert_awaited_once_with(ConnectProxyRef("new-id"), replace=True)
    phone.aclose.assert_awaited_once()
    assert "old" in capsys.readouterr().out


def test_missing_phone_lists_names(proxy_setup, capsys):
    assert run_proxy_demo("--name", "missing") == 1
    assert "tester1" in capsys.readouterr().err
    proxy_setup[1].connect.assert_not_awaited()


def test_explicit_proxy_id(proxy_setup):
    assert run_proxy_demo("--proxy-id", "new-id", "--yes") == 0
    assert proxy_setup[0].set_proxy.await_args.args[0].id == "new-id"


def test_no_alternative(proxy_setup, capsys):
    proxy_setup[2].pop()
    assert run_proxy_demo() == 1
    assert "alternative" in capsys.readouterr().err.lower()
    proxy_setup[0].set_proxy.assert_not_awaited()
    proxy_setup[0].aclose.assert_awaited_once()


def test_country_decline_never_switches(proxy_setup, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert run_proxy_demo("--country", "DE") == 1
    proxy_setup[1].list_cloud_devices.assert_not_awaited()


def test_country_reuses_existing_without_purchase(proxy_setup, monkeypatch):
    purchase = AsyncMock(side_effect=AssertionError("should reuse existing proxy"))
    monkeypatch.setattr(proxy_demo.Proxies, "buy", purchase)
    assert run_proxy_demo("--country", "DE", "--yes") == 0
    proxy_setup[0].set_proxy.assert_awaited_once_with(
        ConnectProxyRef("new-id"), replace=True
    )
    purchase.assert_not_awaited()


def test_country_purchase_restores_existing_proxy_before_releasing(
    proxy_setup, monkeypatch
):
    from unittest.mock import call

    phone, _, items = proxy_setup
    items.pop()
    buy = AsyncMock(return_value=SimpleNamespace(id="temporary-id"))
    monkeypatch.setattr(proxy_demo.Proxies, "buy", buy)
    phone.proxy_status.side_effect = [
        ProxyStatus(True, "socks5", "old-id"),
        ProxyStatus(True, "socks5", "temporary-id"),
    ]

    async def release(proxy_id):
        assert phone.set_proxy.await_args_list == [
            call(ConnectProxyRef("temporary-id"), replace=True),
            call(ConnectProxyRef("old-id"), replace=True),
        ]

    released = AsyncMock(side_effect=release)
    monkeypatch.setattr(proxy_demo, "release_connect_proxy", released)
    assert run_proxy_demo("--country", "DE", "--yes") == 0
    buy.assert_awaited_once_with("de")
    released.assert_awaited_once_with("temporary-id")


def test_country_purchase_is_not_released_when_restore_fails(
    proxy_setup, monkeypatch, capsys
):
    phone, _, items = proxy_setup
    items.pop()
    monkeypatch.setattr(
        proxy_demo.Proxies,
        "buy",
        AsyncMock(return_value=SimpleNamespace(id="temporary-id")),
    )
    released = AsyncMock()
    monkeypatch.setattr(proxy_demo, "release_connect_proxy", released)
    phone.proxy_status.side_effect = [
        ProxyStatus(True, "socks5", "old-id"),
        ProxyStatus(True, "socks5", "temporary-id"),
    ]
    phone.set_proxy.side_effect = [None, ProxyOperationError("restore failed")]
    assert run_proxy_demo("--country", "DE", "--yes") == 1
    released.assert_not_awaited()
    assert "release purchased proxy temporary-id if unused" in capsys.readouterr().err
