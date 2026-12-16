"""Offline resource demos: consent, ownership and cleanup."""

import asyncio
from argparse import Namespace
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef, ProxyOperationError, ProxyStatus

from tests.demos import mailbox_demo, phone_demo, proxy_demo, task_demo
from tests.support.devices import FakeDriver, fake_device


class _AwaitableMailbox:
    def __init__(self, mailbox):
        self._mailbox = mailbox

    def __getattr__(self, name):
        return getattr(self._mailbox, name)

    def __await__(self):
        async def ready():
            return self

        return ready().__await__()


def test_payment_checkout_is_printed(monkeypatch, capsys):
    from mobilerun.errors import PaymentRequired
    from mobilerun.models.checkout import Checkout

    error = PaymentRequired(
        Checkout("https://checkout.test", None, "mailbox", "id"), AsyncMock()
    )
    monkeypatch.setattr(mailbox_demo, "create_mailbox", AsyncMock(side_effect=error))
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=True, keep=False, timeout=1)
        )
    )
    assert "https://checkout.test" in capsys.readouterr().out


def test_declines_before_creating(monkeypatch):
    create = AsyncMock()
    monkeypatch.setattr(mailbox_demo, "create_mailbox", create)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=False, keep=False, timeout=180)
        )
    )
    create.assert_not_called()


def test_confirmation_accepts_y(monkeypatch, capsys):
    mailbox = SimpleNamespace(
        id="box-1",
        address="test@example.com",
        wait_for_code=AsyncMock(return_value="1234"),
        close=AsyncMock(),
    )
    monkeypatch.setattr(mailbox_demo, "create_mailbox", AsyncMock(return_value=mailbox))
    monkeypatch.setattr(
        mailbox_demo, "CloudMailbox", lambda _: _AwaitableMailbox(mailbox)
    )
    monkeypatch.setattr(mailbox_demo, "delete_mailbox", AsyncMock())

    def confirm(prompt):
        print(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", confirm)
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=False, keep=False, timeout=1)
        )
    )
    assert "This may incur charges. Continue? [y/N]" in capsys.readouterr().out
    mailbox.close.assert_awaited_once()


def test_yes_receives_code_and_releases(monkeypatch, capsys):
    mailbox = SimpleNamespace(
        id="box-1",
        address="test@example.com",
        wait_for_code=AsyncMock(return_value="123456"),
        close=AsyncMock(),
    )

    def create_mailbox(*, _on_created, **kwargs):
        _on_created(mailbox.id)
        return mailbox

    create = AsyncMock(side_effect=create_mailbox)
    monkeypatch.setattr(mailbox_demo, "create_mailbox", create)
    monkeypatch.setattr(
        mailbox_demo, "CloudMailbox", lambda _: _AwaitableMailbox(mailbox)
    )
    monkeypatch.setattr(mailbox_demo, "delete_mailbox", AsyncMock())
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=True, keep=False, timeout=25)
        )
    )
    assert create.await_args.kwargs["checkout"] == "print"
    assert create.await_args.kwargs["payment_timeout"] == 600
    assert mailbox.wait_for_code.await_args.kwargs["timeout"] == 25
    mailbox.close.assert_awaited_once()
    output = capsys.readouterr().out
    assert "test@example.com" in output and "123456" in output
    assert "Released mailbox box-1." in output


def test_mailbox_demo_does_not_release_a_resumed_purchase(monkeypatch):
    mailbox = SimpleNamespace(
        id="pending",
        address="buyer@example.test",
        wait_for_code=AsyncMock(),
        close=AsyncMock(),
    )
    monkeypatch.setattr(mailbox_demo, "create_mailbox", AsyncMock(return_value=mailbox))
    monkeypatch.setattr(
        mailbox_demo, "CloudMailbox", lambda _: _AwaitableMailbox(mailbox)
    )
    delete = AsyncMock()
    monkeypatch.setattr(mailbox_demo, "delete_mailbox", delete)
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=True, keep=False, timeout=1)
        )
    )
    delete.assert_not_awaited()


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("family", ["mailbox", "number"])
def test_demo_cleans_up_known_id_after_purchase_timeout(monkeypatch, keep, family):
    async def timeout(*args, _on_created, **kwargs):
        _on_created("created-id")
        raise TimeoutError("checkout")

    release = AsyncMock()
    if family == "mailbox":
        monkeypatch.setattr(mailbox_demo, "create_mailbox", timeout)
        monkeypatch.setattr(mailbox_demo, "delete_mailbox", release)
        run = mailbox_demo.main(
            Namespace(payment_timeout=5, yes=True, keep=keep, timeout=1)
        )
    else:
        monkeypatch.setattr(phone_demo, "purchase_number", timeout)
        monkeypatch.setattr(phone_demo, "release_number", release)
        run = phone_demo.main(phone_args(keep=keep))
    with pytest.raises(TimeoutError, match="checkout"):
        asyncio.run(run)
    if keep:
        release.assert_not_awaited()
    else:
        release.assert_awaited_once_with("created-id")


def test_timeout_still_releases(monkeypatch):
    mailbox = SimpleNamespace(
        id="box-1",
        address="test@example.com",
        wait_for_code=AsyncMock(side_effect=TimeoutError),
        close=AsyncMock(),
    )
    monkeypatch.setattr(mailbox_demo, "create_mailbox", AsyncMock(return_value=mailbox))
    monkeypatch.setattr(
        mailbox_demo, "CloudMailbox", lambda _: _AwaitableMailbox(mailbox)
    )
    monkeypatch.setattr(mailbox_demo, "delete_mailbox", AsyncMock())
    with pytest.raises(TimeoutError):
        asyncio.run(
            mailbox_demo.main(
                Namespace(payment_timeout=600, yes=True, keep=False, timeout=1)
            )
        )
    mailbox.close.assert_awaited_once()


@pytest.mark.parametrize("keep", [False, True])
def test_mailbox_without_phone_polls_then_honors_keep(monkeypatch, capsys, keep):
    from mobilerun.core.mailbox import cloud

    async def create(self, *, _on_created, **kwargs):
        _on_created("box-1")
        return SimpleNamespace(
            data=SimpleNamespace(
                id="box-1", address="test@example.com", status="active"
            )
        )

    fetch = AsyncMock(return_value=SimpleNamespace(data=SimpleNamespace(code="1234")))
    delete = AsyncMock(
        return_value=SimpleNamespace(data=SimpleNamespace(status="cancel_scheduled"))
    )
    monkeypatch.setattr(cloud.Mailboxes, "create", create)
    monkeypatch.setattr(
        cloud.Mailboxes,
        "retrieve",
        AsyncMock(
            return_value=SimpleNamespace(
                data=SimpleNamespace(
                    id="box-1", address="test@example.com", status="active"
                )
            )
        ),
    )
    monkeypatch.setattr(cloud.Mailboxes, "otp", fetch)
    monkeypatch.setattr(cloud.Mailboxes, "delete", delete)
    asyncio.run(
        mailbox_demo.main(
            Namespace(payment_timeout=600, yes=True, keep=keep, timeout=1)
        )
    )
    fetch.assert_awaited_once()
    assert "Received code: 1234" in capsys.readouterr().out
    if keep:
        delete.assert_not_awaited()
    else:
        delete.assert_awaited_once_with("box-1")


def test_mailbox_confirms_possible_charges(monkeypatch):
    mailbox = SimpleNamespace(
        id="box",
        address="example",
        wait_for_code=AsyncMock(return_value="1234"),
        close=AsyncMock(),
    )
    create = AsyncMock(return_value=mailbox)
    monkeypatch.setattr(mailbox_demo, "create_mailbox", create)
    monkeypatch.setattr(
        mailbox_demo, "CloudMailbox", lambda _: _AwaitableMailbox(mailbox)
    )
    monkeypatch.setattr(mailbox_demo, "delete_mailbox", AsyncMock())
    prompts = []
    monkeypatch.setattr("builtins.input", lambda text: prompts.append(text) or "y")
    asyncio.run(
        mailbox_demo.main(
            Namespace(
                yes=False,
                payment_timeout=600,
                keep=False,
                timeout=1,
            )
        )
    )
    create.assert_awaited_once()
    assert "may incur charges" in prompts[0]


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
        attach=AsyncMock(),
        detach=AsyncMock(),
        close=AsyncMock(),
    )

    def purchase(country, *, _on_created, **kwargs):
        _on_created(number.id)
        return SimpleNamespace(id=number.id)

    create = AsyncMock(side_effect=purchase)
    release = AsyncMock()
    monkeypatch.setattr(phone_demo, "CloudPhoneNumber", lambda _: number)
    monkeypatch.setattr(phone_demo, "purchase_number", create)
    monkeypatch.setattr(phone_demo, "release_number", release)
    return number, create, release


def test_supplied_number_is_closed_not_released(phone_setup, capsys):
    number, create, release = phone_setup
    asyncio.run(phone_demo.main(phone_args(number_id="number-1")))
    create.assert_not_awaited()
    number.close.assert_awaited_once()
    release.assert_not_awaited()
    assert "Preserved existing number number-1" in capsys.readouterr().out


def test_empty_number_id_does_not_rent_number(phone_setup):
    _, create, _ = phone_setup
    with pytest.raises(ValueError, match="--number-id"):
        asyncio.run(phone_demo.main(phone_args(number_id="")))
    create.assert_not_called()


def test_borrowed_number_waits_without_deleting(monkeypatch, capsys):
    from mobilerun.core.phone_number import cloud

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
    monkeypatch.setattr(cloud.Numbers, "retrieve", read)
    monkeypatch.setattr(cloud.Numbers, "delete", delete)
    monkeypatch.setattr(
        cloud.CloudPhoneNumber, "wait_for_code", AsyncMock(return_value="1234")
    )
    asyncio.run(phone_demo.main(phone_args(number_id="number-1", yes=False)))
    assert "Received code: 1234" in capsys.readouterr().out
    read.assert_awaited()
    delete.assert_not_awaited()


def test_happy_path(phone_setup, capsys):
    number, create, release = phone_setup
    asyncio.run(phone_demo.main(phone_args()))
    assert create.await_args.args == ("US",)
    assert create.await_args.kwargs["checkout"] == "print"
    release.assert_awaited_once_with("number-1")
    number.wait_ready.assert_awaited_once()
    number.wait_for_code.assert_awaited_once_with(timeout=30)
    number.close.assert_awaited_once()
    assert "Send an SMS with a code to +15555550100" in capsys.readouterr().out


def test_pending_checkout_is_printed(phone_setup, capsys):
    from mobilerun.errors import PurchaseInProgress
    from mobilerun.models.checkout import Checkout

    _, create, _ = phone_setup
    create.side_effect = PurchaseInProgress(
        "id", Checkout("https://checkout.test", None, "phone number", "id")
    )
    asyncio.run(phone_demo.main(phone_args()))
    assert "https://checkout.test" in capsys.readouterr().out


def test_decline_avoids_paid_creation(phone_setup, monkeypatch):
    _, create, _ = phone_setup
    monkeypatch.setattr("builtins.input", lambda _: "n")
    asyncio.run(phone_demo.main(phone_args(yes=False)))
    create.assert_not_called()


def test_timeout_releases_number(phone_setup):
    number, _, release = phone_setup
    number.wait_for_code.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        asyncio.run(phone_demo.main(phone_args()))
    number.close.assert_awaited_once()
    release.assert_awaited_once_with("number-1")


def test_keep_does_not_release_phone(phone_setup, capsys):
    number, create, release = phone_setup
    asyncio.run(phone_demo.main(phone_args(keep=True, country="DE")))
    assert create.await_args.args == ("DE",)
    release.assert_not_awaited()
    number.close.assert_awaited_once()
    assert "Kept number" in capsys.readouterr().out


@pytest.fixture
def phone_device(monkeypatch):
    driver = FakeDriver(device_id="phone")
    phone = fake_device(driver=driver)
    run = SimpleNamespace(create_cloud=AsyncMock(return_value=phone))
    closed = AsyncMock(wraps=phone.aclose)
    monkeypatch.setattr(phone, "aclose", closed)

    @asynccontextmanager
    async def open_client(**kwargs):
        assert kwargs["cloud"] is True
        assert await kwargs["hitl_gate"]("device.create_cloud", {}) is True
        async with phone:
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
    number, _, _ = phone_setup
    phone, closed, run = phone_device

    async def detach():
        closed.assert_not_awaited()

    number.detach.side_effect = detach
    if timeout:
        number.wait_for_code.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            asyncio.run(phone_demo.main(phone_args(bind=True)))
    else:
        asyncio.run(phone_demo.main(phone_args(bind=True)))
    assert run.create_cloud.await_count == 1
    assert run.create_cloud.await_args.kwargs["plan"] == "minute"
    assert run.create_cloud.await_args.kwargs["proxy"] == ConnectProxyRef(
        "existing-proxy"
    )
    number.attach.assert_awaited_once_with(phone)
    number.detach.assert_awaited_once()
    closed.assert_awaited_once()
    number.close.assert_awaited_once()


def test_attachment_conflict_never_detaches_borrowed_link(phone_setup, phone_device):
    from mobilerun.errors.cloud import NumberAttachmentConflict

    number, _, _ = phone_setup
    number.attach.side_effect = NumberAttachmentConflict(operation="Attach", status=409)
    with pytest.raises(NumberAttachmentConflict):
        asyncio.run(phone_demo.main(phone_args(bind=True, number_id="number-1")))
    number.detach.assert_not_awaited()
    number.close.assert_awaited_once()


def test_readiness_failure_releases_number(phone_setup):
    number, _, release = phone_setup
    number.wait_ready.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        asyncio.run(phone_demo.main(phone_args()))
    number.wait_for_code.assert_not_awaited()
    number.close.assert_awaited_once()
    release.assert_awaited_once_with("number-1")


def test_attachment_refuses_unterminable_phone(phone_setup):
    _, create, _ = phone_setup
    options = phone_args(bind=True)
    options.plan = "subscription"
    with pytest.raises(ValueError, match="temporary.*minute"):
        asyncio.run(phone_demo.main(options))
    create.assert_not_called()


@pytest.mark.parametrize("number_plan", ["auto", "included", "rent"])
def test_number_plan_cli_reaches_account_purchase(
    phone_setup, monkeypatch, capsys, number_plan
):
    _, create, _ = phone_setup
    monkeypatch.setattr(
        "sys.argv", ["phone_demo", "--yes", "--number-plan", number_plan]
    )
    options = phone_demo.parse_args()
    asyncio.run(phone_demo.main(options))
    assert create.await_args.kwargs["billing_preference"] == (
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

    phone = SimpleNamespace(
        proxy_status=AsyncMock(return_value=ProxyStatus(True, "socks5", "old-id")),
        set_proxy=AsyncMock(),
        aclose=AsyncMock(),
    )
    run = SimpleNamespace(
        connect=AsyncMock(return_value=phone),
        list_cloud_devices=AsyncMock(
            return_value=[SimpleNamespace(name="tester1", device_id="phone")]
        ),
    )

    @asynccontextmanager
    async def open_client(*, cloud, hitl_gate):
        assert cloud is True
        try:
            yield run
        finally:
            if run.connect.await_count:
                await phone.aclose()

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
    run.connect.assert_awaited_once_with("phone", backend="cloud")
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
    monkeypatch.setattr(proxy_demo, "purchase_connect_proxy", purchase)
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
    proxy = proxy_demo.CloudRotatingProxy(ConnectProxyRef("temporary-id"), device=phone)
    purchase = AsyncMock(return_value=SimpleNamespace(ref=proxy.as_device_proxy()))
    monkeypatch.setattr(proxy_demo, "purchase_connect_proxy", purchase)
    phone.proxy_status.side_effect = [
        ProxyStatus(True, "socks5", "old-id"),
        ProxyStatus(True, "socks5", "temporary-id"),
    ]

    async def close(proxy_id):
        assert proxy_id == "temporary-id"
        assert phone.set_proxy.await_args_list == [
            call(ConnectProxyRef("temporary-id"), replace=True),
            call(ConnectProxyRef("old-id"), replace=True),
        ]

    release = AsyncMock(side_effect=close)
    monkeypatch.setattr(proxy_demo, "release_connect_proxy", release)
    assert run_proxy_demo("--country", "DE", "--yes") == 0
    purchase.assert_awaited_once_with("DE")
    release.assert_awaited_once_with("temporary-id")


def test_country_purchase_is_not_released_when_restore_fails(
    proxy_setup, monkeypatch, capsys
):
    phone, _, items = proxy_setup
    items.pop()
    proxy = proxy_demo.CloudRotatingProxy(ConnectProxyRef("temporary-id"), device=phone)
    monkeypatch.setattr(
        proxy_demo,
        "purchase_connect_proxy",
        AsyncMock(return_value=SimpleNamespace(ref=proxy.as_device_proxy())),
    )
    close = AsyncMock()
    monkeypatch.setattr(proxy_demo, "release_connect_proxy", close)
    phone.proxy_status.side_effect = [
        ProxyStatus(True, "socks5", "old-id"),
        ProxyStatus(True, "socks5", "temporary-id"),
    ]
    phone.set_proxy.side_effect = [None, ProxyOperationError("restore failed")]
    assert run_proxy_demo("--country", "DE", "--yes") == 1
    close.assert_not_awaited()
    assert "release purchased proxy temporary-id if unused" in capsys.readouterr().err


def test_unknown_current_proxy_fails_safely(proxy_setup, capsys):
    proxy_setup[0].proxy_status.return_value = ProxyStatus(True, "socks5", None)
    assert run_proxy_demo() == 1
    assert "identify" in capsys.readouterr().err.lower()
    proxy_setup[0].set_proxy.assert_not_awaited()


def test_proxy_error_reports_failure_and_closes(proxy_setup, capsys):
    proxy_setup[0].set_proxy.side_effect = ProxyOperationError("disconnected")
    assert run_proxy_demo() == 1
    assert "Proxy switch failed" in capsys.readouterr().err
    proxy_setup[0].aclose.assert_awaited_once()


def test_task_demo_creates_minute_phone_and_closes(monkeypatch, capsys):
    events = []
    driver = FakeDriver(device_id="phone")
    phone = fake_device(driver=driver)
    proxy_status = AsyncMock(return_value=ProxyStatus(False, None, None))
    monkeypatch.setattr(phone, "proxy_status", proxy_status)
    proxy = SimpleNamespace(ref=ConnectProxyRef("task-proxy"))
    monkeypatch.setattr(
        task_demo, "select_rotating_proxy", AsyncMock(return_value=proxy)
    )
    phone_create = AsyncMock(return_value=phone)
    run = SimpleNamespace(create_cloud=phone_create)
    client = object()

    @asynccontextmanager
    async def core_client(**kwargs):
        yield run

    @asynccontextmanager
    async def account_client():
        yield client

    monkeypatch.setattr(task_demo, "core_session", core_client)
    monkeypatch.setattr(task_demo, "cloud_client", account_client)
    close = phone.aclose

    async def close_phone():
        events.append("phone")
        await close()

    monkeypatch.setattr(phone, "aclose", close_phone)
    operator = SimpleNamespace(
        do=AsyncMock(
            side_effect=[
                SimpleNamespace(task_id="open"),
                SimpleNamespace(
                    task_id="version", output=task_demo.AndroidVersion(version="15")
                ),
                SimpleNamespace(task_id="timed"),
            ]
        ),
        expect=AsyncMock(
            return_value=SimpleNamespace(task=SimpleNamespace(task_id="expect"))
        ),
    )

    def make_operator(*, client):
        return operator

    monkeypatch.setattr(task_demo, "CloudAgentOperator", make_operator)
    asyncio.run(task_demo.main(yes=True))
    assert phone_create.await_args.kwargs["name"] == "cloud-phone-demo"
    assert phone_create.await_args.kwargs["plan"] == "minute"
    assert phone_create.await_args.kwargs["proxy"] == ConnectProxyRef("task-proxy")
    assert events == ["phone"]
    proxy_status.assert_awaited_once()
    assert ("press_button", ("home",), {}) in driver.calls
    assert operator.do.await_count == 3
    assert operator.do.await_args.args[0] is phone
    assert "15" in capsys.readouterr().out


def test_task_demo_decline_does_not_create(monkeypatch):
    from unittest.mock import Mock

    create = Mock()
    monkeypatch.setattr(task_demo, "select_rotating_proxy", create)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    asyncio.run(task_demo.main(yes=False))
    create.assert_not_called()


def test_task_demo_subscription_rejected_before_creation(monkeypatch):
    create = AsyncMock()
    monkeypatch.setattr(task_demo, "select_rotating_proxy", create)
    with pytest.raises(ValueError, match="temporary.*minute"):
        asyncio.run(task_demo.main(plan="subscription"))
    create.assert_not_called()
