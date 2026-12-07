"""Offline contracts for the device demos."""

import asyncio
import subprocess
import sys
import traceback
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun_core import AppIdentity, InstalledApp

from mobilerun.cli.devices.base import selection as device_selection
from mobilerun.errors import BillingError, BillingRequired
from mobilerun.models import Billing
from tests.demos import app_demo, intro_demo, task_demo, vault_demo
from tests.support import demo_cli
from tests.support.devices import FakeDriver, fake_device
from tests.support.paths import REPO_ROOT


def test_import_does_not_load_agent_addon():
    code = """import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith(('mobilerun.agents', 'mobilerun_agents')):
        raise AssertionError('demo imported agents eagerly')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import tests.demos.intro_demo
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_agent_demo_uses_public_operator(monkeypatch):
    from types import ModuleType

    addon = ModuleType("mobilerun_agents")
    operator = Mock()
    monkeypatch.setattr(addon, "AgentOperator", operator, raising=False)
    monkeypatch.setitem(sys.modules, addon.__name__, addon)
    assert intro_demo.AgentOperator() is operator.return_value


def fake_run(monkeypatch, demo, *devices):
    """Replace factory I/O and still close every connected core device."""

    class FakeMobilerun:
        def __init__(self):
            self.connect = AsyncMock(side_effect=devices)
            self.create_cloud = AsyncMock(side_effect=devices)
            self.local = SimpleNamespace(select_android=AsyncMock(return_value="usb"))
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            for device in devices:
                await device.aclose()
            self.closed = True

    run = FakeMobilerun()
    monkeypatch.setattr(demo, "AsyncMobilerun", Mock(return_value=run))
    return run


def test_main_without_agent_opens_borrowed_devices(monkeypatch):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    device, cloud = fake_device(), fake_device()
    run = fake_run(monkeypatch, intro_demo, device, cloud)
    monkeypatch.setattr(intro_demo, "AGENT", False)
    monkeypatch.setattr(intro_demo, "cloud_client", Mock(), raising=False)
    monkeypatch.setattr(intro_demo, "print_skills", Mock())
    for name in (
        "local_demos",
        "cloud_demos",
        "multiple_devices_demo",
        "new_cloud_device_demo",
        "emulator_demo",
    ):
        monkeypatch.setattr(intro_demo, name, AsyncMock(), raising=False)
    asyncio.run(intro_demo.main(cloud_device="borrowed"))
    assert [call.kwargs["backend"] for call in run.connect.await_args_list] == [
        "local-android-adb",
        "cloud",
    ]
    intro_demo.local_demos.assert_awaited_once_with(device)
    intro_demo.cloud_demos.assert_awaited_once_with(
        cloud, None, billing=Billing.NO_COMMERCE
    )
    intro_demo.cloud_client.assert_not_called()
    assert run.closed


def test_intro_passes_explicit_billing_to_provisioning_and_tasks(monkeypatch):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    cloud = fake_device()
    run = fake_run(monkeypatch, intro_demo, fake_device(), cloud)
    sdk = object()
    operator = Mock()
    monkeypatch.setattr(intro_demo, "AGENT", True)
    monkeypatch.setattr(intro_demo, "cloud_client", Mock(return_value=nullcontext(sdk)))
    monkeypatch.setattr(intro_demo, "AgentOperator", Mock())
    monkeypatch.setattr(intro_demo, "CloudTaskOperator", Mock(return_value=operator))
    monkeypatch.setattr(intro_demo, "print_skills", Mock())
    for name in (
        "local_demos",
        "cloud_demos",
        "multiple_devices_demo",
        "new_cloud_device_demo",
        "emulator_demo",
    ):
        monkeypatch.setattr(intro_demo, name, AsyncMock())

    asyncio.run(intro_demo.main(cloud_device="borrowed", billing="paid"))

    intro_demo.cloud_client.assert_called_once_with(billing=Billing.PAID)
    intro_demo.CloudTaskOperator.assert_called_once_with(
        client=sdk, billing=Billing.PAID
    )
    intro_demo.new_cloud_device_demo.assert_awaited_once_with(run, billing=Billing.PAID)
    intro_demo.cloud_demos.assert_awaited_once_with(
        cloud, operator, billing=Billing.PAID
    )


def test_intro_refuses_new_phone_before_setup_when_agent_disabled(monkeypatch):
    monkeypatch.setattr(intro_demo, "AGENT", False)
    monkeypatch.setattr(intro_demo, "NEW_CLOUD_DEVICE", True)
    login = Mock(side_effect=AssertionError("unexpected login setup"))
    monkeypatch.setattr(intro_demo.LoginStore, "from_settings", login)

    with pytest.raises(BillingRequired, match="requires billing='paid'"):
        asyncio.run(intro_demo.main(billing="no_commerce"))

    login.assert_not_called()


def test_intro_rejects_explicit_empty_billing_instead_of_using_paid_default(
    monkeypatch,
):
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
    login = Mock(side_effect=AssertionError("unexpected login setup"))
    monkeypatch.setattr(intro_demo.LoginStore, "from_settings", login)

    with pytest.raises(BillingError) as caught:
        asyncio.run(intro_demo.main(billing=""))

    assert caught.value.code == "invalid_billing"
    login.assert_not_called()


def test_intro_cli_does_not_echo_invalid_billing(capsys):
    canary = "invalid-billing-canary"
    with pytest.raises(SystemExit) as caught:
        intro_demo.cli(["--live", "--yes", "--billing", canary])
    assert caught.value.code == 2
    assert canary not in capsys.readouterr().err
    assert canary not in "".join(traceback.format_exception(caught.value))


def test_intro_temporary_phone_uses_a_borrowed_proxy(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    monkeypatch.chdir(tmp_path)
    driver = FakeDriver(device_id="temporary")
    run = fake_run(monkeypatch, intro_demo, fake_device(driver=driver))
    proxy = SimpleNamespace(as_device_proxy=lambda: "proxy-reference")
    rotating = SimpleNamespace(select=AsyncMock(return_value=proxy))
    monkeypatch.setattr(intro_demo, "CloudRotatingProxy", rotating, raising=False)
    monkeypatch.setattr(intro_demo, "NEW_CLOUD_DEVICE", True)
    with pytest.raises(BillingRequired):
        asyncio.run(intro_demo.new_cloud_device_demo(run))
    run.create_cloud.assert_not_awaited()
    rotating.select.assert_not_awaited()
    asyncio.run(intro_demo.new_cloud_device_demo(run, billing="paid"))
    run.create_cloud.assert_awaited_once()
    options = run.create_cloud.await_args.kwargs
    assert (options["plan"], options["keep"], options["proxy"]) == (
        "minute",
        False,
        "proxy-reference",
    )
    assert (
        tmp_path / "fresh-cloud-screenshot.png"
    ).read_bytes() == driver.screenshot_bytes


def test_intro_records_and_replays_core_actions(monkeypatch, tmp_path, capsys):
    from mobilerun.macro import load_macro

    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "0")
    driver = FakeDriver()

    async def run():
        async with fake_device(driver=driver) as device:
            await intro_demo.macro_demo(device)

    asyncio.run(run())
    assert [step.action.name for step in load_macro("intro-demo")] == [
        "start_app",
        "wait",
        "swipe",
        "wait",
        "key",
    ]
    assert [call[0] for call in driver.calls].count("swipe") == 2
    assert "macro replay: True" in capsys.readouterr().out


def test_help_exits_without_running_demo(monkeypatch):
    main = AsyncMock()
    run = Mock()
    monkeypatch.setattr(intro_demo, "main", main)
    monkeypatch.setattr(intro_demo.asyncio, "run", run)
    with pytest.raises(SystemExit) as exc:
        intro_demo.cli(["--help"])
    assert exc.value.code == 0
    main.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("new_phone", [False, True])
def test_declining_does_not_run_demo(monkeypatch, capsys, new_phone):
    main = AsyncMock()
    monkeypatch.setattr(intro_demo, "main", main)
    monkeypatch.setattr(intro_demo, "NEW_CLOUD_DEVICE", new_phone)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "n")
    intro_demo.cli(["--live"])
    main.assert_not_called()
    assert "cloud task" in prompts[0].lower()
    assert "llm" in prompts[0].lower()
    assert ("new cloud phone" in prompts[0].lower()) is new_phone
    assert "Cancelled" in capsys.readouterr().out


@pytest.mark.parametrize(
    "flags,expected", [([], Billing.NO_COMMERCE), (["--billing", "paid"], Billing.PAID)]
)
def test_yes_runs_main(monkeypatch, flags, expected):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    main = AsyncMock(return_value=None)
    monkeypatch.setattr(intro_demo, "main", main)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected prompt"))
    assert intro_demo.cli(["--live", "--yes", *flags]) == 0
    main.assert_awaited_once_with(serial=None, cloud_device=None, billing=expected)


def test_script_help_in_isolated_mode():
    root = REPO_ROOT
    script = root / "tests/demos/intro_demo.py"
    # Fail closed: if --help ever reaches asyncio.run, abort before the demo runs.
    launcher = (
        "import asyncio, runpy, sys\n"
        "def _blocked(coro, *a, **kw):\n"
        "    coro.close()\n"
        "    raise SystemExit('demo started during --help')\n"
        "asyncio.run = _blocked\n"
        f"sys.path[:] = [p for p in sys.path if p != {str(root)!r}]\n"
        f"sys.argv = [{str(script)!r}, '--help']\n"
        f"runpy.run_path({str(script)!r}, run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", launcher],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--yes" in result.stdout


@pytest.mark.parametrize("demo", [app_demo, intro_demo, task_demo])
@pytest.mark.parametrize("default", ["included", "no_commerce"])
def test_paid_demo_refuses_before_setup_and_shows_billing_hint(
    monkeypatch, capsys, demo, default
):
    monkeypatch.setenv("MOBILERUN_BILLING", default)
    factory = Mock(side_effect=AssertionError("unexpected setup"))
    monkeypatch.setattr(demo, "AsyncMobilerun", factory)
    monkeypatch.setattr(intro_demo, "AGENT", True)
    if demo is task_demo:
        monkeypatch.setattr(task_demo, "CloudRotatingProxy", factory)
    if demo is not task_demo:
        result = demo.cli(["--live", "--yes"])
    else:
        result = demo_cli.run_live(demo.main(yes=True))
    assert result == 1
    error = capsys.readouterr().err
    assert "--billing paid" in error
    assert "not reachable" not in error
    factory.assert_not_called()


def test_app_cli_accepts_billing_override(monkeypatch):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    main = AsyncMock(return_value=None)
    monkeypatch.setattr(app_demo, "main", main)
    assert app_demo.cli(["--live", "--yes", "--billing", "paid"]) == 0
    main.assert_awaited_once_with(
        yes=True, serial=None, cloud_device=None, billing=Billing.PAID
    )


@pytest.mark.parametrize("expect_fails", [False, True])
def test_app_demo_runs_on_both_devices(monkeypatch, capsys, expect_fails):
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")

    drivers = [FakeDriver(device_id="usb"), FakeDriver(device_id="remote")]
    devices = [fake_device(driver=driver) for driver in drivers]
    run = fake_run(monkeypatch, app_demo, *devices)
    client = object()
    monkeypatch.setattr(app_demo, "cloud_client", lambda **_: nullcontext(client))
    operators = []
    for i, device in enumerate(devices):
        monkeypatch.setattr(
            device,
            "install_app",
            AsyncMock(
                return_value=InstalledApp(
                    AppIdentity(f"counter.app{i}", 1, "1.0"),
                    "Counter",
                )
            ),
        )
        monkeypatch.setattr(device, "wait", AsyncMock())
        operators.append(
            SimpleNamespace(
                do=AsyncMock(
                    return_value=SimpleNamespace(output=app_demo.CounterValue(value=10))
                ),
                expect=AsyncMock(return_value=SimpleNamespace(passed=True)),
            )
        )
    if expect_fails:
        operators[1].expect.side_effect = RuntimeError("expectation unavailable")
    monkeypatch.setattr(app_demo, "local_operator", lambda: operators[0])
    cloud_operator = Mock(return_value=operators[1])
    monkeypatch.setattr(app_demo, "CloudTaskOperator", cloud_operator)
    asyncio.run(app_demo.main(yes=True, cloud_device="borrowed", billing="paid"))

    cloud_operator.assert_called_once_with(client=client, billing=Billing.PAID)
    run.create_cloud.assert_not_awaited()
    assert run.closed
    for i, (device, driver, operator) in enumerate(
        zip(devices, drivers, operators, strict=True)
    ):
        device.install_app.assert_awaited_once_with(app_demo.APK)
        device.wait.assert_awaited_once_with(2)
        assert [call[:2] for call in driver.calls] == [
            ("start_app", (f"counter.app{i}",)),
            ("press_button", ("home",)),
        ]
        operator.do.assert_awaited_once_with(
            device,
            "Count to ten: tap the increment button 10 times",
            output=app_demo.CounterValue,
        )
        operator.expect.assert_awaited_once_with(device, "The counter shows 10")
    output = capsys.readouterr().out
    assert "local counter: 10" in output
    assert "cloud counter: 10" in output
    assert "local expect: True" in output
    assert ("cloud expect: True" in output) is not expect_fails
    assert ("expect failed: expectation unavailable" in output) is expect_fails


@pytest.mark.parametrize("demo", [app_demo, task_demo])
def test_decline_does_not_open_device_client(demo, monkeypatch):
    create = Mock()
    monkeypatch.setattr(demo, "AsyncMobilerun", create)
    monkeypatch.setattr(
        demo, "cloud_client", Mock(side_effect=AssertionError("unexpected SDK client"))
    )
    if demo is task_demo:
        monkeypatch.setattr(
            demo,
            "CloudRotatingProxy",
            Mock(side_effect=AssertionError("unexpected proxy")),
        )
    monkeypatch.setattr("builtins.input", lambda _: "n")
    asyncio.run(demo.main(yes=False))
    create.assert_not_called()


@pytest.mark.parametrize(
    ("billing", "plan"),
    [
        (Billing.INCLUDED, None),
        (Billing.INCLUDED, "minute"),
        (Billing.NO_COMMERCE, None),
        (Billing.PAID, "subscription"),
        (Billing.PAID, "auto"),
    ],
)
def test_task_refuses_incompatible_billing_or_plan(monkeypatch, billing, plan):
    factory = Mock()
    monkeypatch.setattr(task_demo, "AsyncMobilerun", factory)
    proxy = Mock()
    monkeypatch.setattr(task_demo, "CloudRotatingProxy", proxy)
    expected = BillingRequired if billing is not Billing.PAID else ValueError
    with pytest.raises(expected, match="--billing paid|--plan minute"):
        asyncio.run(task_demo.main(yes=True, billing=billing, plan=plan))
    factory.assert_not_called()
    assert not proxy.mock_calls


@pytest.mark.parametrize("purchase", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_task_passes_phone_to_operator_and_closes_proxy_last(
    monkeypatch, capsys, purchase, fail
):
    from contextlib import nullcontext

    from mobilerun_core import ConnectProxyRef

    driver = FakeDriver(device_id="temporary")
    phone = fake_device(driver=driver)
    monkeypatch.setattr(
        phone, "proxy_status", AsyncMock(return_value=SimpleNamespace(connected=True))
    )
    run = fake_run(monkeypatch, task_demo, phone)
    released = []
    ref = ConnectProxyRef("demo-proxy")

    async def close_proxy():
        assert run.closed
        if purchase:
            released.append(ref.id)

    proxy = SimpleNamespace(
        as_device_proxy=lambda: ref, close=AsyncMock(side_effect=close_proxy)
    )
    rotating = SimpleNamespace(
        select=AsyncMock(return_value=proxy), purchase=AsyncMock(return_value=proxy)
    )
    if purchase:
        rotating.select.side_effect = LookupError("no capacity")
    monkeypatch.setattr(task_demo, "CloudRotatingProxy", rotating)
    client = object()
    monkeypatch.setattr(task_demo, "cloud_client", lambda **_: nullcontext(client))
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
            return_value=SimpleNamespace(task=SimpleNamespace(task_id="check"))
        ),
    )
    operator_factory = Mock(return_value=operator)
    monkeypatch.setattr(task_demo, "CloudTaskOperator", operator_factory)
    if fail:
        operator.do.side_effect = RuntimeError("task failed")
        with pytest.raises(RuntimeError, match="task failed"):
            asyncio.run(task_demo.main(yes=True, billing=Billing.PAID))
    else:
        asyncio.run(task_demo.main(yes=True, billing=Billing.PAID))
        assert "Android version: 15" in capsys.readouterr().out
        assert ("press_button", ("home",), {}) in driver.calls
        operator.expect.assert_awaited_once_with(phone, "The Settings app is open")
        assert operator.do.await_args.kwargs == {"timeout": 120}
    operator_factory.assert_called_once_with(client=client, billing=Billing.PAID)
    assert all(call.args[0] is phone for call in operator.do.await_args_list)
    assert run.create_cloud.await_args.kwargs["proxy"] == ref
    assert run.create_cloud.await_args.kwargs["keep"] is False
    assert run.create_cloud.await_args.kwargs["plan"] == "minute"
    assert rotating.purchase.await_count == int(purchase)
    proxy.close.assert_awaited_once()
    assert released == ([ref.id] if purchase else [])


def test_macro_closes_device_on_success(monkeypatch, tmp_path):
    from tests.demos import macro_demo as demo

    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "0")
    run = fake_run(monkeypatch, device_selection, fake_device())
    result = CliRunner().invoke(demo.cli, ["--device", "emulator-5556"])
    assert result.exit_code == 0, result.output
    run.connect.assert_awaited_once_with(
        "emulator-5556", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )
    assert run.closed


def test_macro_closes_device_on_failure(monkeypatch, tmp_path):
    from tests.demos import macro_demo as demo

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    driver = FakeDriver(failures={"start_app": RuntimeError("failed")})
    run = fake_run(monkeypatch, device_selection, fake_device(driver=driver))
    result = CliRunner().invoke(demo.cli, ["--device", "emulator-5554"])
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "failed"
    assert run.closed


def setup_vault_demo(monkeypatch, *, initial="home", typed="demo-user", fail=False):
    driver = FakeDriver()
    edit = driver.ui_tree["a11y_tree"][0]
    search = {
        "resourceId": "search",
        "text": "Search settings",
        "boundsInScreen": {"left": 10, "top": 0, "right": 30, "bottom": 20},
    }
    clear = {
        "resourceId": "search_clear_button",
        "boundsInScreen": {"left": 40, "top": 20, "right": 60, "bottom": 40},
    }
    driver.ui_tree["a11y_tree"] = {
        "home": [search],
        "search": [edit, clear],
        "missing": [],
    }[initial]
    device = fake_device(driver=driver, hitl_gate=lambda _action, _args: True)
    monkeypatch.setattr(device, "wait", AsyncMock())
    run = fake_run(monkeypatch, vault_demo, device)
    real_tap = driver.tap

    async def tap(x, y):
        await real_tap(x, y)
        if y < 20 or x >= 40:
            driver.ui_tree["a11y_tree"] = [edit]

    monkeypatch.setattr(driver, "tap", tap)

    async def type_secret(name, *, package, field):
        if fail:
            raise RuntimeError("failed")
        edit["text"] = typed

    vault = SimpleNamespace(
        list=AsyncMock(
            return_value=[
                {"package": vault_demo.PACKAGE, "name": "work", "fields": ["username"]}
            ]
        ),
        save=AsyncMock(),
        delete=AsyncMock(),
        close=AsyncMock(),
        type_secret=AsyncMock(side_effect=type_secret),
    )
    provider = Mock(return_value=vault)
    monkeypatch.setattr(vault_demo, "CloudCredentials", provider)
    return vault, provider, device, driver, run


def test_vault_demo_saves_types_and_cleans_up(monkeypatch, capsys):
    vault, provider, device, driver, run = setup_vault_demo(monkeypatch)
    asyncio.run(vault_demo.main())
    name = vault.save.await_args.args[1]
    provider.assert_called_once_with(device=device)
    vault.type_secret.assert_awaited_once_with(
        name, package=vault_demo.PACKAGE, field="username"
    )
    vault.delete.assert_awaited_once_with(vault_demo.PACKAGE, name)
    vault.close.assert_awaited_once()
    assert run.closed
    output = capsys.readouterr().out
    assert "work" in output
    assert "demo-password" not in output
    assert "Field now contains: demo-user" in output
    assert driver.calls[0][:2] == ("start_app", ("com.android.settings",))
    assert [args for action, args, _ in driver.calls if action == "tap"] == [
        (20, 10),
        (20, 30),
    ]
    assert driver.calls[-1][:2] == ("press_button", ("home",))


def test_vault_cleanup_on_typing_error(monkeypatch):
    vault, _, _, driver, run = setup_vault_demo(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="failed"):
        asyncio.run(vault_demo.main())
    vault.delete.assert_awaited_once()
    vault.close.assert_awaited_once()
    assert driver.calls[-1][:2] == ("press_button", ("home",))
    assert run.closed


def test_vault_closes_after_list_failure_without_deleting(monkeypatch):
    vault, _, _, _, run = setup_vault_demo(monkeypatch)
    vault.list.side_effect = RuntimeError("listing failed")
    with pytest.raises(RuntimeError, match="listing failed"):
        asyncio.run(vault_demo.main())
    vault.save.assert_not_awaited()
    vault.delete.assert_not_awaited()
    vault.close.assert_awaited_once()
    assert run.closed


def test_vault_closes_device_even_if_delete_fails(monkeypatch):
    vault, _, _, _, run = setup_vault_demo(monkeypatch)
    vault.delete.side_effect = RuntimeError("delete failed")
    with pytest.raises(RuntimeError, match="delete failed"):
        asyncio.run(vault_demo.main())
    vault.close.assert_awaited_once()
    assert run.closed


def test_existing_search_is_cleared_before_typing(monkeypatch):
    vault, _, _, driver, _ = setup_vault_demo(monkeypatch, initial="search")
    asyncio.run(vault_demo.main())
    assert [args for action, args, _ in driver.calls if action == "tap"] == [
        (50, 30),
        (20, 30),
    ]
    vault.type_secret.assert_awaited_once()


def test_missing_search_still_cleans_up(monkeypatch):
    vault, _, _, driver, run = setup_vault_demo(monkeypatch, initial="missing")
    with pytest.raises(RuntimeError, match="search entry not found"):
        asyncio.run(vault_demo.main())
    vault.type_secret.assert_not_awaited()
    vault.delete.assert_awaited_once()
    assert driver.calls[-1][:2] == ("press_button", ("home",))
    assert run.closed


def test_wrong_focused_text_is_not_printed(monkeypatch, capsys):
    vault, _, _, _, _ = setup_vault_demo(monkeypatch, typed="private-existing-text")
    with pytest.raises(RuntimeError, match="not visible"):
        asyncio.run(vault_demo.main())
    assert "private-existing-text" not in capsys.readouterr().out
    vault.delete.assert_awaited_once()
