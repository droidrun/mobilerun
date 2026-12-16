"""Interactive prompts, menu navigation, and safe defaults in automation."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    ConnectProxyRef,
    DeviceDescriptor,
    ProxyAlreadyConfigured,
    SetupResult,
)
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import mobilerun.cli.credentials as credentials
import mobilerun.cli.proxy as proxy
from mobilerun.cli.base import menu, prompts, safety
from mobilerun.cli.base.prompts import SelectChoice, select_prompt_async
from mobilerun.cli.devices.app.uninstall import uninstall
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.clients.local.login_store import LoginStore
from tests.support.devices import FakeDriver, fake_device


def test_select_inside_running_event_loop():
    async def run():
        with (
            create_pipe_input() as input,
            create_app_session(input=input, output=DummyOutput()),
        ):
            input.send_text("\r")
            return await select_prompt_async("Select", [SelectChoice("one", "One")])

    assert asyncio.run(run()) == "one"


def test_uninstall_interactive_app_picker(monkeypatch):
    driver = FakeDriver(apps=[{"package": "com.example", "label": "Example"}])

    @asynccontextmanager
    async def owner(*, hitl_gate, **kwargs):
        async with fake_device(driver=driver, hitl_gate=hitl_gate) as phone:
            yield SimpleNamespace(connect=AsyncMock(return_value=phone))

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    with (
        create_pipe_input() as input,
        create_app_session(input=input, output=DummyOutput()),
    ):
        input.send_text("\r")
        result = CliRunner().invoke(uninstall, ["--yes", "--device", "fake"])
    assert result.exit_code == 0, result.output
    assert driver.calls[-1] == ("uninstall_app", ("com.example",), {})


def test_prompt_failure_has_clear_error(monkeypatch):
    async def fail():
        raise RuntimeError("terminal unavailable")

    prompt = SimpleNamespace(execute_async=fail)
    with pytest.raises(click.ClickException, match="Interactive prompt failed") as exc:
        asyncio.run(async_call(prompt))
    assert str(exc.value.__cause__) == "terminal unavailable"


async def async_call(prompt):
    return await prompts._execute_async(prompt)


@pytest.mark.parametrize("kind", ["select", "text", "secret"])
def test_timed_cancellation_closes_real_prompt_promptly(kind):
    async def run():
        with (
            create_pipe_input() as input,
            create_app_session(input=input, output=DummyOutput()),
        ):
            prompt = (
                prompts._select("Select", [SelectChoice("one", "One")])
                if kind == "select"
                else prompts._text("Text", secret=kind == "secret")
            )
            application = (
                prompt._application if kind == "select" else prompt._session.app
            )
            task = asyncio.create_task(prompts._execute_async(prompt))
            await asyncio.sleep(0.02)
            assert application.is_running
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=0.3)
            assert not application.is_running
            assert not [
                t
                for t in asyncio.all_tasks()
                if t is not asyncio.current_task() and not t.done()
            ]

    asyncio.run(run())


@pytest.mark.parametrize("key, expected", [("\x1b", None), ("\x03", KeyboardInterrupt)])
def test_async_prompt_existing_cancel_keybindings(key, expected):
    async def run():
        with (
            create_pipe_input() as input,
            create_app_session(input=input, output=DummyOutput()),
        ):
            input.send_text(key)
            if expected is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    await select_prompt_async("Select", [SelectChoice("one", "One")])
            else:
                assert (
                    await select_prompt_async("Select", [SelectChoice("one", "One")])
                    is None
                )

    asyncio.run(run())


@pytest.mark.parametrize("secret", [False, True])
def test_async_text_escape_retains_empty_cancel_result(secret):
    async def run():
        with (
            create_pipe_input() as input,
            create_app_session(input=input, output=DummyOutput()),
        ):
            input.send_text("\x1b")
            assert await prompts.text_prompt_async("Text", secret=secret) == ""

    asyncio.run(run())


def test_sync_prompt_rejects_running_loop_before_creating_coroutine():
    async def run():
        prompt = SimpleNamespace(
            execute=lambda: pytest.fail("sync execute must not run")
        )
        with pytest.raises(
            click.ClickException, match=r"corresponding \*_async prompt"
        ):
            prompts._execute(prompt)

    asyncio.run(run())


def test_direct_command_prompts_for_missing_integer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda message: "42", raising=False)

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    @click.argument("x", type=int)
    def tap(x: int) -> None:
        click.echo(f"{x}:{type(x).__name__}")

    result = CliRunner().invoke(group, ["tap"])
    assert result.exit_code == 0, result.output
    assert "42:int" in result.output


def test_required_option_uses_typed_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(
        menu, "select_prompt", lambda message, choices: choices[0].value
    )

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    @click.option(
        "--device",
        required=True,
        cls=menu.PromptingOption,
        choices=lambda ctx: [menu.SelectChoice("serial-1", "Device")],
    )
    def show(device: str) -> None:
        click.echo(device)

    result = CliRunner().invoke(group, ["show"])
    assert result.exit_code == 0, result.output
    assert "serial-1" in result.output


@pytest.mark.parametrize("interrupted,expected", [(False, 0), (True, 130)])
def test_prompt_cancel(
    monkeypatch: pytest.MonkeyPatch, interrupted: bool, expected: int
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)

    def select(message: str, choices: object) -> None:
        if interrupted:
            raise KeyboardInterrupt
        return None

    monkeypatch.setattr(menu, "select_prompt", select)

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    @click.argument("value", type=click.Choice(["one"]))
    def show(value: str) -> None:
        raise AssertionError("cancelled command ran")

    assert CliRunner().invoke(group, ["show"]).exit_code == expected


def test_non_tty_retains_missing_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: False)

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    @click.argument("x", type=int)
    def tap(x: int) -> None:
        pass

    result = CliRunner().invoke(group, ["tap"])
    assert result.exit_code == 2
    assert "Missing argument 'X'" in result.output


def test_menu_set_default_prompts_address(monkeypatch: pytest.MonkeyPatch) -> None:
    from mobilerun.cli.devices import set_default as connect_module
    from mobilerun.cli.devices.group import device

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "select_prompt", lambda message, choices: "set-default")
    monkeypatch.setattr(connect_module, "is_interactive", lambda: True)
    monkeypatch.setattr(connect_module, "discover_devices", AsyncMock(return_value=[]))
    seen = []
    order = []

    def select(message, choices):
        order.append(message)
        seen.extend(choice.label for choice in choices)
        return "__add_address__"

    def text(message):
        order.append(message)
        return "127.0.0.1:5555"

    connect = AsyncMock()

    @asynccontextmanager
    async def owner(*, hitl_gate, **kwargs):
        async def connect_address(serial):
            await hitl_gate("local.connect_android", {"serial": serial})
            return SetupResult(True, serial, "connect_android")

        connect.side_effect = connect_address
        yield SimpleNamespace(local=SimpleNamespace(connect_android=connect))

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    monkeypatch.setattr(
        approval,
        "confirm_prompt_async",
        AsyncMock(side_effect=lambda message, **_: order.append(message) or True),
    )
    monkeypatch.setattr(connect_module, "select_prompt", AsyncMock(side_effect=select))
    monkeypatch.setattr(connect_module, "text_prompt", AsyncMock(side_effect=text))
    saved = []
    monkeypatch.setattr(
        connect_module, "save_default_device", lambda target, **kw: saved.append(target)
    )
    result = CliRunner().invoke(device, [])
    assert result.exit_code == 0, result.output
    assert seen[-1] == "Add device by address (host:port)…"
    assert saved == ["127.0.0.1:5555"]
    connect.assert_awaited_once_with("127.0.0.1:5555")
    assert order == [
        "Select a device",
        "Device address (host[:port])",
        "Approve local connect android?",
    ]


def test_cli_command_tree_required_parameters_are_prompting() -> None:
    from mobilerun.cli.app import cli

    def walk(command: click.Command, path: str) -> None:
        menu.prepare_command(command)
        for param in command.params:
            if param.required:
                assert isinstance(
                    param, menu.PromptingParameter
                ), f"{path}: {param.name}"
        if isinstance(command, click.Group):
            assert isinstance(command, menu.MenuGroup), path
            ctx = click.Context(command, info_name=command.name)
            for name in command.list_commands(ctx):
                if path == "mobilerun" and name == "skills":
                    continue
                child = command.get_command(ctx, name)
                assert child is not None
                walk(child, f"{path} {name}")

    walk(cli, "mobilerun")


def test_unset_default_clears_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from mobilerun.cli.devices import unset_default as disconnect_module
    from mobilerun.cli.devices.group import device

    monkeypatch.setattr(
        disconnect_module.ConfigLoader,
        "load",
        lambda _: SimpleNamespace(device=SimpleNamespace(serial="serial-1")),
    )

    @asynccontextmanager
    async def owner(**kwargs):
        yield SimpleNamespace()

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    saved = []
    monkeypatch.setattr(
        disconnect_module,
        "save_default_device",
        lambda target, **kw: saved.append(target),
    )
    result = CliRunner().invoke(device, ["unset-default"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "✓ Disconnected serial-1"
    assert saved == [None]


def test_cloud_resource_choices_only_list_mailboxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from mobilerun.cli.base import choices

    list_mailboxes = AsyncMock(
        return_value=[SimpleNamespace(id="id-1", address="mail@example.test")]
    )
    monkeypatch.setattr(choices.Mailboxes, "list", list_mailboxes)
    result = choices.mailboxes(click.Context(click.Command("test")))
    assert result == [menu.SelectChoice("id-1", "mail@example.test")]
    list_mailboxes.assert_awaited_once_with()


def test_direct_tap_prompts_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    from mobilerun.cli.devices.base import device as device_commands
    from mobilerun.cli.devices.group import device
    from mobilerun.cli.devices.utils.connection import device as connection

    monkeypatch.setattr(device_commands, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    labels: list[str] = []

    async def text(message: str) -> str:
        connect.assert_awaited_once()
        labels.append(message)
        return {"X coordinate": "12", "Y coordinate": "34"}[message]

    monkeypatch.setattr(pickers, "text_prompt_async", text)
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    connect = AsyncMock(return_value=phone)
    monkeypatch.setattr(
        connection,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    "serial-1", "local-android-adb", "android", state="device"
                ),
            ]
        ),
    )

    @asynccontextmanager
    async def owner(**kwargs):
        try:
            yield SimpleNamespace(connect=connect)
        finally:
            await phone.aclose()

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    result = CliRunner().invoke(device, ["input", "tap"])
    assert result.exit_code == 0, result.output
    assert labels == ["X coordinate", "Y coordinate"]
    connect.assert_awaited_once()
    assert connect.await_args.args == ("serial-1",)
    assert driver.calls == [("tap", (12, 34), {})]


def test_required_text_cancels_after_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    replies = iter(["  ", "  host:5555  "])
    monkeypatch.setattr(menu, "text_prompt", lambda message: next(replies))

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    @click.argument("address")
    def connect(address: str) -> None:
        click.echo(f"connected:{address}")

    result = CliRunner().invoke(group, ["connect"])
    assert result.exit_code == 0, result.output
    assert "Cancelled." in result.output
    assert "connected:" not in result.output


def test_sync_confirmation_default_and_escape(monkeypatch):
    seen = []

    def select(message, choices, *, default):
        seen.append((message, [choice.value for choice in choices], default))
        return None

    monkeypatch.setattr(prompts, "select_prompt", select)
    assert prompts.confirm_prompt("Continue?") is False
    assert seen == [("Continue?", ["yes", "no"], "no")]


def test_sync_confirmation_yes_with_default_yes(monkeypatch):
    monkeypatch.setattr(
        prompts, "select_prompt", lambda message, choices, *, default: default
    )
    assert prompts.confirm_prompt("Replace?", default=True) is True


def test_async_safety_uses_prompt_and_yes_skips(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt, raising=False)

    @click.command()
    def command():
        async def invoke():
            await safety.confirm_action_async("delete", "Warning", yes=False)
            await safety.confirm_action_async("delete", "Warning", yes=True)

        asyncio.run(invoke())

    result = CliRunner().invoke(command)
    assert result.exit_code == 0, result.output
    prompt.assert_awaited_once_with("Continue?", default=False)


def test_async_safety_noninteractive_never_reads_prompt(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt, raising=False)

    @click.command()
    def command():
        asyncio.run(safety.confirm_action_async("delete", "Warning", yes=False))

    result = CliRunner().invoke(command, input="y\n")
    assert result.exit_code == 1
    assert "--yes" in result.output
    prompt.assert_not_awaited()


def test_async_safety_decline_exits_zero(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)

    @click.command()
    def command():
        asyncio.run(safety.confirm_action_async("delete", "Warning", yes=False))
        click.echo("should not run")

    result = CliRunner().invoke(command)
    assert result.exit_code == 0
    assert "should not run" not in result.output
    prompt.assert_awaited_once_with("Continue?", default=False)


def test_paid_proxy_json_requires_yes_without_a_terminal(monkeypatch):
    import mobilerun.cli.proxy as group
    from mobilerun.clients.cloud.transport import client as connection

    client = AsyncMock(side_effect=AssertionError("must not construct a client"))
    monkeypatch.setattr(connection, "cloud_client", client)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))

    result = CliRunner().invoke(group.proxy, ["create", "--country", "US", "--json"])
    assert result.exit_code != 0
    assert "without confirmation; pass --yes" in result.stderr
    assert not result.stdout
    client.assert_not_called()
    safety.confirm_prompt_async.assert_not_awaited()


def test_async_safety_noninteractive_yes_skips_prompt(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)

    @click.command()
    def command():
        asyncio.run(safety.confirm_action_async("delete", "Warning", yes=True))

    result = CliRunner().invoke(command)
    assert result.exit_code == 0, result.output
    prompt.assert_not_awaited()


@pytest.mark.parametrize("tty", [True, False])
def test_proxy_replacement_requires_opt_in(monkeypatch, tty):
    closed = []
    writes = []
    phone_id = "818c5ba1-e22a-4cc8-8408-aeef33d443cf"

    @asynccontextmanager
    async def owner(*, hitl_gate, **kwargs):
        phone = fake_device()

        async def set_proxy(value, *, replace=False):
            if not replace:
                raise ProxyAlreadyConfigured("occupied")
            await hitl_gate("device.set_proxy", {})
            writes.append(value)

        monkeypatch.setattr(phone, "set_proxy", AsyncMock(side_effect=set_proxy))
        monkeypatch.setattr(phone, "proxy_status", AsyncMock())
        try:
            yield SimpleNamespace(connect=AsyncMock(return_value=phone))
        finally:
            await phone.aclose()
            closed.append(phone)

    prompt = AsyncMock(side_effect=lambda message, *, default: default)
    core_prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(proxy.menu, "is_interactive", lambda: tty)
    monkeypatch.setattr(approval, "is_interactive", lambda: tty)
    monkeypatch.setattr(selection, "AsyncMobilerun", owner)
    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test"
    )
    monkeypatch.setattr(approval, "confirm_prompt_async", core_prompt)
    monkeypatch.setattr(proxy, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(proxy.proxy, ["bind", "new", phone_id])
    assert len(closed) == 1
    assert closed[0].set_proxy.await_args_list[0].args == (ConnectProxyRef("new"),)
    assert closed[0].set_proxy.await_args_list[0].kwargs == {"replace": False}
    assert closed[0].set_proxy.await_count == 1
    closed[0].proxy_status.assert_not_awaited()
    assert writes == []
    assert prompt.await_count == int(tty)
    core_prompt.assert_not_awaited()
    assert result.exit_code == (0 if tty else 1), result.output
    assert ("Cancelled." if tty else "--force") in result.output


@pytest.mark.parametrize("tty", [True, False])
def test_confirmed_credential_delete_skips_field_selection(monkeypatch, tty):
    delete = AsyncMock()
    monkeypatch.setattr(
        credentials.CloudCredentials,
        "delete",
        lambda vault, *args: delete(vault.package, *args),
    )
    monkeypatch.setattr(
        "mobilerun.core.credentials.cloud.cloud_client",
        lambda: SimpleNamespace(close=AsyncMock()),
    )
    monkeypatch.setattr(credentials, "is_interactive", lambda: tty)
    prompt = Mock(return_value=None)
    monkeypatch.setattr(credentials, "select_prompt", prompt)
    result = CliRunner().invoke(
        credentials.credentials, ["delete", "app", "work", "--yes"]
    )
    assert result.exit_code == 0, result.output
    prompt.assert_not_called()
    delete.assert_awaited_once_with("app", "work", None)


def test_back_returns_to_parent_and_root_says_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    selections = iter(["child", "__back__", "__back__"])
    seen: list[list[str]] = []

    def select(message: str, choices: list[menu.SelectChoice]) -> str:
        seen.append([choice.label for choice in choices])
        return next(selections)

    monkeypatch.setattr(menu, "select_prompt", select)

    @click.group(cls=menu.MenuGroup)
    def root() -> None:
        pass

    @root.group()
    def child() -> None:
        pass

    @child.command()
    def leaf() -> None:
        pass

    result = CliRunner().invoke(root, [])
    assert result.exit_code == 0, result.output
    assert len(seen) == 3
    assert seen[0][-1] == "Exit" and seen[1][-1] == "Back"


def test_unknown_command_suggests_nearest_match() -> None:
    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    def device() -> None:
        pass

    result = CliRunner().invoke(group, ["devce"])
    assert result.exit_code == 2
    assert "Did you mean 'device'?" in result.output


@pytest.mark.parametrize(
    "module_name,command,args,action",
    [
        (
            "mobilerun.cli.mailbox",
            "mailbox",
            ["release", "id1"],
            "release mailbox",
        ),
        (
            "mobilerun.cli.phone_number",
            "number",
            ["release", "id1"],
            "release number",
        ),
    ],
)
def test_resource_actions_refuse_noninteractive_without_yes(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    command: str,
    args: list[str],
    action: str,
) -> None:
    from importlib import import_module

    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    group = getattr(import_module(module_name), command)
    result = CliRunner().invoke(group, args)
    assert result.exit_code == 1, result.output
    assert f"Refusing to {action} without confirmation; pass --yes." in result.output


def test_auth_status_json_omits_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from mobilerun.cli.auth import status
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        status.Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user", auth_method="api_key"
            )
        ),
    )

    monkeypatch.setattr(LoginStore, "load", lambda self: None)
    monkeypatch.setenv("MOBILERUN_API_KEY", "abcdefghijk")
    result = CliRunner().invoke(status.whoami, ["--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["source"] == "environment"
    assert "api_key" not in json.loads(result.output)
    assert "abcdefghijk" not in result.output


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completion_works_for_each_shell(
    shell: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    from mobilerun.cli.app import cli

    monkeypatch.setattr(
        importlib.import_module("mobilerun.cli.base.completion"),
        "_bash_version",
        lambda: (5, 2),
    )
    result = CliRunner().invoke(cli, ["completion", shell])
    assert result.exit_code == 0, result.output
    assert "_MOBILERUN_COMPLETE" in result.output
    assert "_mobilerun_completion" in result.output


def test_escape_returns_to_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    replies = iter(["child", None, "__back__"])
    monkeypatch.setattr(menu, "select_prompt", lambda message, choices: next(replies))

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.group()
    def child() -> None:
        pass

    @child.command()
    def leaf() -> None:
        pass

    assert CliRunner().invoke(group, []).exit_code == 0
    with pytest.raises(StopIteration):
        next(replies)


def test_ctrl_c_from_menu_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)

    def interrupt(message: str, choices: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(menu, "select_prompt", interrupt)

    @click.group(cls=menu.MenuGroup)
    def group() -> None:
        pass

    @group.command()
    def leaf() -> None:
        pass

    assert CliRunner().invoke(group, []).exit_code == 130


def test_root_help_contains_examples() -> None:
    from mobilerun.cli.app import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    from mobilerun.addons.plugins import discover
    from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP

    for example in ("mobilerun device list", "mobilerun skills install"):
        assert example in result.output
    if "agent" in discover(CLI_ENTRY_POINT_GROUP):
        assert "mobilerun agent run" in result.output
    else:
        assert "mobilerun agent run" not in result.output


def test_release_warns_and_yes_skips_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mobilerun.cli.mailbox as group

    release = AsyncMock(return_value="cancel_scheduled")
    monkeypatch.setattr(
        group.CloudMailbox,
        "release",
        lambda resource, _release=release: _release(resource.id),
    )
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    from mobilerun.cli.base import safety

    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    denied = CliRunner().invoke(group.mailbox, ["release", "id1"], input="\n")
    assert denied.exit_code == 0, denied.output
    assert "Release 1 mailbox: id1." in denied.output
    release.assert_not_awaited()
    accepted = CliRunner().invoke(group.mailbox, ["release", "id1", "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert "✓ Mailbox id1: cancel_scheduled" in accepted.output
    release.assert_awaited_once()


def test_required_variadic_text_still_accepts_multiple_entries(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    replies = iter(["first", "second", ""])
    monkeypatch.setattr(menu, "text_prompt", lambda _: next(replies))

    @click.group(cls=menu.MenuGroup)
    def group():
        pass

    @group.command()
    @click.argument("values", nargs=-1, required=True)
    def collect(values):
        click.echo(",".join(values))

    result = CliRunner().invoke(group, ["collect"])
    assert result.exit_code == 0, result.output
    assert "first,second" in result.output
