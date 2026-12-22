"""Interactive prompts, menu navigation, and safe defaults in automation."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import mobilerun.cli.credentials as credentials
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.base.prompts import select_prompt_async
from mobilerun.models.cli import SelectChoice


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
def test_timed_cancellation_closes_real_prompt_promptly(kind, monkeypatch):
    # PromptSession otherwise substitutes a separate dumb-terminal application.
    import importlib

    prompt_module = importlib.import_module("prompt_toolkit.shortcuts.prompt")
    monkeypatch.setattr(prompt_module, "is_dumb_terminal", lambda: False)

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
            ready = asyncio.Event()
            application.before_render += lambda _: ready.set()
            task = asyncio.create_task(prompts._execute_async(prompt))
            await asyncio.wait_for(ready.wait(), timeout=1)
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
def test_async_prompt_existing_cancel_keybindings(key, expected, monkeypatch):
    original = prompts._select

    def fast_select(*args, **kwargs):
        prompt = original(*args, **kwargs)
        prompt._application.ttimeoutlen = 0.01
        prompt._application.timeoutlen = 0.01
        return prompt

    monkeypatch.setattr(prompts, "_select", fast_select)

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
def test_async_text_escape_retains_empty_cancel_result(secret, monkeypatch):
    import importlib

    prompt_module = importlib.import_module("prompt_toolkit.shortcuts.prompt")
    monkeypatch.setattr(prompt_module, "is_dumb_terminal", lambda: False)
    original = prompts._text

    def fast_text(*args, **kwargs):
        prompt = original(*args, **kwargs)
        prompt._session.app.ttimeoutlen = 0.01
        prompt._session.app.timeoutlen = 0.01
        return prompt

    monkeypatch.setattr(prompts, "_text", fast_text)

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


@pytest.mark.parametrize(
    "mode,interactive,provided,expected",
    [
        ("text", True, [], "value"),
        ("choice", True, [], "value"),
        ("integer", True, [], 42),
        ("integer", False, [], None),
        ("choice", True, ["explicit"], "explicit"),
    ],
    ids=["text", "choice", "integer", "no-tty", "explicit"],
)
def test_missing_argument_prompt_keeps_json_stdout_clean(
    monkeypatch, mode, interactive, provided, expected
):
    monkeypatch.setattr(menu, "is_interactive", lambda: interactive)
    argument_type = {
        "text": str,
        "integer": int,
        "choice": click.Choice(["value", "explicit"]),
    }[mode]

    def display_prompt(*args):
        print("prompt display")
        return "42" if mode == "integer" else "value"

    prompt = Mock(side_effect=display_prompt)
    monkeypatch.setattr(
        menu, "select_prompt" if mode == "choice" else "text_prompt", prompt
    )

    @click.group(cls=menu.MenuGroup)
    def group():
        pass

    @group.command()
    @click.option("--json", "as_json", is_flag=True)
    @click.argument("value", type=argument_type)
    def command(value, as_json):
        click.echo(json.dumps({"value": value}))

    result = CliRunner().invoke(group, ["command", *provided, "--json"])
    if expected is None:
        assert result.exit_code == 2 and "Missing argument 'VALUE'" in result.stderr
        assert not result.stdout
    else:
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {"value": expected}
    prompted = interactive and not provided
    assert prompt.call_count == int(prompted)
    assert ("prompt display" in result.stderr) == prompted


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
        choices=lambda ctx: [SelectChoice("serial-1", "Device")],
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


@pytest.mark.parametrize(
    ("default", "selection", "expected"),
    [(False, None, False), (True, "yes", True)],
    ids=["escape-refuses", "default-yes"],
)
def test_sync_confirmation_default_and_escape(
    monkeypatch, default, selection, expected
):
    seen = []

    def select(message, choices, *, default):
        seen.append((message, [choice.value for choice in choices], default))
        return selection

    monkeypatch.setattr(prompts, "select_prompt", select)
    assert prompts.confirm_prompt("Continue?", default=default) is expected
    assert seen == [("Continue?", ["yes", "no"], "yes" if default else "no")]


@pytest.mark.parametrize("tty", [True, False])
def test_confirmed_credential_delete_skips_field_selection(monkeypatch, tty):
    delete = AsyncMock()

    @asynccontextmanager
    async def owner():
        async def connect(package):
            assert package == "app"
            return SimpleNamespace(delete=delete, aclose=AsyncMock())

        yield SimpleNamespace(credentials=SimpleNamespace(connect=connect))

    monkeypatch.setattr(credentials, "AsyncMobilerun", owner)
    monkeypatch.setattr(credentials, "is_interactive", lambda: tty)
    prompt = Mock(return_value=None)
    monkeypatch.setattr(credentials, "select_prompt", prompt)
    result = CliRunner().invoke(
        credentials.credentials, ["delete", "app", "work", "--yes"]
    )
    assert result.exit_code == 0, result.output
    prompt.assert_not_called()
    delete.assert_awaited_once_with("work", None)


def test_back_returns_to_parent_and_root_says_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    selections = iter(["child", "__back__", "__back__"])
    seen: list[list[str]] = []

    def select(message: str, choices: list[SelectChoice]) -> str:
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
