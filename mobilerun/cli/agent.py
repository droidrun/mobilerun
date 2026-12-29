"""Run an installed operator with its own optional Click parameters."""

from collections.abc import Sequence
from contextlib import AsyncExitStack
from copy import copy
from typing import Any

import click
from mobilerun_core import Device
from pydantic import BaseModel, ValidationError

from mobilerun.addons import plugins
from mobilerun.addons.settings import (
    CLI_ENTRY_POINT_GROUP,
    OPERATOR_CLI_ENTRY_POINT_GROUP,
    OPERATOR_ENTRY_POINT_GROUP,
)
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.devices.base.device import device_command
from mobilerun.core.operator import (
    CloudAgentOperator,
    Operator,
    create_operator,
    load_operator,
)
from mobilerun.core.runs import recording_scope
from mobilerun.errors import PluginAPIVersionError
from mobilerun.errors.operator_plugins import OperatorPluginError
from mobilerun.models.results import ExecutionResult


class _AgentGroup(menu.MenuGroup):
    def list_commands(self, ctx: click.Context) -> list[str]:
        try:
            setup = plugins.load(CLI_ENTRY_POINT_GROUP, "agent")
            if isinstance(setup, click.Group):
                return sorted({"run", *setup.list_commands(ctx)})
        except (click.ClickException, PluginAPIVersionError):
            pass
        return ["run"]

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name == "run":
            # Each invocation gets its own parameter list, including in interactive menus.
            return copy(run)
        try:
            setup = plugins.load(CLI_ENTRY_POINT_GROUP, "agent")
        except plugins.MissingPlugin:
            return None
        if not isinstance(setup, click.Group):
            raise click.ClickException(
                "The agent CLI plugin must export a Click group."
            )
        return setup.get_command(ctx, cmd_name)


@click.group(cls=_AgentGroup)
def agent() -> None:
    """Run an installed operator. Each operator controls its own masking."""


def operator_options(name: str, adapter: Any) -> Sequence[click.Option]:
    """Check the same adapter contract for execution and plugin diagnostics."""
    options = getattr(adapter, "options", None)
    if not isinstance(options, Sequence) or not callable(
        getattr(adapter, "open", None)
    ):
        raise click.ClickException(
            f"Operator {name!r} must provide options and open()."
        )
    names = {param.name for param in run.params} | {"device", "factory", "adapter"}
    flags = {"-h", "--help"}
    for param in run.params:
        flags.update(param.opts + param.secondary_opts)
    for option in options:
        if not isinstance(option, click.Option):
            raise click.ClickException(f"Operator {name!r} must provide Click options.")
        aliases = option.opts + option.secondary_opts
        if option.name in names or flags.intersection(aliases):
            raise click.ClickException(
                f"Operator {name!r} option {option.opts[0]} conflicts with another parameter."
            )
        names.add(option.name)
        flags.update(aliases)
    return options


class _RunCommand(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Inspect raw values without running callbacks or consuming help.
        probe = click.Context(
            self, parent=ctx.parent, ignore_unknown_options=True, resilient_parsing=True
        )
        raw, _, _ = self.make_parser(probe).parse_args(args.copy())
        name = raw.get("operator_name", "agent")
        try:
            adapter = plugins.load(OPERATOR_CLI_ENTRY_POINT_GROUP, name)
        except plugins.MissingPlugin:
            matches = [
                plugins.distribution_name(entry)
                for entry in plugins.installed_entries(OPERATOR_CLI_ENTRY_POINT_GROUP)
                if entry.name == name
            ]
            if matches:
                raise click.ClickException(
                    f"Conflicting CLI adapters for operator {name!r}: {', '.join(sorted(matches))}."
                ) from None
            adapter = None
        else:
            self.params = [*self.params, *operator_options(name, adapter)]
        remaining = super().parse_args(ctx, args)
        if not ctx.resilient_parsing:
            if ctx.params["operator_name"] != name:
                raise click.UsageError("Pass --operator NAME before plugin options.")
            try:
                ctx.params["factory"] = load_operator(name)
            except OperatorPluginError as exc:
                if any(
                    entry.name == name
                    for entry in plugins.installed_entries(OPERATOR_ENTRY_POINT_GROUP)
                ):
                    raise click.ClickException(str(exc)) from None
                raise click.ClickException(
                    f"{exc} Install an operator package and use --operator NAME, "
                    "or install the mobilerun-agents add-on for the default."
                ) from None
            ctx.params["adapter"] = adapter
        return remaining


@agent.command(cls=_RunCommand)
@click.argument("goal", required=False)
@click.option(
    "--operator",
    "operator_name",
    default="agent",
    show_default=True,
    metavar="NAME",
    help="Installed operator to run.",
)
@click.option("--steps", type=click.IntRange(min=1), help="Maximum number of steps.")
@click.option("--no-record", is_flag=True, help="Do not save a recording for this run.")
@device_command
async def run(
    goal: str | None,
    operator_name: str,
    steps: int | None,
    no_record: bool,
    device: Device,
    factory: type[Operator],
    adapter: Any,
    **values: Any,
) -> None:
    """Run GOAL on a device. Each operator controls its own masking."""
    if goal is None:
        if not menu.is_interactive():
            raise click.UsageError("Missing argument 'GOAL'.")
        goal = (await prompts.text_prompt_async("goal")).strip()
        if not goal:
            raise click.exceptions.Exit(0)

    result: ExecutionResult[BaseModel] | None = None
    with recording_scope(enabled=not no_record):
        async with AsyncExitStack() as stack:
            try:
                if adapter is None:
                    selection = None if issubclass(factory, CloudAgentOperator) else ()
                    operator = create_operator(factory, selection)
                else:
                    operator = await stack.enter_async_context(adapter.open(**values))
                    if not isinstance(operator, Operator):
                        raise TypeError("open() must yield an Operator.")
            except ValidationError:
                # Even custom messages and mapping keys can contain input values.
                raise click.ClickException(
                    f"Operator {operator_name!r}: configuration validation failed."
                ) from None
            except (TypeError, ValueError) as exc:
                reason = (
                    str(exc).strip() or f"could not be built ({type(exc).__name__})"
                )
                raise click.ClickException(
                    f"Operator {operator_name!r}: {reason}"
                ) from None
            result = await operator.do(device, goal, max_steps=steps)

            fallback = "Task completed." if result.success else "Task failed."
            lines = [result.answer or fallback]
            if result.steps is not None:
                lines.append(f"Steps: {result.steps}")
            if result.trajectory_path:
                lines.append(f"Recording: {result.trajectory_path}")
            click.echo("\n".join(lines), err=not result.success)

    if result is None:
        raise click.ClickException(
            f"Operator {operator_name!r} ended without a result."
        )
    if not result.success:
        raise click.exceptions.Exit(1)
