"""Select one or more already deployed sandbox functions."""

import asyncio
import sys
from contextlib import redirect_stdout
from typing import Any

import click

from mobilerun.cli.base import menu, render
from mobilerun.cli.base.billing import require_consent_possible
from mobilerun.cli.base.prompts import SelectChoice

from ...billing import resolve_billing


class DeploymentArgument(menu.PromptingArgument):
    """Select deployed names without the generic argument's free-text fallback."""

    def __init__(
        self, *args: Any, requires_consent: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.requires_consent = requires_consent

    def process_value(self, ctx: click.Context, value: Any) -> Any:
        if (
            not self.value_is_missing(value)
            or ctx.resilient_parsing
            or not menu.is_interactive()
        ):
            return super().process_value(ctx, value)

        batch = self.nargs == -1
        if self.requires_consent:
            # Click processes explicitly supplied options before omitted arguments.
            # Refuse before the remote lookup when billing consent cannot be asked.
            require_consent_possible(yes=ctx.params.get("yes", False))
        choices = self._choices(ctx)
        try:
            with redirect_stdout(sys.stderr):
                if not choices:
                    click.echo("No deployed sandbox functions found.")
                elif batch:
                    value = tuple(
                        menu.multi_select_prompt("Select sandbox functions", choices)
                        or ()
                    )
                else:
                    value = menu.select_prompt("Name", choices)
        except (KeyboardInterrupt, click.Abort, EOFError):
            ctx.exit(130)
        if not choices or not value:
            if choices:
                click.echo("Cancelled.", err=True)
            if batch and ctx.params.get("as_json"):
                click.echo("[]")
            ctx.exit(0)
        return super().process_value(ctx, value)

    @staticmethod
    def _choices(ctx: click.Context) -> list[SelectChoice]:
        from mobilerun.sandbox.flows import list_deployments

        mode = resolve_billing(ctx.params.get("billing"))
        records = asyncio.run(list_deployments(billing=mode))
        choices = []
        for item in records:
            name = item.get("name")
            if not isinstance(name, str) or not name:
                continue
            latest = item.get("latestVersion", {})
            version = latest.get("version", "—")
            status = render.status(latest.get("status")).plain
            function_id = item["id"]
            short_id = f"{function_id[:8]}…" if len(function_id) > 8 else function_id
            choices.append(
                SelectChoice(name, f"{name} · {short_id} · {version} · {status}")
            )
        return choices
