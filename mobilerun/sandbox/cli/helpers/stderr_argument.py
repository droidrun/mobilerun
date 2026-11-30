"""Prompt for required CLI text without writing to stdout."""

import sys
from contextlib import redirect_stdout
from typing import Any

import click

from mobilerun.cli.base import menu


class StderrArgument(menu.PromptingArgument):
    """Keep required text prompts off stdout, including in JSON mode."""

    def process_value(self, ctx: click.Context, value: Any) -> Any:
        if (
            self.value_is_missing(value)
            and not ctx.resilient_parsing
            and menu.is_interactive()
        ):
            try:
                with redirect_stdout(sys.stderr):
                    value = menu.text_prompt(self.prompt_label).strip()
            except (KeyboardInterrupt, click.Abort, EOFError):
                ctx.exit(130)
            if not value:
                click.echo("Cancelled.", err=True)
                ctx.exit(0)
        return super().process_value(ctx, value)
