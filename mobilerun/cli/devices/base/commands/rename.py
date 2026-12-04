"""Click argument handling for cloud device rename."""

from typing import Any

import click


class RenameCommand(click.Command):
    def invoke(self, ctx: click.Context) -> Any:
        """With -d, bind a single positional to NAME, not DEVICE."""
        params = ctx.params
        if (
            params["device_option"]
            and params["device_arg"] is not None
            and params["name"] is None
        ):
            params["name"], params["device_arg"] = params["device_arg"], None
        return super().invoke(ctx)
