"""Click parsing for workspace-backed app and file transfers."""

import click


class SourceCommand(click.Command):
    """Treat the lone positional argument as DEVICE when an ID is supplied."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        source_flag = "--app-id" if self.name == "install" else "--file-id"
        if any(arg == source_flag or arg.startswith(source_flag + "=") for arg in args):
            takes_value = {
                source_flag,
                "--dest",
                "--device",
                "-d",
                "--config",
                "--base-url",
                "--billing",
            }
            positions: list[int] = []
            skip = False
            for index, arg in enumerate(args):
                if skip:
                    skip = False
                elif arg in takes_value:
                    skip = True
                elif not arg.startswith("-"):
                    positions.append(index)
            explicit_device = any(
                arg in {"--device", "-d"} or arg.startswith("--device=") for arg in args
            )
            if len(positions) == 1 and not explicit_device:
                index = positions[0]
                args = [*args[:index], "--device", args[index], *args[index + 1 :]]
        return super().parse_args(ctx, args)
