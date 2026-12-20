"""Identify the foreground app offline or with an installed operator.

Live agents may send screen contents to a model and incur provider charges.
"""

import argparse
import sys
from pathlib import Path
from typing import TypeVar

from mobilerun_core import Device, LocalDevices
from mobilerun_core.domains import wait_or_stop
from mobilerun_core.testing import FakeDevice
from pydantic import BaseModel

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mobilerun import Tasks  # noqa: E402
from mobilerun.core.operator import Operator, load_operator  # noqa: E402
from mobilerun.models.results import ExecutionResult  # noqa: E402
from tests.support.demo_cli import add_mode, run_live  # noqa: E402

T = TypeVar("T", bound=BaseModel)


class ForegroundOperator(Operator):
    """A single-purpose operator that reads one observation without a model."""

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        screen = await device.observe(screenshot=False)
        return ExecutionResult(
            device=device.id,
            success=bool(screen.focused_app),
            answer=screen.focused_app or "No foreground app reported",
            steps=1,
        )


async def main(serial: str | None, operator_name: str | None) -> int:
    operator = load_operator(operator_name) if operator_name else ForegroundOperator
    device = (
        await LocalDevices().get(serial, backend="local-android-adb")
        if serial
        else FakeDevice.build()
    )
    async with device as phone:
        tasks = Tasks(device=phone, operator=operator(extensions=[]))
        started = await tasks.run(task="Which app is in the foreground?", max_steps=3)
        status = await wait_or_stop(started, timeout=60)
        print(f"{status.status}: {status.message or status.failure_code}")
        return 0 if status.succeeded else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--serial", help="Connected Android device for --live")
    parser.add_argument(
        "--operator", help="Installed operator name, e.g. agent (live only)"
    )
    args = parser.parse_args()
    if args.live and not args.serial:
        parser.error("--live requires --serial")
    if not args.live and (args.serial or args.operator):
        parser.error("--serial and --operator require --live")
    sys.exit(run_live(main(args.serial, args.operator)))
