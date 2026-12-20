"""Install Counter and count on local and cloud devices.

Cloud tasks and AI can cost money. Run: python -m tests.demos.app_demo [--yes].
"""

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from contextlib import AsyncExitStack  # noqa: E402

from mobilerun_core import (  # noqa: E402
    Device,  # noqa: E402
    LocalDevices,
    LocalSetup,
)
from mobilerun_core.domains import CloudDevices  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import (
    cloud_client,
)  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.operator.base import Operator  # noqa: E402
from mobilerun.core.operator.cloud import CloudAgentOperator  # noqa: E402
from tests.support.demo_cli import (
    UNREACHABLE,
    add_mode,
    choose_cloud,
    run_live,
)  # noqa: E402

APK = get_settings().MOBILERUN_SMOKE_APK


class CounterValue(BaseModel):
    value: int


# ════════════════════════════════════════════════════════════════════════════
# COUNTER DEMO: install and count on both devices
# ════════════════════════════════════════════════════════════════════════════


def local_operator() -> Operator:
    """Load the optional agents add-on only when running the demo."""
    from mobilerun_agents import AgentOperator

    return AgentOperator()


async def install_and_open(device: Device) -> None:
    # Core uploads the APK before installation when this is the cloud phone.
    app = await device.install_app(APK)
    await device.start_app(app.identity.app_id)
    await device.wait(2)


async def main(
    yes: bool = False, *, serial: str | None = None, cloud_device: str | None = None
) -> None:
    if not yes:
        try:
            answer = input("This demo uses paid cloud services. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return
    print("── counter demo: start ──")

    # The demo prompt (or --yes) already approved the operations below.
    async with (
        cloud_client() as client,
        AsyncExitStack() as stack,
    ):
        gate = cli_hitl_gate(yes=True)
        serial = await LocalSetup(hitl_gate=gate).select_android(serial)
        local = await stack.enter_async_context(
            await LocalDevices(hitl_gate=gate).get(serial)
        )
        cloud = await stack.enter_async_context(
            await CloudDevices(client=client, hitl_gate=gate).get(
                await choose_cloud(client, cloud_device)
            )
        )
        devices = (
            ("local", local, local_operator()),
            ("cloud", cloud, CloudAgentOperator(client=client)),
        )
        for _, device, _ in devices:
            await install_and_open(device)

        # Step 4: count to ten and print each device's typed result.
        for name, device, operator in devices:
            result = await operator.do(
                device,
                "Count to ten: tap the increment button 10 times",
                output=CounterValue,
            )
            print(name, "counter:", result.output.value if result.output else None)

        # Step 5: check the counter on both devices.

        for name, device, operator in devices:
            try:
                check = await operator.expect(device, "The counter shows 10")
            except UNREACHABLE:
                raise
            except Exception as e:
                print("expect failed:", e)
            else:
                print(name, "expect:", check.passed)

        # Step 6: return both devices to the home screen.
        for _, device, _ in devices:
            await device.key("home")
        print("── counter demo: done ──")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mobilerun.actions").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--serial", help="Local Android serial")
    parser.add_argument("--cloud-device", help="Existing cloud device ID")
    parser.add_argument("--yes", action="store_true", help="Approve paid cloud usage")
    args = parser.parse_args()
    if args.live:
        sys.exit(
            run_live(
                main(yes=args.yes, serial=args.serial, cloud_device=args.cloud_device)
            )
        )
    print("Offline counter output:", CounterValue(value=10).model_dump_json())
