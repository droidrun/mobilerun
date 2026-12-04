"""Install Counter and count on local and cloud devices.

Cloud tasks and AI can cost money. Run: python -m tests.demos.app_demo [--yes].
"""

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun_core import AsyncDevice, AsyncMobilerun  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.billing_policy import BillingPolicy  # noqa: E402
from mobilerun.clients.cloud.client import cloud_client  # noqa: E402
from mobilerun.clients.local.login_store import LoginStore  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.operator.base import Operator  # noqa: E402
from mobilerun.core.operator.cloud import CloudTaskOperator  # noqa: E402
from mobilerun.models import Billing  # noqa: E402
from tests.demos.demo_billing import add_billing, billing_value  # noqa: E402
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


async def install_and_open(device: AsyncDevice) -> None:
    # Core uploads the APK before installation when this is the cloud phone.
    app = await device.install_app(APK)
    await device.start_app(app.identity.app_id)
    await device.wait(2)


async def main(
    yes: bool = False,
    *,
    serial: str | None = None,
    cloud_device: str | None = None,
    billing: Billing | str | None = None,
) -> None:
    mode = BillingPolicy(billing).require_task_run()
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
    settings = get_settings()
    async with (
        AsyncMobilerun(
            bearer=LoginStore.from_settings().resolve_api_key(),
            base_url=settings.MOBILERUN_CLOUD_BASE_URL,
            hitl_gate=cli_hitl_gate(yes=True),
        ) as run,
        cloud_client(billing=mode) as client,
    ):
        serial = await run.local.select_android(serial)
        local = await run.connect(serial, backend="local-android-adb")
        cloud = await run.connect(
            await choose_cloud(run, cloud_device), backend="cloud"
        )
        devices = (
            ("local", local, local_operator()),
            ("cloud", cloud, CloudTaskOperator(client=client, billing=mode)),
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


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    add_billing(parser)
    parser.add_argument("--serial", help="Local Android serial")
    parser.add_argument("--cloud-device", help="Existing cloud device ID")
    parser.add_argument("--yes", action="store_true", help="Approve paid cloud usage")
    args = parser.parse_args(argv)
    if args.live:
        logging.basicConfig(level=logging.WARNING, format="%(message)s")
        logging.getLogger("mobilerun.actions").setLevel(logging.INFO)
        return run_live(
            main(
                yes=args.yes,
                serial=args.serial,
                cloud_device=args.cloud_device,
                billing=billing_value(args.billing),
            )
        )
    print("Offline counter output:", CounterValue(value=10).model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(cli())
