"""Run tasks on a temporary cloud phone.

The phone, proxy and cloud tasks cost money. Run: python -m tests.demos.task_demo [--yes].
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun_core import AsyncMobilerun  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.billing_policy import BillingPolicy  # noqa: E402
from mobilerun.clients.cloud.client import cloud_client  # noqa: E402
from mobilerun.clients.local.login_store import LoginStore  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.operator.cloud import CloudTaskOperator  # noqa: E402
from mobilerun.core.proxy import CloudRotatingProxy  # noqa: E402
from mobilerun.models import Billing  # noqa: E402
from tests.demos.demo_billing import (  # noqa: E402
    add_billing,
    billing_value,
    check_phone_plan,
    confirmation,
)
from tests.support.demo_cli import add_mode, run_live  # noqa: E402

if TYPE_CHECKING:
    from mobilerun.models.results import ExecutionResult


class AndroidVersion(BaseModel):
    version: str


def check_temporary_phone_plan(billing: Billing, plan: str | None) -> None:
    """Validate billing before any allocation; the demo must terminate its phone."""
    check_phone_plan(billing, plan)
    if billing != Billing.PAID or plan not in (None, "minute"):
        raise ValueError(
            "A temporary phone can only be terminated with --billing paid --plan minute"
        )


async def main(
    yes: bool = False, billing: Billing | None = None, plan: str | None = None
) -> None:
    billing = billing_value(billing)
    check_temporary_phone_plan(billing, plan)
    print(f"Billing: {billing.value}; phone plan: minute")
    if not yes:
        try:
            answer = input(confirmation(billing))
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return
    BillingPolicy(billing).require(Billing.PAID, "Create cloud phone")
    print("── cloud phone demo: start ──")

    # Step 1: Reuse or buy a US proxy, then create a temporary cloud phone.
    try:
        proxy = await CloudRotatingProxy.select("US", billing=billing)
    except LookupError:
        proxy = await CloudRotatingProxy.purchase("US", billing=billing)
    try:
        async with (
            AsyncMobilerun(
                bearer=LoginStore.from_settings().resolve_api_key(),
                base_url=get_settings().MOBILERUN_CLOUD_BASE_URL,
                hitl_gate=cli_hitl_gate(yes=True),  # Already approved above.
            ) as run,
            cloud_client(billing=billing) as client,
            await run.create_cloud(
                name="cloud-phone-demo",
                plan="minute",
                keep=False,
                proxy=proxy.as_device_proxy(),
            ) as phone,
        ):
            print("phone:", phone.device_id)
            status = await phone.proxy_status()
            print("proxy connected:", status.connected)
            print("proxy country requested: US")

            # Step 2: Use the cloud task operator to open and check Settings.
            operator = CloudTaskOperator(client=client, billing=billing)
            opened: ExecutionResult[BaseModel] = await operator.do(
                phone, "Open the Settings app"
            )
            print("open task:", opened.task_id)
            check = await operator.expect(phone, "The Settings app is open")
            print("expect task:", check.task.task_id)

            # Step 3: Ask for typed output, then run a task with a timeout.
            version = await operator.do(
                phone, "Find the Android version", output=AndroidVersion
            )
            print("version task:", version.task_id)
            if version.output is None:
                raise RuntimeError("Android version task returned no output")
            print("Android version:", version.output.version)
            timed: ExecutionResult[BaseModel] = await operator.do(
                phone, "Return to the main Settings screen", timeout=120
            )
            print("timed task:", timed.task_id)

            # Step 4: Return home before automatic termination.
            await phone.key("home")
    finally:
        # The phone closes first. Closing a selected proxy preserves it.
        await proxy.close()
    print("── cloud phone demo: done ──")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mobilerun.actions").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--yes", action="store_true", help="Approve paid cloud usage")
    add_billing(parser, plan=True)
    args = parser.parse_args()
    if not args.live:
        sample = AndroidVersion.model_validate_json('{"version": "15"}')
        print(f"Offline typed result — Android version: {sample.version}")
        sys.exit(0)
    try:
        check_temporary_phone_plan(billing_value(args.billing), args.plan)
    except ValueError as exc:
        parser.error(str(exc))
    sys.exit(
        run_live(
            main(yes=args.yes, billing=billing_value(args.billing), plan=args.plan)
        )
    )
