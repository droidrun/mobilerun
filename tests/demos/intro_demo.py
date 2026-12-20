"""A simple introduction to Mobilerun devices."""

import argparse
import asyncio
import logging
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


from mobilerun_core import (  # noqa: E402
    Device,  # noqa: E402
    LocalDevices,
    LocalSetup,
)
from mobilerun_core.domains import (  # noqa: E402
    CloudDevices,  # noqa: E402
    DictCredentials,
    type_credential,
)
from mobilerun_core.domains.cloud import CloudClient  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from mobilerun import Workspace  # noqa: E402
from mobilerun.cli.base.vault_store import VaultStore  # noqa: E402
from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import (
    cloud_client,
)  # noqa: E402
from mobilerun.config.settings import get_settings  # noqa: E402
from mobilerun.core.operator.cloud import CloudAgentOperator  # noqa: E402
from mobilerun.core.proxy import select_rotating_proxy  # noqa: E402
from mobilerun.core.runs import ActionRecording  # noqa: E402
from mobilerun.macro import MacroOperator, build_macro  # noqa: E402
from mobilerun.skills import list_skills  # noqa: E402
from tests.support.demo_cli import add_mode, choose_cloud, run_live  # noqa: E402
from tests.support.devices import fake_device  # noqa: E402
from tests.support.smoke_phone import open_smoke_phone  # noqa: E402

if TYPE_CHECKING:
    from mobilerun.core.operator.base import Operator
    from mobilerun.models.results import ExecutionResult

AGENT = True  # do() and expect() use LLM time and cloud credits.
APK = get_settings().MOBILERUN_SMOKE_APK
NEW_CLOUD_DEVICE = False  # Creates a cloud phone, costs credits.
ANDROID_AVD = get_settings().MOBILERUN_ANDROID_DEVICE_TYPE


class AndroidVersion(BaseModel):
    version: str


def AgentOperator() -> "Operator":
    """Load the optional operator only when the agent demo is enabled."""
    from mobilerun_agents import AgentOperator as operator

    return operator()


async def local_basics(device: Device) -> None:
    # Take a screenshot, count apps, and go home.
    Path("local-screenshot.png").write_bytes(await device.screenshot_bytes())
    print("local apps:", len(await device.list_apps()))
    await device.key("home")


async def cloud_basics(cloud: Device) -> None:
    Path("cloud-screenshot.png").write_bytes(await cloud.screenshot_bytes())
    print("cloud apps:", len(await cloud.list_apps()))
    await cloud.key("home")


# ════════════════════════════════════════════════════════════════════════════
# MACRO DEMO: record one step, save it to a file, replay it without an LLM
# ════════════════════════════════════════════════════════════════════════════


async def macro_demo(device: Device) -> None:
    print("── macro demo: start ──")

    # Step 1: record actions while they happen on the device.
    # UI state can differ between runs, so leave these demo actions unguarded.
    async with ActionRecording(device) as recording:
        await device.start_app("com.android.settings")
        await device.wait(2)
        await device.swipe(500, 1600, 500, 500, ms=500)
        await device.wait(1)
        await device.key("back")
        recording.finish("succeeded")
    # Step 2: publish a version without replacing any previous demo macro.
    path = build_macro(recording.run_dir / "steps.jsonl", "intro-demo")

    # Step 3: return home, then replay with a one-call operator.
    await device.key("home")
    result: ExecutionResult[BaseModel] = await MacroOperator(path).do(device, "Replay")
    print("macro replay:", result.success)

    print("── macro demo: done ──")


# ════════════════════════════════════════════════════════════════════════════
# CREDENTIALS DEMO: type a local credential without exposing it to the model
# ════════════════════════════════════════════════════════════════════════════


async def credentials_demo(device: Device) -> None:
    print("── credentials demo: start ──")

    vault = DictCredentials({"demo_password": "not-a-real-secret"})
    # Open Settings and focus its search field.
    await device.start_app("com.android.settings")
    await device.wait(2)
    state = await device.observe()
    if state.focused_input is None:
        search = next(
            (
                item
                for item in state.elements or ()
                if any(
                    "search" in (value or "").lower()
                    for value in (
                        item.text,
                        item.content_description,
                        item.resource_id,
                    )
                )
            ),
            None,
        )
        if search is None:
            raise RuntimeError("Settings search entry not found")
        await device.tap_element(search)
        await device.wait(1)

    # Type directly; the value is never logged or sent to the model.
    await type_credential(device, await vault.get("/demo_password"), "password")
    await device.key("home")
    print("── credentials demo: done ──")


# ════════════════════════════════════════════════════════════════════════════
# VAULT DEMO: save, list, and delete a throwaway cloud credential
# ════════════════════════════════════════════════════════════════════════════


async def vault_demo() -> None:
    print("── vault demo: start ──")

    # Step 1: cloud tasks only accept vault credentials, not local providers.
    vault = VaultStore()
    package = "ai.mobilerun.demo"
    name = f"demo-{uuid4().hex}"
    try:
        await vault.save(package, name, {"password": "not-a-real-secret"})
        # Step 2: list names without printing values.
        print("vault names:", [item["name"] for item in await vault.list(package)])
    finally:
        # Step 3: delete the throwaway credential even if listing fails.
        await vault.delete(package, name)
    print("── vault demo: done ──")


# ════════════════════════════════════════════════════════════════════════════
# APP INSTALL DEMO: install locally and on the cloud phone
# ════════════════════════════════════════════════════════════════════════════


async def local_app_install_demo(device: Device) -> None:
    print("── local app install demo: start ──")
    # Step 1: keep the local Counter app installed for later use.
    if Path(APK).is_file():
        await device.install_app(APK, reinstall=True)
    else:
        print("Set MOBILERUN_SMOKE_APK to an existing APK to run the install demo.")
    print("── local app install demo: done ──")


async def cloud_app_install_demo(cloud: Device) -> None:
    print("── cloud app install demo: start ──")
    if Path(APK).is_file():
        # Step 1: upload or reuse the APK in the cloud app library.
        app = await Workspace().upload_app(APK)
        print(
            "app package:", app.identity.app_id, "version:", app.identity.version_name
        )
        # Step 2: install, then remove it from the cloud phone only.
        await cloud.install_app(app.identity)
        await cloud.uninstall_app(app.identity.app_id)
    else:
        print("Set MOBILERUN_SMOKE_APK to an existing APK to run the install demo.")
    print("── cloud app install demo: done ──")


# ════════════════════════════════════════════════════════════════════════════
# NEW CLOUD DEVICE DEMO: create a temporary paid cloud phone
# ════════════════════════════════════════════════════════════════════════════


async def new_cloud_device_demo(run: CloudClient) -> None:
    print("── new cloud device demo: start ──")
    if NEW_CLOUD_DEVICE:
        # Step 1: the phone is automatically terminated when the context ends.
        settings = get_settings()
        proxy = await select_rotating_proxy(settings.MOBILERUN_CLOUD_PROXY_COUNTRY)
        async with open_smoke_phone(
            run,
            name="intro-demo",
            proxy=proxy,
        ) as fresh:
            print("new cloud device:", fresh.id)
            Path("fresh-cloud-screenshot.png").write_bytes(
                await fresh.screenshot_bytes()
            )
    else:
        print("new cloud device: skip (NEW_CLOUD_DEVICE is False)")
    print("── new cloud device demo: done ──")


# ════════════════════════════════════════════════════════════════════════════
# EMULATOR DEMO: reuse or start the configured Android virtual device
# ════════════════════════════════════════════════════════════════════════════


async def emulator_demo(setup: LocalSetup) -> None:
    print("── emulator demo: start ──")
    if ANDROID_AVD:
        # Step 1: a running AVD is reused; otherwise the configured AVD starts.
        async with await setup.start_emulator(ANDROID_AVD) as emulator:
            Path("emulator-screenshot.png").write_bytes(
                await emulator.screenshot_bytes()
            )
    else:
        print("emulator: skip (set MOBILERUN_ANDROID_DEVICE_TYPE)")
    print("── emulator demo: done ──")


async def agent_demo(cloud: Device, operator: "Operator") -> None:
    # Ask the cloud agent to act, check the result, and return typed output.
    opened: ExecutionResult[BaseModel] = await operator.do(
        cloud, "Open the Battery settings"
    )
    print("do:", opened.success)
    check = await operator.expect(cloud, "The Battery settings are open")
    print("expect:", check.passed)
    result = await operator.do(cloud, "Find the Android version", output=AndroidVersion)
    if result.success and result.output:
        print("Android version:", result.output.version)
    else:
        print(f"typed output: failed ({result.answer})")


# ════════════════════════════════════════════════════════════════════════════
# MULTI-DEVICE DEMO: loop explicitly over borrowed devices and their operators
# ════════════════════════════════════════════════════════════════════════════


async def multiple_devices_demo(
    devices: tuple[tuple[Device, "Operator | None"], ...],
) -> None:
    print("── multi-device demo: start ──")
    images = []
    for device, operator in devices:
        images.append(await device.screenshot_bytes())
        await device.key("home")
        if operator is not None:
            result: ExecutionResult[BaseModel] = await operator.do(
                device, "Open the Settings app"
            )
            check = await operator.expect(device, "The Settings app is open")
            print("device do:", result.success, "expect:", check.passed)
    print("screenshots:", len(images))
    print("── multi-device demo: done ──")


def print_skills() -> None:
    print("skills:", [skill.name for skill in list_skills()])


async def local_demos(device: Device) -> None:
    await local_basics(device)
    await macro_demo(device)
    await credentials_demo(device)
    await local_app_install_demo(device)


async def cloud_demos(cloud: Device, operator: "Operator | None") -> None:
    await cloud_basics(cloud)
    if operator is not None:
        await agent_demo(cloud, operator)
    await vault_demo()
    await cloud_app_install_demo(cloud)


async def offline() -> None:
    print_skills()
    async with fake_device() as device:
        await credentials_demo(device)


async def main(*, serial: str | None = None, cloud_device: str | None = None) -> None:
    async with AsyncExitStack() as stack:
        run = await stack.enter_async_context(cloud_client())
        gate = cli_hitl_gate(yes=True)
        local = LocalDevices(hitl_gate=gate)
        setup = LocalSetup(hitl_gate=gate)
        device = await stack.enter_async_context(
            await local.get(await setup.select_android(serial))
        )
        cloud = await stack.enter_async_context(
            await CloudDevices(client=run, hitl_gate=gate).get(
                await choose_cloud(run, cloud_device)
            )
        )
        local_operator = cloud_operator = None
        if AGENT:
            sdk = run
            local_operator = AgentOperator()
            cloud_operator = CloudAgentOperator(client=sdk)
        print_skills()

        # Run both devices at once, keeping each device's demos in order.
        async with asyncio.TaskGroup() as demos:
            demos.create_task(local_demos(device))
            demos.create_task(cloud_demos(cloud, cloud_operator))

        await multiple_devices_demo(((device, local_operator), (cloud, cloud_operator)))
        await new_cloud_device_demo(run)
        await emulator_demo(setup)


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--serial", help="Local Android serial")
    parser.add_argument("--cloud-device", help="Existing cloud device ID")
    parser.add_argument("--yes", action="store_true", help="Approve paid usage")
    args = parser.parse_args(argv)
    if not args.live:
        return run_live(offline())
    if not args.yes:
        costs = "Cloud task and LLM use can cost money"
        if NEW_CLOUD_DEVICE:
            costs += "; a new cloud phone can also cost money"
        try:
            answer = input(f"{costs}. Continue? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return 0
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mobilerun.actions").setLevel(logging.INFO)
    return run_live(main(serial=args.serial, cloud_device=args.cloud_device))


if __name__ == "__main__":
    sys.exit(cli())
