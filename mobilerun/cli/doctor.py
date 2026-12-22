"""CLI rendering and repair policy for core Android diagnostics."""

from collections.abc import Sequence

import click
from mobilerun_core import DiagnosticResult, LocalSetup

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import render_error
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import SelectChoice, select_prompt
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.targets import classify_target
from mobilerun.diagnostics.checks import (
    check_config,
    check_sdk_version,
    device_result,
    portal_version_result,
)
from mobilerun.diagnostics.results import CheckResult, Status
from mobilerun.version import __version__


class DoctorCommand(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args and not ctx.resilient_parsing and is_interactive():
            selected = select_prompt(
                "Doctor",
                [
                    SelectChoice("diagnose", "Diagnose"),
                    SelectChoice("fix", "Diagnose and repair"),
                ],
            )
            if selected is None:
                ctx.exit(0)
            if selected == "fix":
                args = ["--fix"]
        return super().parse_args(ctx, args)


@click.command(cls=DoctorCommand)
@click.argument("serial", metavar="[DEVICE]", required=False)
@click.option("--debug/--no-debug", default=None, help="Enable verbose debug output")
@click.option(
    "--fix", is_flag=True, help="Repair Portal installation and accessibility."
)
@run_command
async def doctor(
    local: LocalSetup,
    approve: Approve,
    serial: str | None,
    debug: bool | None,
    fix: bool,
) -> None:
    """Check system health and diagnose issues."""
    if serial is None:
        render.warn(
            "No device given: skipping device checks (use `mobilerun doctor SERIAL`)."
        )
    else:
        kind = classify_target(serial)
        if kind == "http":
            render.warn(
                "doctor: device checks for Portal HTTP targets aren't supported yet; ran local checks"
            )
            serial = None
        elif kind == "cloud":
            render.warn("doctor: device checks support Android only; ran local checks")
            serial = None
    try:
        await run_doctor(local, serial, bool(debug), fix=fix, approve=approve)
    except (click.ClickException, click.exceptions.Exit):
        raise
    except Exception as exc:
        render_error(exc, debug=bool(debug))
        raise click.exceptions.Exit(1) from exc


def _print_result(result: CheckResult, debug: bool = False) -> None:
    output = {
        Status.PASS: render.success,
        Status.WARN: render.warn,
        Status.FAIL: render.error,
    }
    output[result.status](f"{result.name}: {result.message}")
    if debug and result.detail:
        render.kv([("  Detail", result.detail)])


async def run_doctor(
    local: LocalSetup,
    device_serial: str | None = None,
    debug: bool = False,
    *,
    fix: bool = False,
    approve: Approve,
) -> None:
    """Report core diagnostics and request repairs only when explicitly asked."""
    render.kv([("Mobilerun Doctor", "system health")])
    results: list[CheckResult] = []

    def record(result: CheckResult) -> None:
        _print_result(result, debug)
        results.append(result)

    async def diagnose(
        *names: str, allow_changes: bool = False
    ) -> dict[str, DiagnosticResult]:
        if allow_changes:
            await approve("local.diagnose_android", {})
        checks = await local.diagnose_android(
            device_serial,
            client_version=__version__,
            checks=names,
            allow_changes=allow_changes,
        )
        if "ADB" not in names:
            failure = next(
                (
                    check
                    for check in checks
                    if check.check == "ADB" and check.status == "fail"
                ),
                None,
            )
            if failure is not None:
                record(device_result(failure, device_serial))
                _print_summary(results)
        return {check.check: check for check in checks}

    def record_probes(
        names: Sequence[str], diagnostics: dict[str, DiagnosticResult]
    ) -> None:
        tcp_check = diagnostics.get("TCP Mode")
        for name in names:
            check = diagnostics.get(name)
            if check is None:
                continue
            if name in ("State (tcp)", "Screenshot (tcp)") and (
                tcp_check is None or tcp_check.status != "pass"
            ):
                continue
            if name.startswith("Screenshot"):
                state = diagnostics.get(name.replace("Screenshot", "State", 1))
                if state is None or state.status != "pass":
                    continue
            record(device_result(check, device_serial))

    record(await check_sdk_version())
    record(await check_config())
    preflight = (
        await diagnose("ADB", "Device", "Portal Installed")
        if device_serial
        else await diagnose("ADB")
    )
    adb = device_result(preflight["ADB"], device_serial)
    record(adb)
    if adb.status is Status.FAIL or device_serial is None:
        _print_summary(results)
        return

    device = device_result(preflight["Device"], device_serial)
    record(device)
    if device.status is Status.FAIL:
        render.warn("Skipping device-dependent checks (no device)")
        _print_summary(results)
        return

    installed = preflight["Portal Installed"]
    if installed.facts.get("installed") is False and fix:
        _print_result(device_result(installed, device_serial), debug)
        await approve("local.setup_portal", {})
        setup = await local.setup_portal(device_serial, client_version=__version__)
        if setup.success:
            render.success(
                "Setup complete! The Mobilerun Portal is now installed and ready to use."
            )
        installed = (await diagnose("Portal Installed")).get(
            "Portal Installed", installed
        )
    record(device_result(installed, device_serial))
    if installed.status != "pass":
        _print_summary(results)
        return

    maintenance = await diagnose("Portal Version", "Accessibility")
    if version_check := maintenance.get("Portal Version"):
        version, older = await portal_version_result(local, version_check)
        if fix and older:
            _print_result(version, debug)
            render.kv([("Action", "Updating portal")])
            await approve("local.setup_portal", {})
            setup = await local.setup_portal(
                device_serial, client_version=__version__, uninstall=False
            )
            refreshed = await diagnose("Portal Version", "Accessibility")
            if new_version := refreshed.get("Portal Version"):
                version, _ = await portal_version_result(local, new_version)
            maintenance.update(refreshed)
            if setup.success and version.status is Status.PASS:
                render.success("Portal updated")
            else:
                render.warn("Update may not have resolved the version mismatch")
        record(version)
    if accessibility_check := maintenance.get("Accessibility"):
        accessibility = device_result(accessibility_check, device_serial)
        if fix and accessibility.status is Status.FAIL:
            _print_result(accessibility, debug)
            render.kv([("Action", "Enabling accessibility service")])
            await approve("local.enable_portal_accessibility", {})
            enabled = await local.enable_portal_accessibility(device_serial)
            if enabled:
                accessibility = CheckResult(
                    "Accessibility", Status.PASS, "enabled (auto-fixed)"
                )
            else:
                render.warn(
                    "Please enable Mobilerun Portal manually in Android accessibility settings"
                )
        record(accessibility)

    content = ("Content Provider", "State (content)", "Screenshot (content)")
    tcp = ("TCP Mode", "State (tcp)", "Screenshot (tcp)")
    if fix:
        record_probes(content, await diagnose(*content))
        record_probes(tcp, await diagnose(*tcp, allow_changes=True))
        record_probes(("Keyboard",), await diagnose("Keyboard"))
    else:
        names = (*content, *tcp, "Keyboard")
        record_probes(names, await diagnose(*names))
    _print_summary(results)


def _print_summary(results: list[CheckResult]) -> None:
    """Print final summary."""
    fails = [r for r in results if r.status == Status.FAIL]
    warns = [r for r in results if r.status == Status.WARN]

    if not fails and not warns:
        render.success("All checks passed.")
    else:
        if fails:
            render.error(f"{len(fails)} {'issue' if len(fails) == 1 else 'issues'}")
            for r in fails:
                render.error(f"{r.name}: {r.message}")
                if r.detail:
                    render.kv([("  Detail", r.detail)])
        if warns:
            render.warn(f"{len(warns)} {'warning' if len(warns) == 1 else 'warnings'}")
            for r in warns:
                render.warn(f"{r.name}: {r.message}")
                if r.detail:
                    render.kv([("  Detail", r.detail)])
    if fails:
        raise click.exceptions.Exit(1)
