"""Map framework and core health checks to human-readable doctor results."""

import asyncio

from mobilerun_core import DiagnosticResult, PortalError, PortalRelease
from mobilerun_core.local import LocalSetup

from mobilerun.clients.github import get_latest_sdk_version
from mobilerun.config.loader import ConfigLoader
from mobilerun.diagnostics.versions import parse_version_tuple
from mobilerun.errors.config import OutdatedConfigError
from mobilerun.models.diagnostics import CheckResult, Status
from mobilerun.version import __version__


async def check_sdk_version() -> CheckResult:
    """Check Mobilerun SDK version against latest GitHub release."""
    current = __version__
    latest = await asyncio.to_thread(get_latest_sdk_version)

    if latest is None:
        return CheckResult(
            "SDK Version",
            Status.WARN,
            f"{current} (could not check latest)",
            detail="GitHub API unreachable",
        )

    current_t = parse_version_tuple(current)
    latest_t = parse_version_tuple(latest)

    if current_t < latest_t:
        return CheckResult(
            "SDK Version",
            Status.WARN,
            f"{current} (latest: {latest})",
            detail="pip install --upgrade mobilerun",
        )
    else:
        return CheckResult("SDK Version", Status.PASS, f"{current} (up to date)")


async def check_config() -> CheckResult:
    """Check that the user configuration can be loaded."""
    config_path = ConfigLoader.get_user_config_path()
    exists = config_path.exists()
    try:
        ConfigLoader.load()
    except OutdatedConfigError:
        return CheckResult(
            "Config",
            Status.FAIL,
            f"{config_path} (outdated, missing _version)",
            detail="See: assets/examples/config_example.yaml in the mobilerun repo",
        )
    except Exception:
        message = (
            "failed to load config" if exists else "failed to create default config"
        )
        return CheckResult("Config", Status.FAIL, message, detail=str(config_path))
    return CheckResult(
        "Config", Status.PASS, f"{config_path}" + (" (created)" if not exists else "")
    )


async def portal_version_result(
    local: LocalSetup, result: DiagnosticResult
) -> tuple[CheckResult, bool]:
    """Render compatibility and return whether a known older install needs repair."""
    name = result.check
    installed = result.facts.get("installed")
    expected = result.facts.get("compatible")
    if not isinstance(installed, str):
        return (
            CheckResult(name, Status.WARN, "could not read version", result.detail),
            False,
        )
    current = f"v{installed}"
    if result.status == "pass" and isinstance(expected, str):
        newer = PortalRelease(installed, None).update_available(expected)
        qualifier = f"newer than {expected}, " if newer else ""
        return (
            CheckResult(
                name,
                Status.PASS,
                f"{current} ({qualifier}pinned for mobilerun {__version__})",
            ),
            False,
        )

    older = (
        isinstance(expected, str)
        and bool(result.facts.get("mapping_fetched"))
        and PortalRelease(expected, None).update_available(installed) is True
    )
    hints = [f"expected {expected}"] if older else []
    try:
        release = await local.latest_portal_release()
    except PortalError:
        release = None
    if release is not None and release.update_available(installed):
        hints.append(f"latest: {release.version}")
    if hints:
        detail = (
            ""
            if older
            else "pip install --upgrade mobilerun, then mobilerun device setup"
        )
        return (
            CheckResult(name, Status.WARN, f"{current} ({', '.join(hints)})", detail),
            older,
        )
    if release is not None and release.update_available(installed) is False:
        return CheckResult(name, Status.PASS, f"{current} (up to date)"), False
    return CheckResult(name, Status.WARN, f"{current} (could not check latest)"), False


def device_result(result: DiagnosticResult, serial: str | None) -> CheckResult:
    """Translate sanitized core facts without using ADB or HTTP directly."""
    name, status, facts, detail = (
        result.check,
        Status(result.status),
        result.facts,
        result.detail,
    )
    passed = status is Status.PASS
    if name == "ADB":
        path = facts.get("executable_path")
        detail = path if isinstance(path, str) else ""
        if passed:
            message = f"found, {facts.get('count', 0)} device(s)"
        elif facts.get("failure") == "missing_executable":
            message, detail = (
                "adb not found in PATH",
                "Install Android SDK Platform Tools",
            )
        else:
            message = "adb found but server error"
    elif name == "Device":
        state = facts.get("state")
        if passed:
            message = f"{serial} (online)"
        elif state in ("unauthorized", "offline"):
            message = f"{serial} (state: {state})"
        else:
            message = "no device connected"
    elif name == "Portal Installed":
        name = "Portal"
        message = (
            "installed"
            if passed
            else ("could not check installation" if detail else "not installed")
        )
    elif name == "Accessibility":
        message = "enabled" if passed else "not enabled"
    elif name == "Content Provider":
        message = "reachable" if passed else "invalid response"
    elif name == "TCP Mode":
        port = facts.get("forward_port")
        failure = facts.get("failure")
        detail = ""
        if passed:
            message = f"localhost:{port}" if isinstance(port, int) else "reachable"
        elif failure == "no_forward" and status is Status.WARN:
            message = "no existing port forward; use doctor --fix to configure TCP"
        elif failure == "bad_status":
            status = Status.FAIL
            http_status = facts.get("http_status")
            message = (
                f"ping returned {http_status}"
                if isinstance(http_status, int)
                else "ping returned an unexpected status"
            )
        elif failure == "unreachable":
            status = Status.FAIL
            message = "ping failed"
        else:
            message = "could not configure or reach TCP"
    elif name.startswith("State ("):
        method = "tcp" if name == "State (tcp)" else "content_provider"
        keys = facts.get("missing_keys")
        missing = (
            [key for key in keys if isinstance(key, str)]
            if isinstance(keys, (list, tuple))
            else []
        )
        if passed:
            message = f"a11y_tree, phone_state, device_context (via {method})"
        elif missing:
            message = f"missing: {', '.join(missing)}"
        else:
            message = "invalid response"
    elif name.startswith("Screenshot ("):
        size = facts.get("bytes")
        if passed:
            message = f"ok ({size / 1024:.0f} KB)" if type(size) is int else "ok"
        else:
            message = "capture failed"
    elif name == "Keyboard":
        message = (
            "available"
            if passed
            else ("could not check keyboard" if detail else "not listed")
        )
        if not passed and not detail:
            detail = "Will be set up automatically when needed"
    else:
        message = result.status
    return CheckResult(name, status, message, detail)
