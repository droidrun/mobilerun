"""Action output, private diagnostics, logger configuration and library presentation rules."""

import ast
import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ActionEvent, Device, Secret

from mobilerun.config.user_config import LoggingConfig
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.logs.actions import format_action
from mobilerun.logs.handlers import VERBOSE, configure_logging, resolve_log_level
from tests.support.devices import fake_device
from tests.support.paths import REPO_ROOT

PACKAGE = REPO_ROOT / "mobilerun"


@contextmanager
def capture_actions(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    # The CLI logger and root can both have pytest's capture handlers.
    # Route through root only and restore handlers before pytest detaches them.
    logger = logging.getLogger("mobilerun")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(logger, "handlers", [])
        patch.setattr(logger, "propagate", True)
        with caplog.at_level(logging.INFO, logger="mobilerun.actions"):
            yield


@pytest.mark.parametrize(
    ("device_id", "lines", "expected"),
    [
        pytest.param(
            "86f8d29f12345678",
            (
                'data: {"type":"progress"}',
                'data: {"step":3,"action":{"name":"click","args":{"index":10}}}',
            ),
            "86f8d29f      · task  · step 3  tap #10",
            id="skip-empty-show-device",
        ),
        pytest.param(
            "12345678abcdef00",
            (
                'data: {"type":"tool_execution", "tool_name":"click_at", "tool_args":{"x":540,"y":1200,"text":"sensitive"}}',
                'data: {"type":"unknown", "token":"sensitive"}',
                "data: not-json",
            ),
            "12345678      · task  · step 1  tap (540, 1200)",
            id="omit-payload-ignore-invalid",
        ),
    ],
)
def test_cloud_progress_reports_only_safe_actions(device_id, lines, expected, caplog):
    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def iter_lines(self):
            for line in lines:
                yield line

    client = SimpleNamespace(
        tasks=SimpleNamespace(
            run=AsyncMock(return_value=SimpleNamespace(id="task")),
            with_streaming_response=SimpleNamespace(attach=lambda *a, **kw: Stream()),
            get_status=AsyncMock(
                return_value=SimpleNamespace(
                    status="completed",
                    terminal=True,
                    succeeded=True,
                    message=None,
                    steps=1,
                )
            ),
        )
    )
    with capture_actions(caplog):
        phone = SimpleNamespace(
            id=device_id,
            device_id=device_id,
            info=lambda: SimpleNamespace(backend="cloud"),
        )
        operator = CloudAgentOperator(client=client)
        assert asyncio.run(operator.do(phone, "fake task")).success
    assert [record.message for record in caplog.records] == [expected]


def test_core_hook_uses_bound_public_argument_names() -> None:
    summaries: list[str | None] = []

    async def record(_phone: Device, event: ActionEvent) -> None:
        summaries.append(format_action(event.action.name, event.action.arguments))

    async def run() -> None:
        async with fake_device() as phone, phone.use_action_hooks(after=record):
            await phone.tap(1, 2)
            await phone.key("home")

    asyncio.run(run())
    assert summaries == ["tap (1, 2)", "button home"]


def test_core_hook_never_logs_secret_input(caplog) -> None:
    logger = logging.getLogger("mobilerun.actions")
    canary = "SECRET-INPUT-CANARY"

    async def report(_phone: Device, event: ActionEvent) -> None:
        logger.info("%s", format_action(event.action.name, event.action.arguments))

    async def run() -> None:
        async with fake_device() as phone, phone.use_action_hooks(after=report):
            await phone.type_secret(Secret(canary), clear=True)

    with capture_actions(caplog):
        asyncio.run(run())
    assert caplog.messages == ["type"]
    assert canary not in caplog.text


@pytest.mark.parametrize(
    ("name", "args", "summary"),
    [
        (
            "type_secret",
            {"secret": "SECRET-INPUT-CANARY", "x": 12, "y": 34},
            "type",
        ),
        ("tap_element", {"element": {"text": "SECRET-ELEMENT"}}, "tap element"),
        ("set_clipboard", {"value": "SECRET-CLIPBOARD"}, "set clipboard"),
        (
            "open_deep_link",
            {"deep_link": "https://example.invalid/?token=SECRET"},
            "open deep link",
        ),
        (
            "extension_call",
            {
                "name": "credentials.type_secret",
                "arguments": {"name": "SECRET-REFERENCE"},
            },
            "extension call",
        ),
        ("unknown", {"password": "SECRET-UNKNOWN"}, None),
    ],
)
def test_recorded_action_summary_does_not_render_opaque_arguments(name, args, summary):
    assert format_action(name, args) == summary


@pytest.mark.parametrize(
    ("cli", "env", "config", "debug", "expected"),
    [
        (None, None, "normal", False, "normal"),
        (None, None, "normal", True, "debug"),
        (None, "verbose", "quiet", True, "verbose"),
        ("quiet", "debug", "verbose", True, "quiet"),
    ],
)
def test_level_precedence(cli, env, config, debug, expected):
    assert (
        resolve_log_level(cli, env, LoggingConfig(level=config, debug=debug))
        == expected
    )


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("quiet", ["result"]),
        ("normal", ["goal", "step 1", "step 2", "result"]),
        ("verbose", ["goal", "step 1", "step 2", "reasoning", "result"]),
        ("debug", ["goal", "step 1", "step 2", "reasoning", "debug", "result"]),
    ],
)
def test_filtering(level, expected):
    class Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    handler = Capture()
    logger = logging.getLogger("mobilerun")
    old_handlers, old_level, old_propagate = (
        logger.handlers[:],
        logger.level,
        logger.propagate,
    )
    try:
        configure_logging(debug=False, handler=handler, level=level)
        logger.info("goal")
        logger.info("step 1")
        logger.info("step 2")
        logger.log(VERBOSE, "reasoning")
        logger.debug("debug")
        logger.warning("result")
        assert handler.messages == expected
    finally:
        logger.handlers = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def test_log_level_is_registered(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("MOBILERUN_LOG_LEVEL", "verbose")
    assert get_settings().MOBILERUN_LOG_LEVEL == "verbose"


def test_default_device_environment_setting_removed(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("MOBILERUN_DEFAULT_DEVICE", "obsolete")
    assert "default_device" not in get_settings().model_fields_set
    assert "default_device" not in type(get_settings()).model_fields


def test_library_log_messages_have_no_emoji():
    violations = []
    for path in PACKAGE.rglob("*.py"):
        if path == PACKAGE / "logs" / "actions.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, ast.Attribute
            ):
                continue
            if node.func.attr not in {
                "debug",
                "info",
                "warning",
                "error",
                "exception",
                "critical",
            }:
                continue
            if not isinstance(node.func.value, ast.Name) or node.func.value.id not in {
                "logger",
                "log",
                "logging",
            }:
                continue
            for arg in node.args[:1]:
                for part in ast.walk(arg):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        if any(
                            0x1F300 <= ord(c) <= 0x1FAFF
                            or 0x2300 <= ord(c) <= 0x23FF
                            or 0x2600 <= ord(c) <= 0x27BF
                            for c in part.value
                        ):
                            violations.append(
                                f"{path.relative_to(PACKAGE)}:{node.lineno}"
                            )
    assert not violations, violations


def test_shared_library_has_no_browser_or_stdout_presentation():
    violations = []
    for directory in ("utils", "clients", "core"):
        for path in (PACKAGE / directory).rglob("*.py"):
            # Opt-in checkout handlers are the only library presentation boundary.
            if path == PACKAGE / "utils" / "checkout" / "presentation.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = (
                        [alias.name for alias in node.names]
                        if isinstance(node, ast.Import)
                        else [node.module or ""]
                    )
                    if any(module.split(".")[0] == "webbrowser" for module in modules):
                        violations.append(
                            f"{path.relative_to(PACKAGE)}:{node.lineno}: webbrowser"
                        )
                if isinstance(node, ast.Call) and ast.unparse(node.func) in {
                    "print",
                    "sys.stdout.write",
                }:
                    violations.append(
                        f"{path.relative_to(PACKAGE)}:{node.lineno}: stdout"
                    )
    assert not violations, violations


def test_library_does_not_call_print():
    violations = []
    for path in PACKAGE.rglob("*.py"):
        # Opt-in checkout handlers deliberately print payment instructions.
        if path == PACKAGE / "utils" / "checkout" / "presentation.py":
            continue
        if "cli" in path.relative_to(PACKAGE).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                violations.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not violations, violations
