"""Action output, private diagnostics, logger configuration and library presentation rules."""

import ast
import logging

import pytest

from mobilerun.config.settings import VERBOSE
from mobilerun.config.user_config import LoggingConfig
from mobilerun.logs.handlers import configure_logging, resolve_log_level
from tests.support.paths import REPO_ROOT

PACKAGE = REPO_ROOT / "mobilerun"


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


def test_library_log_messages_have_no_emoji():
    violations = []
    for path in PACKAGE.rglob("*.py"):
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
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE)
        if (
            "cli" in relative.parts
            or relative.as_posix() == "utils/checkout/presentation.py"
        ):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in {
                "print",
                "sys.stdout.write",
            }:
                violations.append(f"{relative}:{node.lineno}: stdout")
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] == "webbrowser"
            ):
                violations.append(f"{relative}:{node.lineno}: webbrowser")
            if isinstance(node, ast.Import) and any(
                alias.name.split(".")[0] == "webbrowser" for alias in node.names
            ):
                violations.append(f"{relative}:{node.lineno}: webbrowser")
    assert not violations, violations
