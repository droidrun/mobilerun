"""Safe errors at the extension tool boundary."""

from mobilerun.errors.base import OperatorError


class ToolCompilationError(OperatorError):
    """An invalid declaration, expansion, or duplicate tool name."""


class ToolArgumentsError(OperatorError):
    """A tool was not called because its inputs failed validation."""


class ToolInvocationError(OperatorError):
    """A tool call failed or returned an invalid result; do not retry blindly."""
