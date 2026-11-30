"""Safe errors at the extension tool boundary."""

from mobilerun.errors.base import OperatorError


class ToolCompilationError(OperatorError):
    """An invalid declaration, expansion, or duplicate tool name."""

    value_safe = True


class ToolArgumentsError(OperatorError):
    """A tool was not called because its inputs failed validation."""

    value_safe = True


class ToolInvocationError(OperatorError):
    """A tool call failed or returned an invalid result; do not retry blindly."""

    value_safe = True
