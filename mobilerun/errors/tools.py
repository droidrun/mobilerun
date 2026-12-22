"""Safe errors at the extension tool boundary."""

from mobilerun.errors.base import CloudError, MobilerunError


class ToolInvocationError(MobilerunError):
    """A tool call failed or returned an invalid result; do not retry blindly."""

    __normalized_code: str

    def __init__(self, message: str, *, code: str = "ToolInvocationError") -> None:
        super().__init__(message)
        self.code = code

    @classmethod
    def from_exception(cls, message: str, error: Exception) -> "ToolInvocationError":
        """Identify a failure without including its message or arbitrary values."""
        code: str
        if isinstance(error, ToolInvocationError) and hasattr(
            error, "_ToolInvocationError__normalized_code"
        ):
            code = error.__normalized_code
        elif isinstance(error, CloudError):
            code = error.code
        else:
            code = type(error).__name__
        result = cls(message, code=code)
        result.__normalized_code = code
        return result
