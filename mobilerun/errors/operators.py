"""Operator, extension, and expectation errors."""

from mobilerun.errors.base import DeviceError, OperatorError
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)


class ExtensionNotSupported(DeviceError):
    """Declared device facts do not satisfy an extension."""

    value_safe = True


class ExtensionBindError(ExtensionNotSupported):
    """An extension cannot be paired with the supplied device."""


class ExtensionClosed(DeviceError):
    """The extension is shutting down or has already released its resource."""

    value_safe = True


class OperatorNotAvailable(OperatorError, NotImplementedError):
    """No operator is available to carry out an instruction."""


class OperatorNotSupported(OperatorError):
    """An operator cannot run on the selected device."""


class ExpectationFailed(DeviceError):
    def __init__(self, result: ExpectationResult) -> None:
        self.result = result
        self.condition = result.condition
        self.reason = result.reason
        super().__init__(self.reason or f"Expectation failed: {self.condition}")


class ExpectationInconclusive(DeviceError):
    def __init__(
        self, condition: str, task: ExecutionResult[ExpectationVerdict]
    ) -> None:
        self.condition = condition
        self.task = task
        super().__init__(
            "Could not determine whether the expectation holds: no structured verdict"
        )
