"""Result capture for an extension recording scope."""

from dataclasses import dataclass


@dataclass
class ExtensionOutcome:
    """Communicate a tool's outcome without retaining its response payload."""

    returned_false: bool = False

    def set_result(self, result: object) -> None:
        """Treat literal False as a failed tool call; never store other values."""
        self.returned_false = result is False
