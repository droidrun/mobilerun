"""Local store path information."""

import json
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class LocalStorePath:
    """Resolved local path and its availability and origin."""

    path: str
    exists: bool
    source: Literal["env", "default"]

    def format(self, as_json: bool) -> str:
        """Format the path for CLI output."""
        if as_json:
            return json.dumps(asdict(self))
        return f"{self.path} ({'exists' if self.exists else 'not found'})"
