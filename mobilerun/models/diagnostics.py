"""Results and versions for framework health diagnostics."""

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

VersionTuple: TypeAlias = tuple[int, ...]


class Status(Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class CheckResult:
    name: str
    status: Status
    message: str
    detail: str = ""
