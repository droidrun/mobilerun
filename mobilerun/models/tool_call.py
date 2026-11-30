"""Value-free metadata sent to tool dispatch guards."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolCallInfo:
    name: str
    canonical_name: str
    sensitive_parameters: frozenset[str]
