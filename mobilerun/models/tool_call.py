"""Metadata and outcomes for Framework tool dispatch."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True)
class ToolCallInfo:
    name: str
    canonical_name: str


@dataclass(frozen=True)
class ToolCall(ToolCallInfo):
    """A tool invocation and a read-only snapshot of its argument mapping."""

    arguments: Mapping[str, object] = field(repr=False)
    source: Literal["extension", "native", "local"]
    _extension: object = field(default=None, repr=False, compare=False, kw_only=True)
    _record_as: str | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    _atomic: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


@dataclass(frozen=True)
class ToolEvent:
    """The result or original exception of a tool invocation."""

    call: ToolCall
    started_at: datetime
    finished_at: datetime
    result: object = field(repr=False)
    exception: BaseException | None = field(repr=False)
