"""Types shared by logging configuration and handlers."""

from typing import Literal, Protocol, TypeAlias

LogRecordData: TypeAlias = dict[str, str | bool | int | None]
LogLevel: TypeAlias = Literal["quiet", "normal", "verbose", "debug"]


class LoggingSettings(Protocol):
    level: LogLevel
    debug: bool
