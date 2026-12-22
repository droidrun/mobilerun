"""Value and callable types shared by CLI commands and prompts."""

from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import click


@dataclass(frozen=True)
class SelectChoice:
    value: str
    label: str
    hint: str | None = None


ChoicesProvider: TypeAlias = Callable[[click.Context], Sequence[SelectChoice]]
Handler: TypeAlias = Callable[..., Coroutine[Any, Any, None]]
Command: TypeAlias = Callable[..., None]
