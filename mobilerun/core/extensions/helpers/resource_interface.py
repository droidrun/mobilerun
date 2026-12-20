"""Read a core resource interface: its kind, async methods and public properties."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from mobilerun_core import Device

_SCALARS = (str, int, float, bool)


def _is_json_scalar(annotation: object) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _is_json_scalar(get_args(annotation)[0])
    if origin is Literal:
        return all(isinstance(value, _SCALARS) for value in get_args(annotation))
    if origin in (Union, UnionType):
        return all(
            arm is NoneType or _is_json_scalar(arm) for arm in get_args(annotation)
        )
    return annotation in _SCALARS


@dataclass(frozen=True)
class InterfaceMethod:
    """One async interface function: what a caller passes and what is injected."""

    description: str
    exposed: tuple[inspect.Parameter, ...]
    injected: tuple[str, ...]
    returns: Any

    @classmethod
    def of(
        cls, function: Callable[..., Any], *, timestamps: bool = False
    ) -> InterfaceMethod:
        hints = get_type_hints(
            function, localns={"Device": Device}, include_extras=True
        )
        exposed: list[inspect.Parameter] = []
        injected: list[str] = []
        for parameter in list(inspect.signature(function).parameters.values())[1:]:
            annotation = hints.get(parameter.name)
            if annotation is Device:
                injected.append(parameter.name)
            elif _is_json_scalar(annotation) or (
                timestamps and annotation == datetime | None
            ):
                exposed.append(parameter.replace(annotation=annotation))
            elif (
                parameter.kind != inspect.Parameter.VAR_KEYWORD
                and parameter.default is inspect.Parameter.empty
            ):
                raise TypeError(
                    f"{function.__qualname__}: parameter {parameter.name!r} is "
                    "neither a device nor a JSON scalar and has no default"
                )
        return cls(
            description=inspect.getdoc(function) or "",
            exposed=tuple(exposed),
            injected=tuple(injected),
            returns=hints.get("return", Any),
        )
