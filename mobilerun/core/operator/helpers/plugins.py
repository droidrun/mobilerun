"""Discover and validate installed operator classes without instantiating them."""

from collections.abc import Callable, Sequence
from importlib.metadata import EntryPoint
from inspect import isabstract, signature
from typing import TypeVar

from mobilerun.addons.plugins import discover, distribution_name, load_entry
from mobilerun.addons.settings import OPERATOR_ENTRY_POINT_GROUP
from mobilerun.core.operator.base import Operator
from mobilerun.errors import PluginAPIVersionError
from mobilerun.errors.operator_plugins import OperatorPluginError

T = TypeVar("T", bound=Operator)


def create_operator(
    operator: Callable[..., T], tools: Sequence[object] | None, **options: object
) -> T:
    """Build an operator with the caller's selection."""
    if "extensions" in options:
        raise TypeError("Unexpected keyword argument 'extensions'")
    return operator(tools=tools, **options)


def load_operator(name: str) -> type[Operator]:
    """Resolve one installed operator by name, importing only its entry point."""
    entries = discover(OPERATOR_ENTRY_POINT_GROUP)
    entry = entries.get(name)
    if entry is None:
        available = ", ".join(entries) or "none"
        raise OperatorPluginError(
            f"Unknown operator {name!r}. Available operators: {available}."
        )
    return load_operator_entry(entry)


def load_operator_entry(entry: EntryPoint) -> type[Operator]:
    """Validate a selected operator entry, as used by plugin diagnostics."""
    label = f"Operator plugin {entry.name!r} from {distribution_name(entry)!r}"
    try:
        operator = load_entry(entry)
    except PluginAPIVersionError:
        raise
    except Exception as error:
        raise OperatorPluginError(f"{label} failed to load.") from error

    if (
        not isinstance(operator, type)
        or not issubclass(operator, Operator)
        or operator is Operator
        or isabstract(operator)
    ):
        raise OperatorPluginError(f"{label} must export a concrete Operator subclass.")
    try:
        signature(operator).bind(tools=None)
    except (TypeError, ValueError):
        raise OperatorPluginError(
            f"{label} must be constructible with tools= alone."
        ) from None
    return operator
