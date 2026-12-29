"""Resolve an operator's tool selections."""

import warnings
from collections.abc import Sequence


def select_tools(
    tools: Sequence[object] | None,
    extensions: Sequence[object] | None,
    *,
    stacklevel: int,
) -> tuple[object, ...] | None:
    """Combine legacy and current selections in input order."""
    if extensions:
        warnings.warn(
            "extensions= is deprecated and will be removed in the next major version; "
            "pass the same items in tools=.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
    if tools is None and extensions is None:
        return None
    return (*(extensions or ()), *(tools or ()))
