"""Context for the original wire arguments of an extension call."""

from collections.abc import Mapping
from contextvars import ContextVar

tool_input_context: ContextVar[tuple[object, str, str, Mapping[str, object]] | None] = (
    ContextVar("extension_tool_input", default=None)
)
