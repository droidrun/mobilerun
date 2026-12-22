"""Standalone extensions and their declared tools."""

from mobilerun.errors.tools import (
    ToolArgumentsError,
    ToolCompilationError,
    ToolInvocationError,
)
from mobilerun.models.tool_call import ToolCall, ToolCallInfo, ToolEvent
from mobilerun.utils.tools.dispatch import run_tool, tool_dispatch_guard, tool_hooks

from .base import Extension
from .functions import bind_atomic, function, get_function_declaration
from .helpers.compiler import compile_tools
from .tool import Tool

# isort: split
# Last on purpose: the `tool` decorator shadows the `.tool` submodule attribute.
from .functions import tool

__all__ = [
    "Extension",
    "Tool",
    "ToolArgumentsError",
    "ToolCall",
    "ToolCallInfo",
    "ToolCompilationError",
    "ToolEvent",
    "ToolInvocationError",
    "bind_atomic",
    "compile_tools",
    "function",
    "get_function_declaration",
    "run_tool",
    "tool",
    "tool_dispatch_guard",
    "tool_hooks",
]
