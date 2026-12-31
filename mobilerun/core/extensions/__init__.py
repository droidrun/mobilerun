"""Standalone extensions and their declared tools."""

from mobilerun.errors.tools import (
    ToolArgumentsError,
    ToolCompilationError,
    ToolInvocationError,
)
from mobilerun.models.tool_call import ToolCall, ToolCallInfo, ToolEvent
from mobilerun.utils.credentials.resources import is_credential
from mobilerun.utils.tools.dispatch import run_tool, tool_dispatch_guard, tool_hooks

from .base import Extension
from .functions import bind_atomic, get_function_declaration
from .helpers.compiler import compile_tools
from .tool import Tool

# isort: split
# Bind the decorator after the `.tool` submodule and before resources uses it.
from .functions import tool
from .resources import is_resource, tool_methods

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
    "get_function_declaration",
    "is_credential",
    "is_resource",
    "run_tool",
    "tool",
    "tool_dispatch_guard",
    "tool_hooks",
    "tool_methods",
]
