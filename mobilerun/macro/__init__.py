"""Build versioned macros from runs and replay them with screen guards."""

from mobilerun.macro.builder import build_macro, load_macro, resolve_macro_path
from mobilerun.macro.errors import (
    MacroError,
    MacroMismatch,
    MacroMissingExtension,
    MacroPreflightError,
    MacroSecretError,
    OlderMacroError,
)
from mobilerun.macro.models import MacroStep
from mobilerun.macro.operator import MacroOperator
from mobilerun.macro.player import MacroPlayer

__all__ = [
    "MacroError",
    "MacroMissingExtension",
    "MacroMismatch",
    "MacroPreflightError",
    "MacroSecretError",
    "OlderMacroError",
    "MacroOperator",
    "MacroPlayer",
    "MacroStep",
    "build_macro",
    "load_macro",
    "resolve_macro_path",
]
