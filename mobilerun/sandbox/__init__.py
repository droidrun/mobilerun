"""Public sandbox script APIs, with optional runtime exports loaded on demand."""

from importlib import import_module
from typing import Any

__all__ = (
    "ALLOWED_FORMATS",
    "DATASET_MAX_BYTES",
    "ERROR_MESSAGE_MAX_CHARS",
    "RESERVED_ERROR_CODES",
    "RESULT_MAX_BYTES",
    "STATE_MAX_BYTES",
    "Context",
    "Dataset",
    "DatasetItemInvalidError",
    "DatasetTooLargeError",
    "EntryPointError",
    "Log",
    "NotAvailableError",
    "RunInfo",
    "ScriptError",
    "State",
    "key_field",
    "script",
    "cloud",
    "deploy",
    "Remote",
    "Run",
    "routine",
    "DeploymentReceipt",
    "Endpoint",
    "OwnershipReceipt",
    "SandboxError",
    "SandboxDeclarationError",
    "SandboxDeploymentConflict",
    "SandboxDeploymentError",
    "SandboxPackagingError",
    "SandboxRunError",
    "SandboxRunTimeout",
)


_HANDLE_EXPORTS = {
    "cloud": (".handles.cloud", "cloud"),
    "deploy": (".app", "deploy"),
    "Remote": (".handles.remote", "Remote"),
    "Run": (".handles.run", "Run"),
    "routine": (".helpers.routine", "routine"),
}


def __getattr__(name: str) -> Any:
    if name in _HANDLE_EXPORTS:
        module, attribute = _HANDLE_EXPORTS[name]
        return getattr(import_module(module, __name__), attribute)
    if name in (
        "DeploymentReceipt",
        "Endpoint",
        "OwnershipReceipt",
    ):
        return getattr(import_module(".models", __name__), name)
    if name in (
        "SandboxError",
        "SandboxDeclarationError",
        "SandboxDeploymentConflict",
        "SandboxDeploymentError",
        "SandboxPackagingError",
        "SandboxRunError",
        "SandboxRunTimeout",
    ):
        return getattr(import_module(".errors", __name__), name)
    if name in __all__:
        return getattr(import_module("._runtime", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
