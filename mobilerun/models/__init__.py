"""Shared value types. No clients, SDK access, or resource lifecycle."""

from typing import TYPE_CHECKING

from .apps import App
from .checkout import Checkout, PaymentSnapshot
from .credentials import CredentialMetadata
from .files import WorkspaceFile
from .results import ExecutionResult, ExpectationResult, ExpectationVerdict
from .sms import SmsMessage
from .webhooks import WebhookEndpoint, WebhookRegistration
from .workspace_info import WorkspaceInfo

if TYPE_CHECKING:
    from .recording import (
        Actor,
        DeviceInfo,
        Fingerprint,
        RunKind,
        RunRecord,
        RunStatus,
        RunStep,
    )


def __getattr__(name: str) -> object:
    # Recording models depend on core; other value types do not.
    if name in {
        "Actor",
        "DeviceInfo",
        "Fingerprint",
        "RunKind",
        "RunRecord",
        "RunStatus",
        "RunStep",
    }:
        from . import recording

        return getattr(recording, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "App",
    "Checkout",
    "WorkspaceFile",
    "WorkspaceInfo",
    "Actor",
    "DeviceInfo",
    "Fingerprint",
    "RunKind",
    "RunRecord",
    "RunStatus",
    "RunStep",
    "CredentialMetadata",
    "PaymentSnapshot",
    "ExecutionResult",
    "ExpectationResult",
    "ExpectationVerdict",
    "SmsMessage",
    "WebhookEndpoint",
    "WebhookRegistration",
]
