"""Shared value types. No clients, SDK access, or resource lifecycle."""

from typing import TYPE_CHECKING

from .apps import App
from .checkout import Checkout, PaymentSnapshot
from .cloud_task import CloudCredentialReference, CloudTaskInputs
from .credentials import Credential, CredentialMetadata
from .files import WorkspaceFile
from .resource_plan import ResourcePlan
from .results import ExecutionResult, ExpectationResult, ExpectationVerdict
from .sms import SmsMessage
from .webhooks import WebhookEndpoint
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
    "ResourcePlan",
    "Credential",
    "Checkout",
    "CloudCredentialReference",
    "CloudTaskInputs",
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
]
