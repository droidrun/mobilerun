"""Webhook endpoint metadata safe to display in diagnostics."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class WebhookEndpoint:
    """Endpoint metadata; the signing secret is returned only on creation."""

    id: str
    kind: Literal["http", "integration"]
    url: str | None = field(repr=False)
    state: Literal["ACTIVE", "DISABLED", "DELETED"]
    health: Literal["healthy", "failing", "blocked"]
    event_types: tuple[str, ...]


@dataclass(frozen=True)
class WebhookRegistration:
    """One-time registration result; the endpoint never contains the secret."""

    endpoint: WebhookEndpoint
    secret: str | None = field(default=None, repr=False)
