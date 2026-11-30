"""Application metadata in the framework's workspace library."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mobilerun_core import AppIdentity


@dataclass(frozen=True)
class App:
    """Workspace library entry with a resource ID distinct from the platform ID."""

    identity: AppIdentity
    name: str
    resource_id: str
    path: Path | None = None
