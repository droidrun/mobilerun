"""Workspace file metadata."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class WorkspaceFile:
    id: str
    name: str
    mime_type: str
    size_bytes: int
    created_at: datetime
