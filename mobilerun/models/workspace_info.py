"""Identity associated with the current cloud credential."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WorkspaceInfo:
    """Owner and user IDs returned by the identity endpoint, not secret values."""

    owner_id: str
    user_id: str
    auth_method: Literal["api_key", "session"]
    api_key_id: str | None = None
