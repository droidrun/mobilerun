"""Access to the configured AI client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from openai import AsyncOpenAI


class AI(Protocol):
    """AI configuration and client access. Never log or display the API key."""

    @property
    def base_url(self) -> str: ...

    @property
    def api_key(self) -> str: ...

    def openai(self) -> AsyncOpenAI: ...
