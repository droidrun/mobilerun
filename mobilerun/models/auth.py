"""Values returned by OAuth device authorization."""

from dataclasses import dataclass, field


@dataclass
class CodeResponse:
    """Values returned by the OAuth device authorization flow."""

    device_code: str = field(repr=False)
    user_code: str = field(repr=False)
    verification_uri: str
    verification_uri_complete: str = field(repr=False)
    expires_in: int
    interval: int
