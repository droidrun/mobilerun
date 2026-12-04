"""OAuth device-flow login errors."""

from mobilerun.errors.base import DeviceError


class DeviceAuthError(DeviceError):
    """An OAuth 2.0 error response from the token endpoint."""

    def __init__(self, code: str, description: str = "") -> None:
        self.code = code
        self.description = description
        super().__init__(f"{code}: {description}" if description else code)
