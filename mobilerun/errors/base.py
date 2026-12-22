"""Public error groups shared by Mobilerun subsystems."""


class MobilerunError(Exception):
    pass


class InvalidParameter(ValueError, MobilerunError):
    """An invalid argument; construct only with static names and expectations."""

    def __init__(self, parameter: str, expected: str) -> None:
        super().__init__(f"Invalid {parameter}: {expected}.")


class ConfigError(MobilerunError):
    pass


class DeviceError(MobilerunError):
    pass


class CloudError(MobilerunError):
    """A failure detected by framework cloud logic, not an SDK error."""

    def __init__(
        self,
        message: str | None = None,
        *,
        operation: str = "Cloud request",
        status: int | str | None = None,
        code: str = "request_failed",
        resource_id: str | None = None,
    ) -> None:
        self.operation = operation
        self.status = status
        self.code = code
        self.resource_id = resource_id
        hints = {
            "payment_failed": "Cloud resource payment failed.",
            "payment_required": "Payment required. Complete checkout using error.checkout.url. Then call await error.wait_until_paid().",
            "auth_failed": "Authentication response was invalid.",
            "missing_token": "Token response missing access_token.",
            "request_failed": "Cloud resource status is unknown.",
        }
        super().__init__(message or hints.get(code, "Cloud operation failed."))


class CredentialError(MobilerunError):
    pass


class AgentError(MobilerunError):
    pass
