"""Public error groups shared by Mobilerun subsystems."""

import re
from typing import ClassVar, Literal

CloudErrorCode = Literal[
    "request_failed",
    "webhook_registration_in_progress",
    "webhook_replay_deleted",
    "missing_token",
    "auth_failed",
    "payment_failed",
    "checkout_missing",
    "task_timeout",
    "credentials_required",
    "purchase_in_progress",
    "payment_required",
    "number_unready",
    "proxy_disconnect",
    "included_number_capacity",
    "included_mailbox_capacity",
    "unsupported_number_country",
    "device_type_unavailable",
]

_CLOUD_OPERATION_LABELS = {
    "ApiKeys.validate": "Validate cloud API key",
    "Mailboxes.create": "Create mailbox",
    "Mailboxes.list": "List mailboxes",
    "Mailboxes.retrieve": "Retrieve mailbox",
    "Mailboxes.delete": "Release mailbox",
    "Mailboxes.capacity": "Retrieve mailbox capacity",
    "Mailboxes.otp": "Retrieve mailbox OTP",
    "Mailboxes.messages": "List mailbox messages",
    "Mailboxes.resume_checkout": "Retrieve mailbox",
    "Numbers.create": "Create number",
    "Numbers.list": "List numbers",
    "Numbers.retrieve": "Retrieve number",
    "Numbers.delete": "Release number",
    "Numbers.countries": "List number countries",
    "Numbers.capacity": "Retrieve number capacity",
    "Numbers.messages": "List SMS messages",
    "Numbers.send": "Send SMS",
    "Numbers.resume_checkout": "Retrieve number",
    "Proxies.list": "List proxies",
    "Proxies.retrieve": "Retrieve proxy",
    "Proxies.cancel": "Release proxy",
    "Proxies.resume_checkout": "Retrieve proxy",
    "Proxies.buy": "Buy Connect proxy",
    "Vault.list": "List vault credentials",
    "Vault.list_package": "List vault package",
    "Vault.create_package": "Create vault package",
    "Vault.save": "Save vault credential",
    "Vault.create_field": "Create vault field",
    "Vault.update": "Update vault field",
    "Vault.delete": "Delete vault credential",
    "Vault.delete_field": "Delete vault credential",
    "Tasks.run": "Run cloud task",
    "Tasks.progress": "Stream cloud task progress",
    "Tasks.status": "Poll cloud task",
    "Tasks.stop": "Stop cloud task",
    "Tasks.trajectory": "Retrieve cloud task trajectory",
    "Tasks.screenshots": "Retrieve cloud task screenshots",
    "Workspace.upload_file": "Prepare file upload",
    "Workspace.list_files": "List files",
    "Workspace.download_file": "Download file",
    "Workspace.delete_file": "Delete file",
    "Workspace.push_file": "Download file",
    "Workspace.pull_file": "Prepare file upload",
    "Workspace.upload_app": "Prepare cloud app upload",
    "Workspace.list_apps": "List cloud apps",
    "Workspace.get_app": "Retrieve cloud app",
    "Workspace.delete_app": "Delete workspace app",
    "CloudWebhooks.register": "Register webhook",
    "CloudWebhooks.get": "Get webhook",
    "CloudWebhooks.list": "List webhooks",
    "CloudWebhooks.ping": "Ping webhook",
    "CloudWebhooks.find_by_url": "List webhooks",
    "CloudWebhooks.delete": "Delete webhook",
    "DeviceAuthorization.request_code": "Request device code",
    "DeviceAuthorization.poll_token": "Exchange device code",
    "DeviceAuthorization.fetch_session": "Retrieve authentication session",
}

# Only fixed application labels can appear in diagnostics.
_OPERATION_LABELS = frozenset(
    {
        "Bind phone number",
        "Cloud phone request",
        "Connect phone proxy",
        "Contact authentication service",
        "Create cloud phone",
        "Delete device file",
        "Disconnect phone proxy",
        "Download device file",
        "Install phone app",
        "List cloud phones",
        "List phone app installs",
        "Reboot cloud phone",
        "Rename cloud phone",
        "Retrieve credential",
        "Reset cloud phone",
        "Resume cloud phone",
        "Retrieve cloud phone",
        "Retrieve cloud phone capabilities",
        "Retrieve cloud phone location",
        "Retrieve cloud phone language",
        "Retrieve cloud phone timezone",
        "Retrieve phone number binding",
        "Retrieve phone proxy status",
        "Stop cloud phone",
        "Terminate cloud phone",
        "Unbind phone number",
        "Uninstall phone app",
        "Upload cloud app",
        "Upload device file",
        "Upload file",
        "Wait for cloud phone",
    }
    | set(_CLOUD_OPERATION_LABELS.values())
)


def _reference(value: str | None) -> str | None:
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value)
        else None
    )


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
    """Typed diagnostics are safe; legacy free-text messages are not trusted."""

    _hint: ClassVar[str] = "Check the operation parameters and retry."

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_CloudError__safe_message" and name in self.__dict__:
            raise AttributeError("Cloud error message is immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name == "_CloudError__safe_message":
            raise AttributeError("Cloud error message is immutable")
        super().__delattr__(name)

    def __str__(self) -> str:
        return self.__safe_message

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.__safe_repr!r})"

    def __init__(
        self,
        message: str | None = None,
        *,
        operation: str = "Cloud request",
        status: int | str | None = None,
        code: CloudErrorCode = "request_failed",
        request_id: str | None = None,
        detail: object = None,
        timeout: float | None = None,
        resource_id: str | None = None,
        country: object = None,
        server_reason: str | None = None,
    ) -> None:
        self.operation, self.status, self.code = operation, status, code
        self.request_id, self.detail = request_id, detail
        self.timeout, self.resource_id = timeout, resource_id
        normalized_country = (
            country.upper()
            if type(country) is str and re.fullmatch(r"[A-Za-z]{2}", country)
            else None
        )
        self.country = normalized_country
        if message is not None:
            self.__safe_message = message
            self.__safe_repr = message
            super().__init__(message)
            return
        label = (
            operation
            if type(operation) is str and operation in _OPERATION_LABELS
            else "Cloud request"
        )
        http = (
            f"HTTP {status}"
            if type(status) is int and 100 <= status <= 599
            else "transport error"
        )
        request = _reference(request_id)
        reference = f"; request id {request}" if request else ""
        # Read declared data, never invoke a subclass property or lookup hook.
        hint = CloudError._hint
        for base in type.__getattribute__(type(self), "__mro__"):
            fields = type.__getattribute__(base, "__dict__")
            if "_hint" in fields:
                if type(fields["_hint"]) is str:
                    hint = fields["_hint"]
                break
        hints = {
            "webhook_registration_in_progress": "Webhook registration is still in progress; retry with the same key.",
            "webhook_replay_deleted": "The webhook created with this key has been deleted.",
            "request_failed": hint,
            "missing_token": "Token response missing access_token; run `mobilerun account login` again.",
            "auth_failed": "Run `mobilerun account login` again.",
            "payment_failed": "Cloud resource payment failed.",
            "checkout_missing": "Cloud resource left payment state without a checkout URL.",
            "credentials_required": "No Mobilerun Cloud credentials. Run `mobilerun account login`, set MOBILERUN_API_KEY, or pass api_key= (cloud extensions: client=).",
            "purchase_in_progress": "A purchase is already in progress. Complete checkout or manage it in the dashboard. For a known phone number ID, use await CloudPhoneNumber(error.resource_id).release() to cancel it.",
            "payment_required": "Payment required. Complete checkout using error.checkout.url. Then call await error.wait_until_paid().",
            "number_unready": "Number cannot become ready; check its status in the dashboard.",
            "proxy_disconnect": "The backend could not disconnect the proxy. Check the phone state or contact support; no retry was attempted.",
            "included_number_capacity": f'No included phone numbers left for {normalized_country or "the requested country"}. Use billing_preference="included" (included first, then rent) or billing_preference="rent".',
            "included_mailbox_capacity": 'No included mailboxes left. Use billing_preference="included" (included first, then rent) or billing_preference="rent".',
            "unsupported_number_country": "The requested country is not available. Choose one from `mobilerun number countries`.",
            "device_type_unavailable": "The requested cloud phone type is unavailable.",
        }
        if code == "task_timeout":
            task = _reference(resource_id)
            duration = (
                f" within {timeout:g} seconds"
                if isinstance(timeout, (int, float)) and 0 <= timeout < float("inf")
                else ""
            )
            rendered = f"Cloud task{' ' + task if task else ''} did not finish{duration}. Check the task dashboard."
        else:
            if code not in hints:
                raise TypeError("Unknown cloud error code")
            rendered = f"{label} failed ({http}{reference}). {hints[code]}"
        self.__safe_repr = rendered
        self.server_reason = server_reason if status in (400, 422) else None
        if self.server_reason:
            rendered = f"{label} failed ({http}{reference}): {self.server_reason}"
        self.__safe_message = rendered
        super().__init__(rendered)


class CredentialError(MobilerunError):
    pass


class OperatorError(MobilerunError):
    pass


class AgentError(MobilerunError):
    pass
