"""Billing requirements and safe labels for cloud operations."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mobilerun.models.billing import Billing


@dataclass(frozen=True)
class Operation:
    """The minimum billing mode and error labels for one operation."""

    label: str
    minimum: Billing
    rent_minimum: Billing | None = None
    invalid_operation: str | None = None


OPERATIONS: Mapping[str, Operation] = MappingProxyType(
    {
        "ApiKeys.validate": Operation("Validate cloud API key", Billing.NO_COMMERCE),
        "Mailboxes.create": Operation(
            "Create mailbox", Billing.INCLUDED, Billing.PAID, "create"
        ),
        "Mailboxes.list": Operation("List mailboxes", Billing.NO_COMMERCE),
        "Mailboxes.retrieve": Operation("Retrieve mailbox", Billing.NO_COMMERCE),
        "Mailboxes.delete": Operation("Release mailbox", Billing.NO_COMMERCE),
        "Mailboxes.capacity": Operation(
            "Retrieve mailbox capacity", Billing.NO_COMMERCE
        ),
        "Mailboxes.otp": Operation("Retrieve mailbox OTP", Billing.NO_COMMERCE),
        "Mailboxes.messages": Operation("List mailbox messages", Billing.NO_COMMERCE),
        "Numbers.create": Operation(
            "Create number", Billing.INCLUDED, Billing.PAID, "create"
        ),
        "Numbers.list": Operation("List numbers", Billing.NO_COMMERCE),
        "Numbers.retrieve": Operation("Retrieve number", Billing.NO_COMMERCE),
        "Numbers.delete": Operation("Release number", Billing.NO_COMMERCE),
        "Numbers.countries": Operation("List number countries", Billing.NO_COMMERCE),
        "Numbers.capacity": Operation("Retrieve number capacity", Billing.NO_COMMERCE),
        "Numbers.messages": Operation("List SMS messages", Billing.NO_COMMERCE),
        "Numbers.send": Operation("Send SMS", Billing.PAID),
        "Proxies.list": Operation("List proxies", Billing.NO_COMMERCE),
        "Proxies.retrieve": Operation("Retrieve proxy", Billing.NO_COMMERCE),
        "Proxies.cancel": Operation("Release proxy", Billing.NO_COMMERCE),
        "Proxies.buy": Operation(
            "Buy Connect proxy", Billing.PAID, invalid_operation="buy_proxy"
        ),
        "Vault.list": Operation("List vault credentials", Billing.NO_COMMERCE),
        "Vault.list_package": Operation("List vault package", Billing.NO_COMMERCE),
        "Vault.create_package": Operation("Create vault package", Billing.NO_COMMERCE),
        "Vault.save": Operation("Save vault credential", Billing.NO_COMMERCE),
        "Vault.create_field": Operation("Create vault field", Billing.NO_COMMERCE),
        "Vault.update": Operation("Update vault field", Billing.NO_COMMERCE),
        "Vault.delete": Operation("Delete vault credential", Billing.NO_COMMERCE),
        "Vault.delete_field": Operation("Delete vault credential", Billing.NO_COMMERCE),
        "Tasks.run": Operation("Run cloud task", Billing.PAID),
        "Tasks.progress": Operation("Stream cloud task progress", Billing.NO_COMMERCE),
        "Tasks.status": Operation("Poll cloud task", Billing.NO_COMMERCE),
        "Tasks.stop": Operation("Stop cloud task", Billing.NO_COMMERCE),
        "Tasks.trajectory": Operation(
            "Retrieve cloud task trajectory", Billing.NO_COMMERCE
        ),
        "Tasks.screenshots": Operation(
            "Retrieve cloud task screenshots", Billing.NO_COMMERCE
        ),
        "Workspace.upload_file": Operation("Prepare file upload", Billing.PAID),
        "Workspace.list_files": Operation("List files", Billing.NO_COMMERCE),
        "Workspace.download_file": Operation("Download file", Billing.NO_COMMERCE),
        "Workspace.delete_file": Operation("Delete file", Billing.NO_COMMERCE),
        "Workspace.push_file": Operation("Download file", Billing.NO_COMMERCE),
        "Workspace.pull_file": Operation("Prepare file upload", Billing.PAID),
        "Workspace.upload_app": Operation("Prepare cloud app upload", Billing.PAID),
        "Workspace.list_apps": Operation("List cloud apps", Billing.NO_COMMERCE),
        "Workspace.get_app": Operation("Retrieve cloud app", Billing.NO_COMMERCE),
        "Workspace.delete_app": Operation("Delete workspace app", Billing.NO_COMMERCE),
        # Deferred checkout callbacks and callers outside CloudResource.
        "Numbers.resume_checkout": Operation("Retrieve number", Billing.NO_COMMERCE),
        "Mailboxes.resume_checkout": Operation("Retrieve mailbox", Billing.NO_COMMERCE),
        "Proxies.resume_checkout": Operation("Retrieve proxy", Billing.NO_COMMERCE),
        "DeviceAuthorization.request_code": Operation(
            "Request device code", Billing.NO_COMMERCE
        ),
        "DeviceAuthorization.poll_token": Operation(
            "Exchange device code", Billing.NO_COMMERCE
        ),
        "DeviceAuthorization.fetch_session": Operation(
            "Retrieve authentication session", Billing.NO_COMMERCE
        ),
        "cloud_client": Operation("cloud_client", Billing.NO_COMMERCE),
        "CloudWebhooks.register": Operation("Register webhook", Billing.NO_COMMERCE),
        "CloudWebhooks.get": Operation("Get webhook", Billing.NO_COMMERCE),
        "CloudWebhooks.list": Operation("List webhooks", Billing.NO_COMMERCE),
        "CloudWebhooks.ping": Operation("Ping webhook", Billing.NO_COMMERCE),
        "CloudWebhooks.find_by_url": Operation("List webhooks", Billing.NO_COMMERCE),
        "CloudWebhooks.delete": Operation("Delete webhook", Billing.NO_COMMERCE),
        "cli.device_resume": Operation("Resume cloud phone", Billing.PAID),
        "cli.app_install": Operation("Install phone app", Billing.PAID),
        "AsyncMobilerun.create_cloud": Operation("Create cloud phone", Billing.PAID),
    }
)
