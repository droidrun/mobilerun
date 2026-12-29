"""Translate detached transport facts to framework errors."""

import re
from dataclasses import replace

import httpx
from mobilerun_core import cloud_error_facts
from mobilerun_core.domains.cloud import APIStatusError

from mobilerun.errors import (
    CloudAPIError,
    CloudAuthenticationError,
    CloudConflict,
    CloudConnectionError,
    CloudDeviceNotFound,
    CloudPermissionDenied,
    CloudRateLimited,
    CloudResourceNotFound,
    CloudServiceUnavailable,
    CloudTimeout,
    CloudValidationError,
    InvalidCloudDeviceId,
)
from mobilerun.errors.base import _CLOUD_OPERATION_LABELS, CloudErrorCode
from mobilerun.errors.cloud import (
    CloudTaskCredentialInvalid,
    CloudTaskCredentialServiceUnavailable,
    NumberNotCancellable,
)


class CloudErrorMapper:
    """Build safe errors using status and operation-specific known codes."""

    _labels = _CLOUD_OPERATION_LABELS

    @staticmethod
    def validation_reason(exc: BaseException) -> str | None:
        """Extract bounded validation diagnostics, excluding reflected inputs."""
        if not isinstance(exc, (APIStatusError, httpx.HTTPStatusError)):
            return None
        try:
            if (
                exc.response.status_code not in {400, 422}
                or len(exc.response.content) > 16384
            ):
                return None
            body = exc.body if isinstance(exc, APIStatusError) else exc.response.json()
        except (ValueError, RecursionError, httpx.ResponseNotRead):
            return None
        if not isinstance(body, dict):
            return None
        errors = body.get("errors", [])
        if not isinstance(errors, list) or len(errors) > 20:
            return None
        pieces = []
        detail = body.get("detail")
        if isinstance(detail, str) and detail:
            pieces.append(detail)
        elif isinstance(body.get("message"), str) and body["message"]:
            pieces.append(body["message"])
        for item in errors:
            if not isinstance(item, dict):
                continue
            location = item.get("location", item.get("loc"))
            if isinstance(location, list):
                location = (
                    ".".join(str(part) for part in location)
                    if all(type(part) in (str, int) for part in location)
                    else ""
                )
            if not isinstance(location, str):
                location = ""
            message = item.get("message", item.get("msg"))
            if isinstance(message, str) and message:
                pieces.append(f"{location}: {message}" if location else message)
        result = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", "; ".join(pieces))
        result = " ".join(
            "".join(c if c.isprintable() else " " for c in result).split()
        )
        return (result if len(result) <= 300 else result[:299] + "…") or None

    _statuses: dict[int, type[CloudAPIError]] = {
        400: CloudValidationError,
        401: CloudAuthenticationError,
        403: CloudPermissionDenied,
        404: CloudResourceNotFound,
        409: CloudConflict,
        422: CloudValidationError,
        429: CloudRateLimited,
    }
    _transport: dict[str, type[CloudAPIError]] = {
        "timeout": CloudTimeout,
        "connection": CloudConnectionError,
    }
    _operations: dict[
        tuple[str, int, str], tuple[type[CloudAPIError], CloudErrorCode]
    ] = {
        ("CloudWebhooks.register", 409, "idempotency_request_in_progress"): (
            CloudConflict,
            "webhook_registration_in_progress",
        ),
        ("Tasks.run", 422, "credential_reference_invalid"): (
            CloudTaskCredentialInvalid,
            "request_failed",
        ),
        ("Tasks.run", 503, "credential_service_unavailable"): (
            CloudTaskCredentialServiceUnavailable,
            "request_failed",
        ),
        ("Numbers.delete", 409, "not_cancellable"): (
            NumberNotCancellable,
            "request_failed",
        ),
        ("Numbers.create", 409, "included_capacity_unavailable"): (
            CloudConflict,
            "included_number_capacity",
        ),
        ("Mailboxes.create", 409, "included_capacity_unavailable"): (
            CloudConflict,
            "included_mailbox_capacity",
        ),
        ("Numbers.create", 409, "purchase_in_progress"): (
            CloudConflict,
            "purchase_in_progress",
        ),
        ("Numbers.create", 422, "unsupported_country"): (
            CloudValidationError,
            "unsupported_number_country",
        ),
        ("AsyncMobilerun.create_cloud", 422, "DEVICE_TYPE_UNAVAILABLE"): (
            CloudValidationError,
            "device_type_unavailable",
        ),
    }

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        key: str | None = None,
        *,
        label: str = "Cloud request",
        device: bool = False,
    ) -> CloudAPIError:
        """Classify by operation key without retaining transport payloads or URLs."""
        if key is not None:
            label = cls._labels.get(key, label)
        facts = cloud_error_facts(exc)
        if isinstance(exc, APIStatusError) and isinstance(exc.body, dict):
            wire_code = exc.body.get("code")
            if (
                key == "CloudWebhooks.register"
                and exc.status_code == 404
                and wire_code == "not_found"
                and exc.response.headers.get("Idempotent-Replayed") == "true"
            ):
                return CloudResourceNotFound(
                    operation=label, status=404, code="webhook_replay_deleted"
                )
            # Core retains only its known codes. Keep framework codes only when
            # the operation and status match an explicit mapping.
            if (
                key is not None
                and type(wire_code) is str
                and (key, exc.status_code, wire_code) in cls._operations
            ):
                facts = replace(facts, code=wire_code)
        status = facts.status_code
        code: CloudErrorCode
        kind, code = CloudAPIError, "request_failed"
        if status is not None:
            kind = cls._statuses.get(status, CloudAPIError)
            if status >= 500:
                kind = CloudServiceUnavailable
            elif status == 404 and device:
                kind = CloudDeviceNotFound
            elif status in {400, 422} and facts.invalid_device_id:
                kind = InvalidCloudDeviceId
            if key is not None and facts.code is not None:
                known = cls._operations.get((key, status, facts.code))
                if known is not None:
                    if kind is not InvalidCloudDeviceId:
                        kind = known[0]
                    code = known[1]
        if kind is CloudAPIError:
            kind = cls._transport.get(facts.kind, CloudAPIError)
        return kind(
            operation=label,
            status=status,
            request_id=facts.request_id,
            code=code,
            # Vault writes and SMS sends can echo private request contents.
            server_reason=(
                cls.validation_reason(exc)
                if status in {400, 422}
                and kind is not CloudTaskCredentialInvalid
                and key
                not in {
                    "Vault.save",
                    "Vault.create_field",
                    "Vault.update",
                    "Numbers.send",
                }
                else None
            ),
        )
