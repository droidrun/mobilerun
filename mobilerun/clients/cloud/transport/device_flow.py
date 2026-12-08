"""OAuth device authorization and session lookup, without the account SDK."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from mobilerun.clients.cloud.billing import operations
from mobilerun.clients.cloud.billing.policy import require
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.config.settings import get_settings
from mobilerun.errors import CloudAPIError, DeviceAuthError
from mobilerun.models.billing import Billing
from mobilerun.utils.network.quiet import quiet_transport_logs


@dataclass
class CodeResponse:
    """Values returned by the OAuth device authorization flow."""

    device_code: str = field(repr=False)
    user_code: str = field(repr=False)
    verification_uri: str
    verification_uri_complete: str = field(repr=False)
    expires_in: int
    interval: int


class DeviceAuthorization:
    """Bind an auth server and use a short-lived, unaffiliated HTTP client."""

    def __init__(self, auth_url: str, *, billing: Billing | str) -> None:
        self._url = auth_url.rstrip("/")
        self._billing = billing

    async def _request(
        self,
        method: str,
        endpoint: str,
        key: str,
        *,
        body: dict[str, str] | None = None,
        token: str | None = None,
        polling: bool = False,
    ) -> dict[str, Any] | None:
        label = operations.OPERATIONS[key].label
        headers = {"Accept": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        failure: CloudAPIError
        try:
            with quiet_transport_logs():
                async with httpx.AsyncClient() as client:
                    response = await client.request(
                        method,
                        self._url + endpoint,
                        json=body,
                        headers=headers,
                        timeout=get_settings().MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT,
                    )
            if polling and response.status_code == 400:
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                code = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(code, str) and code in {
                    "authorization_pending",
                    "slow_down",
                    "access_denied",
                    "expired_token",
                }:
                    raise DeviceAuthError(code)
            response.raise_for_status()
            payload = response.json()
            if payload is None or isinstance(payload, dict):
                return payload
            failure = CloudAPIError(operation=label, code="auth_failed")
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            failure = CloudErrorMapper.from_exception(exc, key)
        except ValueError:
            failure = CloudAPIError(operation=label, code="auth_failed")
        # Do not attach the URL, response body, or authorization headers.
        raise failure from None

    async def request_code(self, client_id: str) -> CodeResponse:
        """Request OAuth device and user codes."""
        key = "DeviceAuthorization.request_code"
        require(key, self._billing)
        data = await self._request(
            "POST",
            "/device/code",
            key,
            body={"client_id": client_id, "scope": "openid profile email"},
        )
        try:
            if data is not None:
                return CodeResponse(
                    device_code=data["device_code"],
                    user_code=data["user_code"],
                    verification_uri=data.get("verification_uri", ""),
                    verification_uri_complete=data.get("verification_uri_complete", ""),
                    expires_in=int(data.get("expires_in", 0)),
                    interval=int(data.get("interval", 5)),
                )
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        raise CloudAPIError(
            operation=operations.OPERATIONS[key].label, code="auth_failed"
        )

    async def poll_token(self, client_id: str, code: CodeResponse) -> str:
        """Poll for approval; raise on denial or expiration."""
        key = "DeviceAuthorization.poll_token"
        require(key, self._billing)
        settings = get_settings()
        interval = max(
            float(code.interval), settings.MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL
        )
        deadline = time.monotonic() + code.expires_in
        while True:
            await asyncio.sleep(interval)
            try:
                data = await self._request(
                    "POST",
                    "/device/token",
                    key,
                    polling=True,
                    body={
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                        "device_code": code.device_code,
                        "client_id": client_id,
                    },
                )
            except DeviceAuthError as exc:
                if exc.code == "slow_down":
                    interval += settings.MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP
                elif exc.code != "authorization_pending":
                    raise
            else:
                token = data.get("access_token") if data is not None else None
                if not isinstance(token, str) or not token:
                    raise CloudAPIError(
                        operation=operations.OPERATIONS[key].label, code="missing_token"
                    )
                return token
            if time.monotonic() > deadline:
                raise DeviceAuthError("expired_token", "device code expired")

    async def fetch_session(self, token: str) -> dict[str, Any] | None:
        """Retrieve the session; None means no active session."""
        key = "DeviceAuthorization.fetch_session"
        require(key, self._billing)
        return await self._request("GET", "/get-session", key, token=token)
