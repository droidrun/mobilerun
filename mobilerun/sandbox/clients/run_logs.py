"""Sandbox run logs transport."""

import httpx
from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.cloud.errors import CloudErrorMapper
from mobilerun.clients.cloud.signed_http import SignedHTTP
from mobilerun.models.billing import Billing

from .helpers.transport import record_field, sdk_context, unwrap


class RunLogTransport:
    """Cloud operations for this sandbox resource."""

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def run_logs(
        run_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> str:
        """Download run logs without sending SDK credentials to the signed URL."""
        async with sdk_context(billing, client) as sdk:
            url = record_field(
                unwrap(await sdk.compute.runs.logs(run_id)), "url", "url"
            )
        try:
            async with SignedHTTP.open(
                httpx.AsyncClient(follow_redirects=True, timeout=30, trust_env=False)
            ) as downloader:
                response = await downloader.get(url)
                response.raise_for_status()
                return response.text
        except (
            httpx.HTTPError,
            httpx.InvalidURL,
            httpx.CookieConflict,
            httpx.StreamError,
            TypeError,
        ):
            # The exception and response may include the signed URL or arbitrary headers.
            raise CloudErrorMapper.from_exception(
                httpx.RequestError("Log download failed"), "Download run logs"
            ) from None
