"""Cloud API key validation."""

from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.config.settings import get_settings
from mobilerun.errors import InvalidAPIKeyError
from mobilerun.models.billing import Billing


class ApiKeys(CloudResource):
    """Validate an explicitly supplied cloud API key."""

    def __init__(self, *, api_key: str, billing: Billing | str) -> None:
        base = get_settings().MOBILERUN_CLOUD_BASE_URL.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        super().__init__(billing=billing, api_key=api_key, base_url=base)

    async def validate(self) -> None:
        """Validate access to the devices endpoint with the login timeout."""
        if not self._api_key:
            self._billing.require(Billing.NO_COMMERCE, "Validate cloud API key")
            raise InvalidAPIKeyError("Invalid API key")
        async with self._request("Validate cloud API key", Billing.NO_COMMERCE) as sdk:
            await sdk.devices.list(
                page_size=1, timeout=get_settings().MOBILERUN_CLOUD_API_TIMEOUT
            )
