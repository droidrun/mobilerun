"""Cloud API key validation."""

from mobilerun.clients.cloud.resources.base import CloudResource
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

    async def validate(self, *, billing: Billing | str | None = None) -> None:
        """Validate access to the devices endpoint with the login timeout."""
        mode = self._authorize("ApiKeys.validate", billing)
        if not self._api_key:
            raise InvalidAPIKeyError("Invalid API key")
        async with self._request("ApiKeys.validate", mode) as sdk:
            await sdk.devices.list(
                page_size=1, timeout=get_settings().MOBILERUN_CLOUD_API_TIMEOUT
            )
