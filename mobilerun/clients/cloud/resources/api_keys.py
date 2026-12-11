"""Cloud API key validation."""

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.config.settings import get_settings
from mobilerun.utils.validation import validate_id


class ApiKeys(CloudResource):
    """Validate an explicitly supplied cloud API key."""

    def __init__(self, *, api_key: str) -> None:
        base = get_settings().MOBILERUN_CLOUD_BASE_URL.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        super().__init__(api_key=api_key, base_url=base)

    async def validate(self) -> None:
        """Validate access to the devices endpoint with the login timeout."""
        validate_id(self._api_key, "api_key")
        async with self._request("ApiKeys.validate") as sdk:
            await sdk.devices.list(
                page_size=1, timeout=get_settings().MOBILERUN_CLOUD_API_TIMEOUT
            )
