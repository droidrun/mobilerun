"""Read the identity associated with a cloud credential."""

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.models import WorkspaceInfo


class Identity(CloudResource):
    """Resolve identity through the cloud SDK."""

    async def info(self) -> WorkspaceInfo:
        """Return the calling credential's owner, user and authentication method."""
        async with self._request("Identity.info") as client:
            result = await client.identity.me()
            return WorkspaceInfo(
                owner_id=result.owner_id,
                user_id=result.user_id,
                auth_method=result.auth_method,
                api_key_id=result.api_key_id,
            )
