"""Resolve credential values and mask native screen observations."""

import asyncio
import logging
from collections.abc import Sequence

from mobilerun_core import Credentials, Observation, Resource, Secret

from mobilerun.utils.screen.masking import mask_observation

logger = logging.getLogger(__name__)


class ScreenMasker:
    """Mask observations using known values from borrowed credential resources."""

    def __init__(self, resources: Sequence[Resource] = ()) -> None:
        self._credentials = tuple(
            resource for resource in resources if isinstance(resource, Credentials)
        )

    async def resolve(self, *, warn: bool = True) -> tuple[Secret, ...]:
        """Resolve the values currently known to the credential resources."""
        values = []
        for provider in self._credentials:
            entries = getattr(provider, "entries", None)
            if entries is not None:
                for entry in entries:
                    for field in entry.fields:
                        values.append(
                            await provider.lookup(
                                entry.credential_name,
                                field=field,
                                package_name=entry.package_name,
                            )
                        )
            else:
                if warn:
                    logger.warning(
                        "Credential field metadata is unavailable; only default fields "
                        "are masked, and other fields are not masked."
                    )
                for name in getattr(provider, "credential_names", ()):
                    values.append(await provider.lookup(name))
        return tuple(
            value if isinstance(value, Secret) else Secret(value) for value in values
        )

    async def mask(
        self, observation: Observation, secrets: tuple[Secret, ...]
    ) -> Observation:
        """Mask an observation using values from a single resolve call."""
        return await asyncio.to_thread(mask_observation, observation, secrets)
