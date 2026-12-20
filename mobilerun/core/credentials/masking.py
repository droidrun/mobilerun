"""Combine held provider values and selected Core resources without I/O."""

from collections.abc import Sequence

from mobilerun_core import Device, Secret
from mobilerun_core.domains import masking_secrets

from mobilerun.core.credentials.base import CredentialProvider
from mobilerun.core.credentials.cloud import CloudCredentials


def masking_providers(
    device: Device, inputs: Sequence[object], *, mask: bool
) -> tuple[CredentialProvider, ...]:
    """Check capture coverage before the first device read."""
    providers = tuple(item for item in inputs if isinstance(item, CredentialProvider))
    for provider in providers:
        provider.check_bind(device, native=False)
        if mask and isinstance(provider, CloudCredentials):
            raise ValueError("Screen masking cannot cover cloud vault values")
    return providers


def held_secrets(
    providers: Sequence[CredentialProvider], resources: Sequence[object]
) -> tuple[Secret, ...]:
    """Take a fresh snapshot after any local edits since the last capture."""
    legacy = tuple(secret for provider in providers for secret in provider.secrets())
    return legacy + tuple(
        secret for item in resources for secret in masking_secrets(item)
    )
