"""Combine held provider values and selected Core resources without I/O."""

from collections.abc import Sequence

from mobilerun_core import Device, Secret
from mobilerun_core.domains import masking_secrets

from mobilerun.core.credentials.source import CredentialSource


def masking_providers(
    device: Device, inputs: Sequence[object], *, mask: bool
) -> tuple[CredentialSource, ...]:
    """Check capture coverage before the first device read."""
    providers = tuple(item for item in inputs if isinstance(item, CredentialSource))
    for provider in providers:
        provider.check_capture(device, mask=mask)
    return providers


def held_secrets(
    providers: Sequence[CredentialSource], resources: Sequence[object]
) -> tuple[Secret, ...]:
    """Take a fresh snapshot after any local edits since the last capture."""
    held = tuple(secret for provider in providers for secret in provider.secrets())
    return held + tuple(
        secret for item in resources for secret in masking_secrets(item)
    )
