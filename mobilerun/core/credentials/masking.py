"""Read selected Core secrets without I/O."""

from collections.abc import Sequence

from mobilerun_core import Secret
from mobilerun_core.domains import masking_secrets


def held_secrets(resources: Sequence[object]) -> tuple[Secret, ...]:
    """Take a fresh snapshot after any local edits since the last capture."""
    return tuple(secret for item in resources for secret in masking_secrets(item))
