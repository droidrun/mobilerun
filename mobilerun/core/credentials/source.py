"""Device binding and capture checks for extensions that supply credentials."""

from mobilerun_core import Device, Secret

from mobilerun.core.extensions import Extension
from mobilerun.errors.operators import ExtensionBindError


class CredentialSource(Extension):
    """A device-bound source of held secrets and selectable credentials."""

    def __init__(
        self, *, device: Device | None = None, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self._target = device

    @property
    def device(self) -> Device | None:
        """The device bound to this vault for ordinary typing, if any."""
        return self._target

    def check_bind(self, device: Device, *, native: bool = True) -> None:
        """Require ordinary typing only when the vault has a typing target."""
        target = self.device
        super().check_bind(device, native=native and target is not None)
        if target is not None and target is not device:
            raise ExtensionBindError(
                f"Vault {self.name!r} is bound to a different device; use the same device handle"
            )

    def check_capture(self, device: Device, *, mask: bool) -> None:
        """Check binding before observation without requiring native input."""
        self.check_bind(device, native=False)

    def secrets(self) -> tuple[Secret, ...]:
        """Return held values for masking without I/O."""
        raise NotImplementedError

    async def _resolve(
        self, name: str, package: str | None, field: str | None, unscoped: bool
    ) -> object:
        """Resolve a selector before replay without typing it."""
        raise NotImplementedError
