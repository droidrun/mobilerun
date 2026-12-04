"""Small, value-safe credential model and provider interface."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from re import fullmatch
from typing import cast

from mobilerun_core import AsyncDevice, Secret

from mobilerun.core.extensions import Extension, bind_atomic, function
from mobilerun.errors import CredentialError
from mobilerun.errors.credentials import (
    CredentialDeviceRequired,
    CredentialFieldNotFound,
    CredentialReadError,
)
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.context import ContextItem, JSONValue
from mobilerun.models.credentials import (
    Credential,
    CredentialMetadata,
    CredentialPolicy,
)
from mobilerun.utils.credentials.masking import CredentialMasks
from mobilerun.utils.redaction import remember_scoped_secrets, secret_scope


def _secret_tools(
    bound: Callable[..., Awaitable[None]],
) -> Iterable[Callable[[], Awaitable[None]]]:
    vault = cast(CredentialProvider, getattr(bound, "__self__", None))

    def encode(value: str) -> str:
        return value.encode("utf-8", errors="surrogatepass").hex()

    def alias(
        name: str, package: str | None, *, qualified: bool
    ) -> Callable[[], Awaitable[None]]:
        arguments: dict[str, JSONValue] = {"name": name}
        if qualified:
            if package is None:
                arguments["unscoped"] = True
            else:
                arguments["package"] = package

        async def invoke() -> None:
            await bound(**arguments)

        if qualified:
            # The legacy `_encoded_` suffixes contain only hex digits after the prefix.
            scope = "u" if package is None else "p" + encode(package)
            suffix = f"_encoded_{scope}_n{encode(name)}"
            location = " without a package" if package is None else f" in {package!r}"
        else:
            suffix = (
                name
                if fullmatch(r"[A-Za-z0-9_]+", name)
                and not name.startswith("_encoded_")
                else "_encoded_" + encode(name)
            )
            location = ""
        invoke.__name__ = f"type_secret_{suffix}"
        invoke.__doc__ = (
            f"Type the {name!r} credential{location} into the focused field."
        )
        return bind_atomic(invoke, arguments)

    packages_by_name: dict[str, set[str | None]] = defaultdict(set)
    for name, package in vault._known_entries():
        packages_by_name[name].add(package)
    return tuple(
        alias(name, package, qualified=len(packages) > 1)
        for name, packages in sorted(packages_by_name.items())
        for package in sorted(packages, key=lambda item: (item is not None, item or ""))
    )


class CredentialProvider(Extension):
    default_name = "vault"
    requires = frozenset({"type_secret"})
    policies: tuple[CredentialPolicy, ...] = ()

    def __init__(
        self, *, device: AsyncDevice | None = None, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self._target = device
        self._credentials: list[Credential] = []

    @property
    def device(self) -> AsyncDevice | None:
        """The device bound to this vault for protected typing, if any."""
        return self._target

    def check_bind(self, device: AsyncDevice, *, native: bool = True) -> None:
        """Require protected typing only when the vault has a typing target."""
        target = self.device
        super().check_bind(device, native=native and target is not None)
        if target is not None and target is not device:
            raise ExtensionBindError(
                f"Vault {self.name!r} is bound to a different device; use the same device handle"
            )

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        """Return public (name, package) pairs already available without I/O."""
        return ((item.name, item.package) for item in self._credentials)

    def requires_approval(
        self, package: str | None, field: str, name: str | None
    ) -> bool:
        """Return whether typing may select a host-protected field."""
        return any(
            policy.requires_approval and policy.matches(package, field, name)
            for policy in self.policies
        )

    async def prepare_masks(self, masks: CredentialMasks) -> None:
        """Resolve only explicitly pre-masked fields, before the first observation."""
        for policy in self.policies:
            masks.mask_card_numbers |= policy.mask_card_numbers
            if policy.mask_from_start:
                matches = [
                    credential
                    for credential in await self._list_credentials(policy.package)
                    if credential.name == policy.name
                    and policy.field in credential.fields
                ]
                if not matches:
                    raise CredentialFieldNotFound(
                        "Credential field for masking not found"
                    )
                for credential in matches:
                    masks.register(credential.name, credential.fields[policy.field])

    async def _list_credentials(self, package: str | None = None) -> list[Credential]:
        """Read credentials internally."""
        return [
            item
            for item in self._credentials
            if package is None or item.package == package
        ]

    async def _credential_metadata(
        self, package: str | None = None
    ) -> list[CredentialMetadata]:
        return [
            {"package": item.package, "name": item.name, "fields": list(item.fields)}
            for item in await self._list_credentials(package)
        ]

    @function
    async def list(self, package: str | None = None) -> list[CredentialMetadata]:
        """List available credential names and fields without their values."""
        return await self._credential_metadata(package)

    @function(name="type_secret", to_atomic=_secret_tools)
    async def _type_secret_tool(
        self,
        name: str,
        *,
        package: str | None = None,
        field: str | None = None,
        unscoped: bool = False,
    ) -> None:
        """Type a stored credential into the focused field."""
        if unscoped:
            if package is not None:
                raise CredentialFieldNotFound("An unscoped credential has no package")
            await self._type_matching_secret(name, package, field, unscoped=True)
        else:
            await self.type_secret(name, package=package, field=field)

    async def type_secret(
        self, name: str, *, package: str | None = None, field: str | None = None
    ) -> None:
        """Type a password or sole field, or select a field explicitly."""
        await self._type_matching_secret(name, package, field)

    async def _type_matching_secret(
        self,
        name: str,
        package: str | None,
        field: str | None,
        *,
        unscoped: bool = False,
    ) -> None:
        device = self._target
        if device is None:
            raise CredentialDeviceRequired("Pass device= when constructing the vault")
        matches: list[Credential] | None
        try:
            matches = [
                item
                for item in await self._list_credentials(package)
                if item.name == name
                and (not unscoped or item.package is None)
                and (field is None or field in item.fields)
            ]
        except Exception:
            # Resolver errors may contain values before they could be registered.
            matches = None
        if matches is None:
            raise CredentialReadError("Credential lookup failed") from None
        if len(matches) != 1:
            raise CredentialFieldNotFound(
                "Credential not found or ambiguous; specify its package and field"
            )
        credential = matches[0]
        if field is None:
            if "password" in credential.fields:
                field = "password"
            elif len(credential.fields) == 1:
                field = next(iter(credential.fields))
            else:
                raise CredentialFieldNotFound("Specify the credential field to type")
        if self.requires_approval(package, field, credential.name):
            raise CredentialError("Credential input requires host approval")
        value = credential.fields[field]
        masks = CredentialMasks.current.get()
        if masks is not None:
            masks.register(credential.name, value)
        remember_scoped_secrets(value)
        with secret_scope(value):
            await device.type_secret(Secret(value))

    async def context(self) -> tuple[ContextItem, ...]:
        return (
            ContextItem(
                self.name,
                "credentials",
                {"credentials": cast(JSONValue, await self._credential_metadata())},
            ),
        )
