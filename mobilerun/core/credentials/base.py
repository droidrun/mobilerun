"""Small, value-safe credential model and provider interface."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from re import fullmatch
from typing import cast

from mobilerun_core import Device, Secret
from mobilerun_core.domains import Credential as CoreCredential
from mobilerun_core.domains import DictCredentials as CoreDictCredentials
from mobilerun_core.domains import type_credential

from mobilerun.core.extensions import Extension, bind_atomic, tool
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
)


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
        # A cloud alias discovered via a package query must stay in that package.
        if qualified or vault.cloud_native:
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

    def __init__(
        self, *, device: Device | None = None, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self._target = device
        self._credentials: list[Credential] = []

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

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        """Return public (name, package) pairs already available without I/O."""
        return ((item.name, item.package) for item in self._credentials)

    def secrets(self) -> tuple[Secret, ...]:
        """Return the credential values currently held by this provider."""
        return tuple(
            value for item in self._credentials for value in item.fields.values()
        )

    async def _list_credentials(self, package: str | None = None) -> list[Credential]:
        """Read credentials internally."""
        return [
            item
            for item in self._credentials
            if package is None or item.package == package
        ]

    async def _entries(
        self, package: str | None
    ) -> list[tuple[CredentialMetadata, Credential | CoreCredential]]:
        return [
            (
                {
                    "package": item.package,
                    "name": item.name,
                    "fields": list(item.fields),
                },
                item,
            )
            for item in await self._list_credentials(package)
        ]

    async def _credential_metadata(
        self, package: str | None = None
    ) -> list[CredentialMetadata]:
        return [metadata for metadata, _ in await self._entries(package)]

    @tool
    async def list(self, package: str | None = None) -> list[CredentialMetadata]:
        """List available credential names and fields without their values."""
        return await self._credential_metadata(package)

    @tool(to_atomic=_secret_tools)
    async def type_secret(
        self,
        name: str,
        *,
        package: str | None = None,
        field: str | None = None,
        unscoped: bool = False,
    ) -> None:
        """Type a password or sole field, or select a field explicitly."""
        device = self.device
        if device is None:
            raise CredentialDeviceRequired("Pass device= when constructing the vault")
        self.check_bind(device)
        item, selected = await self._resolve(name, package, field, unscoped)
        if isinstance(item, Credential):
            # Preserve the package on the Core handle, even for name-only calls.
            local = CoreDictCredentials({item.package: {item.name: item.fields}})
            item = await anext(local.list())
        await type_credential(device, item, selected)

    async def _resolve(
        self, name: str, package: str | None, field: str | None, unscoped: bool
    ) -> tuple[Credential | CoreCredential, str]:
        """Resolve a selector for preflight or dispatch without reading cloud values."""
        if unscoped and package is not None:
            raise CredentialFieldNotFound("An unscoped credential has no package")
        try:
            matches = [
                (item, meta["fields"])
                for meta, item in await self._entries(package)
                if meta["name"] == name
                and (package is None or meta["package"] == package)
                and (not unscoped or meta["package"] is None)
                and (field is None or field in meta["fields"])
            ]
        except Exception:
            matches = None
        if matches is None:
            raise CredentialReadError("Credential lookup failed") from None
        if len(matches) != 1:
            raise CredentialFieldNotFound(
                "Credential not found or ambiguous; specify its package and field"
            )
        item, fields = matches[0]
        if field is None:
            if "password" in fields:
                field = "password"
            elif len(fields) == 1:
                field = fields[0]
            else:
                raise CredentialFieldNotFound("Specify the credential field to type")
        return item, field

    async def context(self) -> tuple[ContextItem, ...]:
        return (
            ContextItem(
                self.name,
                "credentials",
                {"credentials": cast(JSONValue, await self._credential_metadata())},
            ),
        )
