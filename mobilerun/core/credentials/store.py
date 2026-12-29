"""YAML or JSON credentials with private, atomic writes."""

import os
import shlex
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml  # type: ignore[import-untyped, unused-ignore]
from mobilerun_core.domains import DictCredentials as CoreDictCredentials

from mobilerun.errors.credentials import (
    CredentialFormatError,
    LocalCredentialMissing,
)
from mobilerun.models.credentials import CredentialMetadata
from mobilerun.utils.credentials.private import private_credential_writer

fcntl: ModuleType | None
try:
    import fcntl as _fcntl

    fcntl = _fcntl
except ImportError:  # Advisory locks are unavailable on non-POSIX platforms.
    fcntl = None


class LocalCredentialStore:
    """Atomically replace the credential file with a new owner-only file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def credentials(self) -> CoreDictCredentials:
        """Read the private file, including flat and unscoped CLI entries."""
        return CoreDictCredentials(self._read())

    async def list(self, package: str | None = None) -> list[CredentialMetadata]:
        return [
            {
                "package": item.package_name or None,
                "name": item.info.credential_name,
                "fields": [field.field_type for field in item.info.fields],
            }
            async for item in self.credentials().list(package_name=package)
        ]

    def _read(self) -> dict[str | None, Any]:
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return {}
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            if (
                os.name != "nt"
                and stat.S_IMODE(os.fstat(stream.fileno()).st_mode) & 0o077
            ):
                raise PermissionError(
                    f"Credentials file is accessible to others. Run: chmod 600 {shlex.quote(str(self.path))}"
                )
            try:
                data = yaml.safe_load(stream) or {}
            except yaml.YAMLError:
                pass
            else:
                if not isinstance(data, dict):
                    raise CredentialFormatError(
                        "Credentials file must contain a mapping"
                    )
                return data
        raise CredentialFormatError("Invalid credentials file format") from None

    def _read_for_edit(self, package: str | None, name: str) -> dict[str | None, Any]:
        data = self._read()
        CoreDictCredentials(data)
        if package is None and isinstance(data.get(name), str):
            data.setdefault(None, {})[name] = {"password": data.pop(name)}
        return data

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = self.path.with_name(self.path.name + ".lock")
        fd = os.open(
            lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600
        )
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _write(self, data: dict[str | None, Any]) -> None:
        CoreDictCredentials(data)
        with private_credential_writer(self.path) as stream:
            yaml.safe_dump(data, stream, sort_keys=False)

    async def save(
        self, package: str | None, name: str, fields: dict[str, str]
    ) -> None:
        with self._locked():
            data = self._read_for_edit(package, name)
            entries = data.setdefault(package, {})
            if not isinstance(entries, dict):
                raise CredentialFormatError(
                    f"Package {package!r} conflicts with a flat credential of the same name."
                )
            entries.setdefault(name, {}).update(fields)
            self._write(data)

    async def update(
        self, package: str | None, name: str, field: str, value: str
    ) -> None:
        with self._locked():
            data = self._read_for_edit(package, name)
            entries = data.get(package)
            if not isinstance(entries, dict) or name not in entries:
                raise LocalCredentialMissing(package, name)
            if field not in entries[name]:
                raise LocalCredentialMissing(package, name, field)
            entries[name][field] = value
            self._write(data)

    async def delete(
        self, package: str | None, name: str, field: str | None = None
    ) -> None:
        with self._locked():
            data = self._read_for_edit(package, name)
            entries = data.get(package)
            if not isinstance(entries, dict) or name not in entries:
                raise LocalCredentialMissing(package, name)
            if field is None:
                del entries[name]
            else:
                if field not in entries[name]:
                    raise LocalCredentialMissing(package, name, field)
                del entries[name][field]
            if not entries:
                del data[package]
            self._write(data)
