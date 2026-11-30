"""Routine declarations and shared sandbox contracts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from .errors import SandboxDeclarationError
from .helpers.declaration_values import (
    is_result_path_part,
    validate_device,
    webhook_endpoint_id,
)

JSON = dict[str, Any]
FILES_RETURN_ERROR = "files require a non-optional Pydantic BaseModel return annotation"
FILE_UPLOAD_USES = "files.upload"
FILE_MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
_FILE_FIELD_PART = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|0|[1-9][0-9]*")


class CutoverState(TypedDict):
    """Persisted cutover checkpoint shared by planning, execution and recovery."""

    stage: Literal["cutover"]
    digest: str
    device: str | None
    version: int
    before: JSON
    desired: JSON
    action_payloads: NotRequired[list[JSON]]
    old_ids: list[str]
    new_ids: list[str]
    enabled: bool
    done: list[str]
    pending: str | None
    complete: bool
    retire_ids: NotRequired[list[str]]
    webhook_unusable: NotRequired[bool]
    retarget_generation: NotRequired[int]
    warning: NotRequired[str]


@dataclass(frozen=True)
class CloudDeclaration:
    name: str
    schedule: str | None = None
    device: str | None = None
    endpoint: bool | None = None
    webhook: str | None = field(default=None, repr=False)
    files: dict[str, str] | None = None
    files_folder: str | None = None

    @property
    def has_endpoint(self) -> bool:
        """Resolve the endpoint default without overriding another trigger."""
        return self.endpoint is True or (
            self.endpoint is None and self.schedule is None
        )

    def validate(self) -> None:
        """Reject invalid or competing declaration options."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise SandboxDeclarationError("Cloud name must be a nonempty string")
        if self.schedule is not None and (
            not isinstance(self.schedule, str) or len(self.schedule.split()) != 5
        ):
            raise SandboxDeclarationError("Schedule must have exactly five cron fields")
        validate_device(self.device)
        if self.webhook is not None:
            webhook_endpoint_id(self.webhook)
            if not self.has_endpoint and self.schedule is None:
                raise SandboxDeclarationError("A webhook requires a flow trigger")
        if self.endpoint is not None and not isinstance(self.endpoint, bool):
            raise SandboxDeclarationError("Endpoint must be a boolean or None")
        if self.schedule is not None and self.endpoint is True:
            raise SandboxDeclarationError("Choose either a schedule or an endpoint")
        self._validate_files()

    def _validate_files(self) -> None:
        if self.files is not None and not isinstance(self.files, dict):
            raise SandboxDeclarationError("files must be a dict of filenames to fields")
        if not self.files:
            return
        if self.schedule is None and not self.has_endpoint:
            raise SandboxDeclarationError("files require a flow trigger")
        folder = self.files_folder
        if (
            not isinstance(folder, str)
            or not folder.removeprefix("/").strip()
            or ".." in folder
            or self._has_control_chars(folder)
            or any(part in {"", "."} for part in folder.removeprefix("/").split("/"))
            # JavaScript's schema counts the leading slash and UTF-16 code units.
            or self._utf16_length("/" + folder.removeprefix("/")) > 1024
        ):
            raise SandboxDeclarationError(
                "files_folder must be a safe folder path of at most 1024 characters including the leading slash"
            )
        seen = set()
        for filename, path in self.files.items():
            if (
                not isinstance(filename, str)
                or not 1 <= self._utf16_length(filename) <= 255
                or filename != filename.strip().strip("\ufeff")
                or "/" in filename
                or "\\" in filename
                or self._has_control_chars(filename)
            ):
                raise SandboxDeclarationError(
                    "file filename must be a safe single path segment"
                )
            if Path(filename).suffix.lower() not in FILE_MIME_TYPES:
                raise SandboxDeclarationError(
                    "unsupported file extension; use .jpg, .jpeg, or .png"
                )
            normalized = filename.casefold()
            if normalized in seen:
                raise SandboxDeclarationError(
                    "file filename collision (case-insensitive)"
                )
            seen.add(normalized)
            if not isinstance(path, str) or not all(
                _FILE_FIELD_PART.fullmatch(part) and is_result_path_part(part)
                for part in path.split(".")
            ):
                raise SandboxDeclarationError("invalid output field in files")

    @staticmethod
    def _utf16_length(value: str) -> int:
        return len(value.encode("utf-16-le", errors="surrogatepass")) // 2

    @staticmethod
    def _has_control_chars(value: str) -> bool:
        return any(unicodedata.category(char) == "Cc" for char in value)


@dataclass(frozen=True)
class Artifact:
    declaration: CloudDeclaration
    source: str
    digest: str
    input_schema: JSON
    output_schema: JSON | None


@dataclass(frozen=True)
class Endpoint:
    url: str
    trigger_id: str


@dataclass(frozen=True)
class DeploymentReceipt:
    name: str
    function_id: str
    version: int
    status: Literal["created", "pushed", "unchanged"]
    flow_id: str | None
    trigger_id: str | None
    action_ids: tuple[str, ...]
    digest: str
    endpoint: Endpoint | None
    warnings: tuple[str, ...]

    def to_dict(self) -> JSON:
        """Serialize the receipt's explicit fields."""
        return {
            "name": self.name,
            "function_id": self.function_id,
            "version": self.version,
            "status": self.status,
            "flow_id": self.flow_id,
            "trigger_id": self.trigger_id,
            "action_ids": list(self.action_ids),
            "digest": self.digest,
            "endpoint": (
                {"url": self.endpoint.url, "trigger_id": self.endpoint.trigger_id}
                if self.endpoint is not None
                else None
            ),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class OwnershipReceipt:
    origin: str
    account_id: str
    name: str
    function_id: str | None
    flow_id: str | None
    trigger_id: str | None
    action_ids: tuple[str, ...]
    digest: str | None
    stages: tuple[str, ...]

    def to_dict(self) -> JSON:
        """Serialize only the explicit ownership fields, never credentials."""
        return {
            "origin": self.origin,
            "account_id": self.account_id,
            "name": self.name,
            "function_id": self.function_id,
            "flow_id": self.flow_id,
            "trigger_id": self.trigger_id,
            "action_ids": list(self.action_ids),
            "digest": self.digest,
            "stages": list(self.stages),
        }
