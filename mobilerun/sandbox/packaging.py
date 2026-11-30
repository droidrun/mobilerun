"""Package trusted sandbox sources for the cloud runtime."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .errors import SandboxDeclarationError, SandboxPackagingError
from .helpers.declaration import parse_source, source_declaration
from .helpers.inspection import inspect_source, validate_file_output
from .helpers.source import transform
from .models import Artifact, CloudDeclaration
from .settings import RUNTIME_MODULE


@dataclass(frozen=True)
class _ScheduledArtifact(Artifact):
    # Keep evidence tied to the exact source even across dataclasses.replace().
    inspected_source: str


def verify_scheduled_artifact(artifact: Artifact) -> None:
    """Inspect a supplied schedule unless its source already passed the worker check."""
    if (
        not isinstance(artifact, _ScheduledArtifact)
        or artifact.inspected_source != artifact.source
    ):
        inspect_source(artifact.source, scheduled=True)


def read_declaration(path: Path, *, source: str | None = None) -> CloudDeclaration:
    """Read a single literal declaration without importing the user's file."""
    if source is None:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SandboxDeclarationError(f"Cannot read declaration: {path}") from exc
    return source_declaration(parse_source(source, str(path)), str(path))[0]


def package(path: Path, *, source: str | None = None) -> Artifact:
    """Build and inspect an artifact before any cloud operation."""
    if source is None:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SandboxPackagingError(f"Cannot read source: {path}") from exc
    declaration = source_declaration(parse_source(source, str(path)), str(path))[0]
    generated = transform(source, filename=str(path))
    scheduled = declaration.schedule is not None
    if declaration.files:
        document = inspect_source(
            generated,
            scheduled=scheduled,
            files=True,
            file_webhook=declaration.webhook is not None,
        )
        for field_path in declaration.files.values():
            validate_file_output(document["outputSchema"], field_path)
    else:
        document = inspect_source(generated, scheduled=scheduled)
    digest = hashlib.sha256(
        RUNTIME_MODULE.encode("utf-8") + b"\0" + generated.encode("utf-8")
    ).hexdigest()
    output = document.get("projectionSchema", document["outputSchema"])
    if scheduled:
        return _ScheduledArtifact(
            declaration,
            generated,
            digest,
            document["inputSchema"],
            output,
            inspected_source=generated,
        )
    return Artifact(
        declaration,
        generated,
        digest,
        document["inputSchema"],
        output,
    )
