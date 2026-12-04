"""Atomic file writing for CLI commands."""

from __future__ import annotations

import errno
import os
import tempfile
from pathlib import Path

import click


def refuse_existing(path, force):
    """Fail before any network call when the destination is taken."""
    if path.exists() and not force:
        raise click.ClickException(
            f"{path} already exists; use --force to overwrite it."
        )


def write_file(path, data, *, force):
    """Publish a complete file; without `force` only if the destination is free."""
    refuse_existing(path, force)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".mobilerun-pull-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(temporary, 0o666 & ~mask)
        if force:
            os.replace(temporary, path)
        else:
            # Linking publishes the complete file only if the destination is free.
            try:
                os.link(temporary, path)
            except OSError as exc:
                if exc.errno not in {
                    errno.EPERM,
                    errno.ENOTSUP,
                    errno.EOPNOTSUPP,
                    errno.EXDEV,
                }:
                    raise
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
    except FileExistsError:  # lost the race after the pre-check
        raise click.ClickException(
            f"{path} already exists; use --force to overwrite it."
        ) from None
    except OSError as exc:
        raise click.ClickException(f"Cannot write {path}: {exc}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
