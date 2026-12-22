"""Describe local store paths for display."""

import os
from pathlib import Path
from typing import Union

from mobilerun.models.paths import LocalStorePath


def local_store_path(path: Union[str, Path], *, overridden: bool) -> LocalStorePath:
    """Describe a local store without creating it."""
    resolved = Path(os.path.abspath(Path(path).expanduser()))
    return LocalStorePath(
        str(resolved), resolved.exists(), "env" if overridden else "default"
    )
