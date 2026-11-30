"""Config migration system."""

import importlib
import pkgutil
from pathlib import Path
from typing import Any, Dict, List

CURRENT_VERSION = 8


def get_migrations() -> List:
    """Discover and load all migration modules."""
    migrations = []
    migrations_dir = Path(__file__).parent

    for _, name, _ in pkgutil.iter_modules([str(migrations_dir)]):
        if name.startswith("v") and name[1:4].isdigit():
            module = importlib.import_module(f".{name}", package=__package__)
            # Discover versioned migration modules dynamically.
            if hasattr(module, "VERSION") and hasattr(module, "migrate"):
                migrations.append(module)

    return sorted(migrations, key=lambda m: m.VERSION)


def migrate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply base migrations and advance over versions without base changes."""
    version = config.get("_version", 0)

    if version >= CURRENT_VERSION:
        return config

    migrations = get_migrations()

    for migration in migrations:
        if migration.VERSION > version:
            config = migration.migrate(config)

    config["_version"] = CURRENT_VERSION

    return config
