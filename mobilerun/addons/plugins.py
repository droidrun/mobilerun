"""Discover optional plugins without importing their implementations."""

import ast
import logging
import re
from importlib import import_module, metadata
from importlib.util import find_spec
from typing import Any

import click

from mobilerun.errors import PluginAPIVersionError
from mobilerun.version import PLUGIN_API_VERSION

logger = logging.getLogger(__name__)
_UNDECLARED = object()


class MissingPlugin(click.ClickException, ModuleNotFoundError):
    """An optional plugin is not installed."""


def installed_entries(group: str) -> list[metadata.EntryPoint]:
    """Recover healthy distributions if importlib's aggregate scan fails."""
    try:
        return list(metadata.entry_points(group=group))
    except (TypeError, ValueError, OSError):
        pass

    entries: list[metadata.EntryPoint] = []
    seen: set[str] = set()
    for dist in metadata.distributions():
        try:
            # Match importlib's sys.path precedence for duplicate installations.
            name = re.sub(r"[-_.]+", "-", dist.name).lower()
            if name in seen:
                continue
            seen.add(name)
            entries.extend(dist.entry_points.select(group=group))
        except (TypeError, ValueError, OSError) as exc:
            click.echo("Warning: skipping invalid distribution metadata.", err=True)
            logger.debug("Entry-point discovery failed: %s", type(exc).__name__)
    return entries


def discover(
    group: str, *, entries: list[metadata.EntryPoint] | None = None
) -> dict[str, metadata.EntryPoint]:
    """Return entry points in deterministic order; ignore ambiguous duplicates."""
    entries = sorted(
        installed_entries(group) if entries is None else entries,
        key=lambda ep: (ep.name, str(ep.value)),
    )
    grouped: dict[str, list[metadata.EntryPoint]] = {}
    for entry in entries:
        grouped.setdefault(entry.name, []).append(entry)
    result = {}
    for name, candidates in grouped.items():
        first_party = [
            entry
            for entry in candidates
            if distribution_name(entry).lower() == "mobilerun"
        ]
        if len(candidates) == 1:
            result[name] = candidates[0]
        elif len(first_party) == 1:
            result[name] = first_party[0]
            logger.warning("Skipping duplicate plugin %s: first-party wins", name)
        else:
            logger.warning("Skipping duplicate plugin %s", name)
    return result


def distribution_name(entry: metadata.EntryPoint) -> str:
    """Return the owning distribution name, or unknown for synthetic entries."""
    dist = getattr(entry, "dist", None)
    return dist.metadata.get("Name", "unknown") if dist else "unknown"


def load_entry(entry: metadata.EntryPoint) -> Any:
    """Check the selected add-on module's API version before resolving its export."""
    source = None
    try:
        spec = find_spec(entry.module)
        get_source = getattr(spec.loader, "get_source", None) if spec else None
        if get_source is not None:
            source = get_source(entry.module)
    except (ImportError, OSError, ValueError):
        # A sourceless loader or an already-loaded module may have no source.
        pass
    if source is None:
        declared = vars(import_module(entry.module)).get(
            "PLUGIN_API_VERSION", _UNDECLARED
        )
    else:
        declared = _UNDECLARED
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "PLUGIN_API_VERSION"
                for target in statement.targets
            ):
                value = statement.value
                declared = value.value if isinstance(value, ast.Constant) else value
    if type(declared) is int and declared == PLUGIN_API_VERSION:
        return entry.load()
    if declared is _UNDECLARED:
        detail = "missing"
    elif type(declared) is int:
        detail = str(declared)
    else:
        detail = "not an integer"
    raise PluginAPIVersionError(
        f"Plugin {entry.name!r} from {distribution_name(entry)!r} has an incompatible "
        f"PLUGIN_API_VERSION (declared {detail}; supported version: "
        f"{PLUGIN_API_VERSION})."
    )


def load(group: str, name: str) -> Any:
    """Load one plugin, reporting missing and broken installations safely."""
    entry = discover(group).get(name)
    if entry is None:
        message = f"Command '{name}' is not installed."
        if name == "agent":
            message += (
                " Install the mobilerun-agents add-on (see README: Agent add-on)."
            )
        raise MissingPlugin(message)
    try:
        return load_entry(entry)
    except PluginAPIVersionError:
        raise
    except Exception as error:
        logger.debug("Plugin %s failed to load (%s)", name, type(error).__name__)
        distribution = distribution_name(entry)
        raise click.ClickException(
            f"Plugin '{name}' from '{distribution}' failed to load; "
            f"reinstall '{distribution}'."
        ) from None
