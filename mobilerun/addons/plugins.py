"""Discover optional plugins without importing their implementations."""

import ast
import logging
import re
import sys
from collections.abc import Iterator
from importlib import import_module, metadata
from importlib.machinery import SOURCE_SUFFIXES, PathFinder
from pathlib import Path
from typing import Any

import click

from mobilerun.errors import PluginAPIVersionError
from mobilerun.version import PLUGIN_API_VERSION

logger = logging.getLogger(__name__)
_UNDECLARED = object()
_VERSION_NAME = "PLUGIN_API_VERSION"
_BODY_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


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


def _entry_source(entry: metadata.EntryPoint) -> tuple[str | bytes, str | None] | None:
    # Resolve each dotted component without executing package initializers.
    name = entry.module
    loaded = sys.modules.get(name)
    if loaded is not None:
        origin = getattr(loaded, "__file__", None)
        spec = getattr(loaded, "__spec__", None)
    else:
        parts = name.split(".")
        search_path = sys.path
        try:
            for index in range(1, len(parts)):
                parent = ".".join(parts[:index])
                package = sys.modules.get(parent)
                if package is not None:
                    locations = getattr(package, "__path__", None)
                else:
                    try:
                        parent_spec = PathFinder.find_spec(parent, search_path)
                    except KeyError:
                        # CPython's dotted namespace spec expects a loaded
                        # parent. The leaf name finds the same directories in
                        # this explicit search path without that lookup.
                        parent_spec = PathFinder.find_spec(
                            parts[index - 1], search_path
                        )
                    locations = (
                        list(parent_spec.submodule_search_locations)
                        if parent_spec
                        and parent_spec.submodule_search_locations is not None
                        else None
                    )
                if locations is None:
                    return None
                search_path = locations
            spec = PathFinder.find_spec(name, search_path)
        except KeyError:
            # A final namespace without source needs the runtime check.
            return None
        origin = spec.origin if spec else None
    if origin and origin.endswith(tuple(SOURCE_SUFFIXES)):
        try:
            return Path(origin).read_bytes(), origin
        except OSError:
            pass
    try:
        get_source = getattr(spec.loader, "get_source", None) if spec else None
        if get_source is not None:
            source = get_source(name)
            if source is not None:
                return source, origin
    except (ImportError, OSError, ValueError):
        # A sourceless loader or an already-loaded module may have no source.
        pass
    return None


def _scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Walk one Python scope, including definition headers evaluated in it."""
    yield node
    for field, value in ast.iter_fields(node):
        if field == "body" and isinstance(node, (*_BODY_SCOPES, ast.Lambda)):
            continue
        if field == "target" and isinstance(node, ast.comprehension):
            continue  # Loop variables in a comprehension are local to it.
        for child in value if isinstance(value, list) else (value,):
            if isinstance(child, ast.AST):
                yield from _scope_nodes(child)


def _version_writes(
    scope: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> Iterator[ast.AST]:
    nodes = [node for statement in scope.body for node in _scope_nodes(statement)]
    writes_to_module = isinstance(scope, ast.Module) or any(
        isinstance(node, ast.Global) and _VERSION_NAME in node.names for node in nodes
    )
    for node in nodes:
        if isinstance(node, _BODY_SCOPES):
            yield from _version_writes(node)
        if not writes_to_module:
            continue
        match node:
            case ast.Name(id=name, ctx=(ast.Store() | ast.Del())):
                pass
            case ast.alias(name=imported, asname=alias):
                name = alias or imported.split(".", 1)[0]
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
                | ast.ExceptHandler(name=name)
                | ast.MatchAs(name=name)
                | ast.MatchStar(name=name)
            ):
                pass
            case ast.MatchMapping(rest=name):
                pass
            case _:
                continue
        if name == _VERSION_NAME:
            yield node


def load_entry(entry: metadata.EntryPoint) -> Any:
    """Check the selected add-on module's API version before resolving its export."""
    located = _entry_source(entry)
    declared = _UNDECLARED
    repeated = False
    origin_changed = False
    if located is not None:
        source, origin = located
        tree = ast.parse(source)
        repeated = len(list(_version_writes(tree))) > 1
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == _VERSION_NAME
                for target in statement.targets
            ):
                value = statement.value
                declared = value.value if isinstance(value, ast.Constant) else value
    if located is None or (
        not repeated and type(declared) is int and declared == PLUGIN_API_VERSION
    ):
        module = import_module(entry.module)
        declared = vars(module).get(_VERSION_NAME, _UNDECLARED)
        origin_changed = (
            located is not None and getattr(module, "__file__", None) != located[1]
        )
        if (
            not origin_changed
            and type(declared) is int
            and declared == PLUGIN_API_VERSION
        ):
            export: Any = module
            if entry.attr:
                for part in entry.attr.split("."):
                    export = getattr(export, part)
            return export
    if repeated:
        detail = "more than once"
    elif declared is _UNDECLARED:
        detail = "missing"
    elif origin_changed and type(declared) is int and declared == PLUGIN_API_VERSION:
        detail = f"{declared}, but the imported module origin changed after validation"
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
