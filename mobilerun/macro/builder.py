"""Build and read versioned macro JSONL files."""

import json
import os
import re
from collections.abc import Collection
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

from pydantic import BaseModel

from mobilerun.macro.errors import MacroError, OlderMacroError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.replay_actions import is_replay_action, validate_action
from mobilerun.macro.settings import get_macro_settings
from mobilerun.macro.utils import has_masked_arguments
from mobilerun.models import RunStep

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_VERSION = re.compile(r"v([1-9][0-9]*)\.jsonl")
_LEGACY_RENAMES = {
    "button_press": ("key", {"button": "name_or_code"}),
    "press_key_code": ("key", {"key_code": "name_or_code"}),
    "swipe": (
        "swipe",
        {
            "start_x": "x1",
            "start_y": "y1",
            "end_x": "x2",
            "end_y": "y2",
            "duration_ms": "ms",
        },
    ),
    "drag": (
        "drag",
        {
            "start_x": "x1",
            "start_y": "y1",
            "end_x": "x2",
            "end_y": "y2",
            "duration": "ms",
        },
    ),
    "wait": ("wait", {"duration": "seconds"}),
    "input_text": ("type", {"stealth": "humanize"}),
    "start_app": ("start_app", {"package": "app_id"}),
    "stop_app": ("stop_app", {"package": "app_id"}),
}
_Row = TypeVar("_Row", bound=BaseModel)
_replay_snapshot: ContextVar[tuple[Path, list[MacroStep]] | None] = ContextVar(
    "macro_replay_snapshot", default=None
)


def _named_folder(name: str) -> Path:
    if not _NAME.fullmatch(name):
        raise MacroError(
            "Invalid macro name; use letters, digits, dots, underscores or hyphens"
        )
    return Path(get_macro_settings().macro_directory).expanduser().absolute() / name


def _versions(folder: Path, *, files_only: bool) -> dict[int, Path]:
    return {
        int(match[1]): path
        for path in folder.iterdir()
        if (match := _VERSION.fullmatch(path.name))
        and (not files_only or path.is_file())
    }


def resolve_macro_path(target: str | Path) -> Path:
    """Resolve a file or the latest numeric version of a macro name or folder."""
    path = Path(target).expanduser()
    if isinstance(target, str) and _NAME.fullmatch(target) and not path.exists():
        path = _named_folder(target)
    if path.is_dir():
        try:
            versions = _versions(path, files_only=True)
        except OSError:
            raise MacroError("Could not read macro directory") from None
        if versions:
            return versions[max(versions)].absolute()
        if (path / "macro.json").is_file():
            raise OlderMacroError()
        raise MacroError("No macro versions found in the directory")
    if not path.is_file():
        raise MacroError("Macro file or directory not found")
    return path.absolute()


def _read_rows(path: Path, model: type[_Row]) -> list[_Row]:
    rows = []
    try:
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                try:
                    raw = json.loads(line)
                    if isinstance(raw, dict):
                        if "schema_version" not in raw:
                            if "macro_schema_version" in raw:
                                raise OlderMacroError()
                            _migrate_legacy_row(raw)
                        elif (
                            type(raw["schema_version"]) is not int
                            or raw["schema_version"] != 2
                        ):
                            raise OlderMacroError()
                    rows.append(model.model_validate(raw))
                except (ValueError, RecursionError, OverflowError):
                    raise MacroError(f"Invalid JSONL row {line_number}.") from None
    except (OSError, UnicodeError):
        raise MacroError("Could not read macro evidence") from None
    return rows


def _migrate_legacy_row(row: dict[str, Any]) -> None:
    """Normalize the previous unstamped JSONL dialect without changing the file."""
    row["schema_version"] = 2
    name, args = row.get("action"), row.get("args")
    if not isinstance(name, str) or not isinstance(args, dict):
        return  # Let the row model reject malformed evidence.
    if name in _LEGACY_RENAMES:
        row["action"], renamed = _LEGACY_RENAMES[name]
        for old, new in renamed.items():
            if old in args:
                if new in args:
                    raise ValueError("Duplicate legacy action argument")
                args[new] = args.pop(old)
        if name == "drag" and type(args.get("ms")) in (float, int):
            args["ms"] *= 1000  # HEAD recorded drag duration in seconds.
        if name == "input_text":
            if args.get("humanize") is False:
                args.pop("humanize")
            if type(args.get("wpm")) is int and args["wpm"] == 0:
                args.pop("wpm")
    elif name == "extension_call" and args.get("name") == "vault.type_field":
        values = args.get("arguments")
        if (
            isinstance(values, dict)
            and isinstance(values.get("name"), str)
            and not values.get("protected", False)
        ):
            args["name"] = "vault.type_secret"


def build_macro(
    steps_path: Path,
    name: str,
    *,
    step_ids: Collection[int] | None = None,
    after_version: int = 0,
) -> Path:
    """Publish the successful, replayable run rows as a new immutable version."""
    folder = _named_folder(name)
    if type(after_version) is not int or after_version < 0:
        raise MacroError("after_version must be a nonnegative integer")
    rows = [
        MacroStep.from_run_step(row)
        for row in _read_rows(steps_path, RunStep)
        if row.ok
        and is_replay_action(row.action.name)
        and (step_ids is None or row.i in step_ids)
        and (
            row.action.name == "type_secret"
            or not has_masked_arguments(row.action.arguments)
        )
    ]
    if not rows:
        raise MacroError("No replayable steps to build a macro")
    for step in rows:
        validate_action(step)

    temporary: Path | None = None
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.is_symlink():
            raise MacroError("Macro name cannot refer to a symbolic link")
        with NamedTemporaryFile(
            dir=folder, prefix=".build-", delete=False, mode="w", encoding="utf-8"
        ) as file:
            temporary = Path(file.name)
            for row in rows:
                file.write(row.model_dump_json(exclude_defaults=True) + "\n")
        version = max(
            _versions(folder, files_only=False),
            default=0,
        )
        version = max(version, after_version) + 1
        while True:
            target = folder / f"v{version}.jsonl"
            try:
                os.link(temporary, target)
            except FileExistsError:
                version += 1
            else:
                return target
    except (OSError, UnicodeError):
        raise MacroError("Could not publish macro version") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_macro(target: str | Path) -> list[MacroStep]:
    """Load a pinned file or the latest version of a macro name or folder."""
    snapshot = _replay_snapshot.get()
    if snapshot is not None and Path(target).expanduser().absolute() == snapshot[0]:
        return snapshot[1]
    rows = _read_rows(resolve_macro_path(target), MacroStep)
    if not rows:
        raise MacroError("Macro contains no steps")
    return rows
