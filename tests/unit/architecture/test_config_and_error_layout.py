"""Shared constants and errors have one home outside optional features."""

import ast
import builtins
from pathlib import Path

from tests.feature_packages import FEATURES


def test_shared_constants_and_errors_have_one_home() -> None:
    root = Path(__file__).resolve().parents[3] / "mobilerun"
    # Registry, lazy exports, asset text, and add-on discovery contracts stay local.
    local_names = {
        "__init__.py": {"_EAGER_EXPORTS"},
        "addons/plugins.py": {"_VERSION_NAME", "_UNDECLARED", "MissingPlugin"},
        "addons/settings.py": {"CLI_ENTRY_POINT_GROUP", "CLI_PLUGIN_HELP"},
        "cli/app.py": {"_COMMANDS", "_HIDDEN_COMMANDS"},
        "cli/base/menu.py": {"_MenuBack"},
        "core/__init__.py": {"_EXPORTS"},
        "core/screen/formatter.py": {"_SCREENSHOT_GUIDANCE"},
        "core/screen/provider.py": {"_NORMALIZED_NOTE"},
    }
    runtime_calls = {"TypeVar", "ParamSpec", "ContextVar", "getLogger", "Lock", "RLock"}
    exception_bases = {
        name
        for name, value in vars(builtins).items()
        if isinstance(value, type) and issubclass(value, BaseException)
    }
    violations = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[0] in FEATURES:
            continue
        allowed = local_names.get(relative.as_posix(), set())
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or relative.parts[0] == "errors":
                continue
            bases = [ast.unparse(base).rsplit(".", 1)[-1] for base in node.bases]
            if node.name not in allowed and any(
                base in exception_bases
                or base.endswith(("Error", "Exception", "Warning"))
                for base in bases
            ):
                violations.append(
                    f"{relative}:{node.lineno}: {node.name} belongs in errors/"
                )
        if relative.parts[0] == "config":
            continue
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if isinstance(node.value, ast.Call) and (
                ast.unparse(node.value.func).rsplit(".", 1)[-1] in runtime_calls
            ):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id.isupper()
                    and target.id not in allowed
                ):
                    violations.append(
                        f"{relative}:{node.lineno}: {target.id} belongs in config/"
                    )
    assert not violations, "\n".join(violations)
