"""Utility modules keep classes, constants and types in their owning packages."""

import ast
from pathlib import Path


def test_utils_do_not_define_classes_constants_or_type_aliases() -> None:
    root = Path(__file__).resolve().parents[3] / "mobilerun"
    paths = list((root / "utils").rglob("*.py"))
    paths += [
        p
        for base in (root / "cli", root / "core")
        for p in base.rglob("*.py")
        if "utils" in p.relative_to(base).parts
    ]
    violations = []
    for path in paths:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                violations.append(
                    f"{path.relative_to(root)}:{node.lineno}: {node.name}"
                )
                continue
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [target.id for target in targets if isinstance(target, ast.Name)]
            value = node.value
            if names == ["__all__"]:
                continue
            if isinstance(value, ast.Call):
                name = ast.unparse(value.func).split(".")[-1]
                if name in {"TypeVar", "ContextVar", "getLogger", "Lock", "RLock"}:
                    continue
            violations.extend(
                f"{path.relative_to(root)}:{node.lineno}: {name}" for name in names
            )
    assert not violations, "\n".join(violations)
