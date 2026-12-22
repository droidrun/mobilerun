"""Shared value types have one owning module under models/."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "mobilerun"
FEATURES = {"addons", "mcp", "skills"}
MODEL_EXCEPTIONS = {
    ("config/settings.py", "AgentPaths"),
    ("config/settings.py", "Settings"),
    ("config/user_config.py", "DeviceConfig"),
    ("config/user_config.py", "LoggingConfig"),
    ("config/user_config.py", "MobileConfig"),
    ("clients/cloud/billing/payment_flow.py", "PaymentFlow"),
}
PUBLIC_EXPORTS = {
    "__init__.py",
    "config/migrations/__init__.py",
    "core/credentials/__init__.py",
    "core/screen/__init__.py",
    "errors/__init__.py",
    "models/__init__.py",
    "models/screen/__init__.py",
    "telemetry/__init__.py",
    "utils/validation/__init__.py",
}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Subscript):
        node = node.value
    return ast.unparse(node).split(".")[-1]


def test_shared_value_types_live_in_models():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in FEATURES | {"models"}:
            continue
        for node in ast.parse(path.read_text()).body:
            name = None
            if isinstance(node, ast.ClassDef):
                markers = {_name(item) for item in [*node.bases, *node.decorator_list]}
                if markers & {
                    "BaseModel",
                    "BaseSettings",
                    "NamedTuple",
                    "TypedDict",
                    "Enum",
                    "IntEnum",
                    "StrEnum",
                    "Protocol",
                    "dataclass",
                }:
                    name = node.name
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                explicit = (
                    isinstance(node, ast.AnnAssign)
                    and _name(node.annotation) == "TypeAlias"
                )
                implicit = isinstance(node.value, ast.Subscript) and _name(
                    node.value
                ) in {
                    "Callable",
                    "Literal",
                    "Union",
                    "Optional",
                    "tuple",
                    "dict",
                    "list",
                    "set",
                }
                union = isinstance(node.value, ast.BinOp) and isinstance(
                    node.value.op, ast.BitOr
                )
                if explicit or implicit or union:
                    name = ast.unparse(targets[0])
            if name and (relative.as_posix(), name) not in MODEL_EXCEPTIONS:
                violations.append(f"{relative}:{node.lineno}: {name}")
    assert not violations, "Value types outside models/:\n" + "\n".join(violations)


def test_shared_modules_do_not_forward_other_modules():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in FEATURES or relative.as_posix() in PUBLIC_EXPORTS:
            continue
        body = ast.parse(path.read_text()).body
        has_import = any(
            isinstance(node, (ast.Import, ast.ImportFrom)) for node in body
        )
        if has_import and all(
            isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            or isinstance(node, (ast.Assign, ast.AnnAssign))
            and (
                isinstance(node.value, (ast.Name, ast.Attribute))
                or isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "__all__"
            )
            for node in body
        ):
            violations.append(relative.as_posix())
    assert not violations, "Pass-through modules:\n" + "\n".join(violations)
