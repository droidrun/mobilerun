"""Check whether a source import refers to a file omitted from the artifact."""

import ast
from pathlib import Path


def is_local_import(node: ast.Import | ast.ImportFrom, filename: str) -> bool:
    if isinstance(node, ast.ImportFrom) and node.level:
        return True
    modules = (
        [node.module or ""]
        if isinstance(node, ast.ImportFrom)
        else [a.name for a in node.names]
    )
    root = Path(filename).absolute().parent
    return any(
        (root / (name.split(".")[0] + ".py")).exists()
        or (root / name.split(".")[0] / "__init__.py").exists()
        for name in modules
        if name
    )
