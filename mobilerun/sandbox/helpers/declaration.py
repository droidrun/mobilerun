"""Parse and validate the literal cloud declaration without executing the script."""

import ast
from typing import Any

from ..errors import SandboxDeclarationError
from ..models import CloudDeclaration


def parse_source(source: str, filename: str) -> ast.Module:
    try:
        return ast.parse(source, filename=filename)
    except (SyntaxError, ValueError) as exc:
        location = (
            f"{filename}:{exc.lineno}"
            if isinstance(exc, SyntaxError) and exc.lineno
            else filename
        )
    # SyntaxError retains the offending source line, including any webhook token.
    raise SandboxDeclarationError(f"{location}: invalid Python source")


def source_declaration(
    tree: ast.Module, filename: str
) -> tuple[CloudDeclaration, ast.FunctionDef | ast.AsyncFunctionDef]:
    imports = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom)
        and n.module == "mobilerun.sandbox"
        and n.level == 0
        and any(a.name == "cloud" or a.name == "*" for a in n.names)
    ]
    candidates = [
        (n, d)
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        for d in n.decorator_list
        if isinstance(d, ast.Call)
        and isinstance(d.func, ast.Name)
        and d.func.id == "cloud"
    ]
    if len(imports) != 1 or imports[0] not in tree.body or len(candidates) != 1:
        raise SandboxDeclarationError(
            f"{filename}: expected one canonical cloud import and one @cloud(...) function"
        )
    imp = imports[0]
    if (
        any(a.name == "*" or a.asname for a in imp.names)
        or sum(a.name == "cloud" for a in imp.names) != 1
    ):
        raise SandboxDeclarationError(
            f"{filename}:{imp.lineno}: aliases and star imports are not supported"
        )
    cloud_names = {"cloud"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "mobilerun.sandbox":
            cloud_names.update(
                a.asname or a.name for a in node.names if a.name == "cloud"
            )
        if isinstance(node, ast.Assign) and (
            (isinstance(node.value, ast.Name) and node.value.id in cloud_names)
            or (isinstance(node.value, ast.Attribute) and node.value.attr == "cloud")
        ):
            cloud_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            is_cloud = (isinstance(target, ast.Name) and target.id in cloud_names) or (
                isinstance(target, ast.Attribute) and target.attr == "cloud"
            )
            if is_cloud and (node, dec) not in candidates:
                raise SandboxDeclarationError(
                    f"{filename}:{dec.lineno}: unsupported additional cloud declaration"
                )
    func, decorator = candidates[0]
    if len(func.decorator_list) != 1:
        raise SandboxDeclarationError(
            f"{filename}:{func.lineno}: stacked decorators are not supported"
        )
    if len(decorator.args) > 1 or any(k.arg is None for k in decorator.keywords):
        raise SandboxDeclarationError(
            f"{filename}:{decorator.lineno}: invalid cloud options"
        )
    values: dict[str, Any] = {}
    try:
        if decorator.args:
            values["name"] = ast.literal_eval(decorator.args[0])
        for keyword in decorator.keywords:
            if keyword.arg == "trigger":
                raise SandboxDeclarationError(
                    "The manual trigger was removed; use an endpoint with device= to attach a device"
                )
            if (
                keyword.arg
                not in {
                    "name",
                    "schedule",
                    "device",
                    "endpoint",
                    "webhook",
                    "files",
                    "files_folder",
                }
                or keyword.arg in values
            ):
                raise ValueError("unknown or duplicate option")
            values[keyword.arg] = ast.literal_eval(keyword.value)
        declaration = CloudDeclaration(**values)
        declaration.validate()
    except SandboxDeclarationError as exc:
        raise SandboxDeclarationError(f"{filename}:{decorator.lineno}: {exc}") from exc
    except (TypeError, ValueError, SyntaxError) as exc:
        raise SandboxDeclarationError(
            f"{filename}:{decorator.lineno}: invalid literal cloud options"
        ) from exc
    return declaration, func
