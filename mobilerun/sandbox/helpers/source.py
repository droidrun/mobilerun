"""Extract a standalone worker script from the cloud declaration and its dependencies."""

import ast
import builtins
import symtable

from ..errors import SandboxPackagingError
from ..settings import RUNTIME_MODULE
from .declaration import parse_source, source_declaration
from .global_reads import GlobalReads
from .local_imports import is_local_import


def _names(node: ast.AST, bindings: dict[str, str]) -> set[str]:
    result = {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    for n in ast.walk(node):
        if isinstance(n, ast.AnnAssign):
            result.update(_annotation_names(n.annotation, bindings))
    return result


def _annotation_names(node: ast.AST, bindings: dict[str, str]) -> set[str]:
    result: set[str] = set()

    class AnnotationVisitor(ast.NodeVisitor):
        def visit_Name(self, part: ast.Name) -> None:
            if isinstance(part.ctx, ast.Load):
                result.add(part.id)

        def visit_Constant(self, part: ast.Constant) -> None:
            if not isinstance(part.value, str):
                return
            try:
                self.visit(ast.parse(part.value, mode="eval"))
            except SyntaxError:
                pass

        def visit_Subscript(self, part: ast.Subscript) -> None:
            self.visit(part.value)
            if isinstance(part.value, ast.Name):
                name = bindings.get(part.value.id, "")
            elif (
                isinstance(part.value, ast.Attribute)
                and isinstance(part.value.value, ast.Name)
                and bindings.get(part.value.value.id) in ("typing", "typing_extensions")
            ):
                name = part.value.attr
            else:
                name = ""
            if name == "Literal":
                return
            if name == "Annotated" and isinstance(part.slice, ast.Tuple):
                self.visit(part.slice.elts[0])
                for item in part.slice.elts[1:]:
                    result.update(_names(item, bindings))
                return
            self.visit(part.slice)

    AnnotationVisitor().visit(node)
    return result


def transform(source: str, *, filename: str = "main.py") -> str:
    """Extract a standalone script while rejecting omitted dependencies."""
    tree = parse_source(source, filename)
    _, func = source_declaration(tree, filename)
    args = [
        *func.args.posonlyargs,
        *func.args.args,
        *func.args.kwonlyargs,
        func.args.vararg,
        func.args.kwarg,
    ]
    annotations = [a.annotation for a in args if a and a.annotation]
    if func.returns:
        annotations.append(func.returns)
    imports: dict[str, ast.Import | ast.ImportFrom] = {}
    bindings: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                name = alias.asname or (
                    alias.name.split(".")[0]
                    if isinstance(statement, ast.Import)
                    else alias.name
                )
                imports[name] = statement
                if isinstance(statement, ast.Import) and alias.name in (
                    "typing",
                    "typing_extensions",
                ):
                    bindings[name] = alias.name
                elif (
                    isinstance(statement, ast.ImportFrom)
                    and statement.module in ("typing", "typing_extensions")
                    and alias.name in ("Literal", "Annotated")
                ):
                    bindings[name] = alias.name
    table = symtable.symtable(source, filename, "exec")
    function_table = next(
        t
        for t in table.get_children()
        if t.get_name() == func.name and t.get_lineno() == func.lineno
    )
    bound = {
        s.get_name()
        for s in table.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    required = (
        set().union(*(_annotation_names(n, bindings) for n in annotations))
        if annotations
        else set()
    )
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    selected: set[str] = set()
    while pending := (required & classes.keys()) - selected:
        for name in pending:
            selected.add(name)
            reads: list[tuple[int, str]] = []
            GlobalReads(table, filename, set(), bound, reads, set()).visit(
                classes[name]
            )
            required.update(dependency for _, dependency in reads)
            for node in ast.walk(classes[name]):
                if isinstance(node, ast.AnnAssign):
                    required.update(_annotation_names(node.annotation, bindings))
    allowed = selected | (required & imports.keys()) | {"Context"}
    violations: list[tuple[int, str]] = []
    for annotation in annotations:
        for name in _annotation_names(annotation, bindings):
            if (
                name not in classes
                and name not in imports
                and (name not in dir(builtins) or name in bound)
            ):
                violations.append((annotation.lineno, name))
    visitor = GlobalReads(function_table, filename, allowed, bound, violations, set())
    for statement in func.body:
        visitor.visit(statement)
    for default in [*func.args.defaults, *[d for d in func.args.kw_defaults if d]]:
        for node in ast.walk(default):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and (node.id not in dir(builtins) or node.id in bound)
            ):
                violations.append((node.lineno, node.id))
    for name in selected:
        model_visitor = GlobalReads(
            table, filename, set(imports) | selected, bound, violations, set()
        )
        model_visitor.visit(classes[name])
        for node in ast.walk(classes[name]):
            if isinstance(node, ast.AnnAssign):
                for dependency in _annotation_names(node.annotation, bindings):
                    if (
                        dependency not in imports
                        and dependency not in selected
                        and (dependency not in dir(builtins) or dependency in bound)
                    ):
                        violations.append((node.lineno, dependency))
    if violations:
        raise SandboxPackagingError(
            "\n".join(
                f"{filename}:{line}: '{name}' is defined outside {func.name} — import or define it inside the function (lazy import)"
                for line, name in sorted(set(violations))
            )
        )
    future = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    generated = ["from __future__ import annotations"] if future else []
    runtime_names = ["Context", "script"]
    for name in sorted(required):
        import_node = imports.get(name)
        if (
            isinstance(import_node, ast.ImportFrom)
            and import_node.module in ("mobilerun.sandbox", RUNTIME_MODULE)
            and name not in ("cloud", "Context", "script")
        ):
            alias = next(a for a in import_node.names if (a.asname or a.name) == name)
            runtime_names.append(
                alias.name + (" as " + alias.asname if alias.asname else "")
            )
    generated.append(f"from {RUNTIME_MODULE} import " + ", ".join(runtime_names))
    for statement in tree.body:
        if (
            not isinstance(statement, (ast.Import, ast.ImportFrom))
            or isinstance(statement, ast.ImportFrom)
            and statement.module in ("mobilerun.sandbox", RUNTIME_MODULE, "__future__")
        ):
            continue
        aliases = [
            a
            for a in statement.names
            if (
                a.asname
                or (
                    a.name.split(".")[0]
                    if isinstance(statement, ast.Import)
                    else a.name
                )
            )
            in required
        ]
        if not aliases:
            continue
        if is_local_import(statement, filename):
            raise SandboxPackagingError(
                f"{filename}:{statement.lineno}: local imports are not supported"
            )
        text = ", ".join(
            a.name + (" as " + a.asname if a.asname else "") for a in aliases
        )
        generated.append(
            (
                "import "
                if isinstance(statement, ast.Import)
                else f"from {statement.module} import "
            )
            + text
        )
    lines = source.splitlines(keepends=True)
    definitions = [
        "".join(
            lines[
                min([n.lineno, *(d.lineno for d in n.decorator_list)])
                - 1 : n.end_lineno
            ]
        ).rstrip()
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name in selected
    ]
    body = "".join(lines[func.lineno - 1 : func.end_lineno]).rstrip()
    return (
        "\n".join(generated)
        + "\n\n\n"
        + "\n\n\n".join([*definitions, "@script\n" + body])
        + "\n"
    )
