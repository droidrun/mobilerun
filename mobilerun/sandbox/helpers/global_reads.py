"""Visit source scopes and record reads of undeployed globals."""

from __future__ import annotations

import ast
import builtins
import symtable

from ..errors import SandboxPackagingError
from .local_imports import is_local_import


class GlobalReads(ast.NodeVisitor):
    def __init__(
        self,
        scope: symtable.SymbolTable,
        filename: str,
        allowed: set[str],
        bound: set[str],
        violations: list[tuple[int, str]],
        used: set[int],
    ):
        self.scope, self.filename, self.allowed, self.bound = (
            scope,
            filename,
            allowed,
            bound,
        )
        self.violations, self.used = violations, used
        self.hidden: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            try:
                is_global = self.scope.lookup(node.id).is_global()
            except KeyError:
                # Deferred annotations are absent from Python's symbol table.
                is_global = True
            if (
                is_global
                and node.id not in self.hidden
                and node.id not in self.allowed
                and (node.id not in dir(builtins) or node.id in self.bound)
            ):
                self.violations.append((node.lineno, node.id))

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        if is_local_import(node, self.filename):
            raise SandboxPackagingError(
                f"{self.filename}:{node.lineno}: local imports are not supported"
            )

    visit_ImportFrom = visit_Import

    def child(self, node: ast.expr | ast.stmt, name: str) -> GlobalReads:
        table = next(
            (
                t
                for t in self.scope.get_children()
                if t.get_name() == name
                and t.get_lineno() == node.lineno
                and t.get_id() not in self.used
            ),
            None,
        )
        if table is not None:
            self.used.add(table.get_id())
        visitor = GlobalReads(
            table or self.scope,
            self.filename,
            self.allowed,
            self.bound,
            self.violations,
            self.used,
        )
        visitor.hidden = set(self.hidden)
        return visitor

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        args = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            node.args.vararg,
            node.args.kwarg,
        ]
        parts = [
            *node.decorator_list,
            *node.args.defaults,
            *[d for d in node.args.kw_defaults if d],
            *[a.annotation for a in args if a and a.annotation],
        ]
        if node.returns:
            parts.append(node.returns)
        for part in parts:
            self.visit(part)
        visitor = self.child(node, node.name)
        for statement in node.body:
            visitor.visit(statement)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for part in [*node.args.defaults, *[d for d in node.args.kw_defaults if d]]:
            self.visit(part)
        self.child(node, "lambda").visit(node.body)

    def _comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        name: str,
        output: list[ast.AST],
    ) -> None:
        self.visit(node.generators[0].iter)
        visitor = self.child(node, name)
        for index, generator in enumerate(node.generators):
            if index:
                visitor.visit(generator.iter)
            visitor.hidden.update(
                n.id
                for n in ast.walk(generator.target)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            )
            for condition in generator.ifs:
                visitor.visit(condition)
        for part in output:
            visitor.visit(part)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._comprehension(node, "listcomp", [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._comprehension(node, "setcomp", [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._comprehension(node, "genexpr", [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, "dictcomp", [node.key, node.value])

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for part in [
            *node.decorator_list,
            *node.bases,
            *(k.value for k in node.keywords),
        ]:
            self.visit(part)
        visitor = self.child(node, node.name)
        for statement in node.body:
            visitor.visit(statement)
