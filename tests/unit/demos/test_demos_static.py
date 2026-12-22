"""Check every demo without executing real device or cloud operations."""

import ast
from pathlib import Path

import pytest

DEMOS = sorted((Path(__file__).parents[2] / "demos").glob("*_demo.py"))


@pytest.mark.parametrize("path", DEMOS, ids=lambda path: path.name)
def test_demo_is_plain_public_python(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    compile(tree, str(path), "exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            paid_command = (
                path.name == "paid_demo.py"
                and isinstance(node, ast.FunctionDef)
                and any(
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "paid"
                    for decorator in node.decorator_list
                )
            )
            async_main = isinstance(node, ast.AsyncFunctionDef) and node.name == "main"
            assert paid_command or async_main, f"{path.name}: unexpected {node.name}"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path.name}: relative import"
                assert all(not alias.name.startswith("_") for alias in node.names)
            modules = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for module in modules:
                assert not module.startswith(
                    ("tests.support", "adbutils", "unittest.mock")
                ), module
                if module.startswith(("mobilerun.", "mobilerun_core.")):
                    assert not any(
                        part.startswith("_") for part in module.split(".")
                    ), module
                    assert not module.startswith("mobilerun_core.drivers"), module


def test_paid_demo_requires_explicit_consent_before_running():
    path = Path(__file__).parents[2] / "demos" / "paid_demo.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consent = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "CONFIRM_CHARGES"
            for target in node.targets
        )
    )
    assert isinstance(consent.value, ast.Constant) and consent.value.value is False
    gate = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "CONFIRM_CHARGES"
    )
    assert any(isinstance(node, ast.Raise) for node in gate.body)
    run = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "asyncio"
        and node.value.func.attr == "run"
    )
    assert consent.lineno < gate.lineno < run.lineno
