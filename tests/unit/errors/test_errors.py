"""Error hierarchy, safe diagnostics and typed cloud failures."""

import ast
import importlib

import pytest

from mobilerun.errors.base import MobilerunError
from tests.support.paths import REPO_ROOT


def test_invalid_values_raise_typed_errors():
    from mobilerun.errors import CredentialFormatError
    from mobilerun.models.credentials import Credential

    assert issubclass(CredentialFormatError, ValueError)
    with pytest.raises(CredentialFormatError):
        Credential.from_mapping({"app": 123})


def test_error_classes_discovered_by_ast_share_root():
    root = REPO_ROOT / "mobilerun"
    for path in root.rglob("*.py"):
        if path.name == "__init__.py" or "clients/cloud" in str(path):
            continue
        module = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name.startswith("Cloud") or node.name == "MobilerunError":
                continue
            if node.name.endswith("Error"):
                cls = getattr(importlib.import_module(module), node.name)
                if issubclass(cls, BaseException):
                    assert issubclass(cls, MobilerunError), f"{module}.{node.name}"
