import ast
from pathlib import Path

from mobilerun.core.credentials import CloudCredentials
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy


def test_resource_classes_are_the_account_entry_points():
    assert callable(CloudMailbox.create)
    assert callable(CloudPhoneNumber.create)
    assert callable(CloudFixedProxy.create)
    assert callable(CloudRotatingProxy.create)
    assert callable(CloudCredentials.create)
    core = Path(__file__).resolve().parents[3] / "mobilerun" / "core"
    assert not list(core.rglob("account.py"))


def test_resource_packages_do_not_export_free_account_functions():
    core = Path(__file__).resolve().parents[3] / "mobilerun" / "core"
    verbs = {"create", "list", "get", "release", "update", "delete", "capacity"}
    for family in ("credentials", "mailbox", "phone_number", "proxy"):
        for path in (core / family).rglob("*.py"):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert node.name.split("_", 1)[0] not in verbs, (path, node.name)
                    assert node.name != "included_available", path
