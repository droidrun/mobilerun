import asyncio
from copy import copy

import pytest
from mobilerun_core.testing import FakeMailbox

from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator import Operator
from mobilerun.models.context import ContextItem
from tests.support.devices import fake_device


def test_operator_snapshots_borrowed_extensions_and_collects_ordered_context():
    class ContextExtension(Extension):
        async def context(self):
            return [ContextItem(self.name, "id", {"name": self.name})]

        async def on_close(self):
            raise AssertionError("the borrower closed the extension")

    first = ContextExtension(name="first")
    second = ContextExtension(name="second")
    supplied = [first, Extension(name="empty"), second]
    operator = Operator(extensions=supplied)
    assert operator.extensions == tuple(supplied)
    supplied.clear()
    assert [item.source for item in asyncio.run(operator.context())] == [
        "first",
        "second",
    ]
    assert operator.tools() == ()
    assert Operator().extensions == ()


def test_operator_compiles_tools_from_its_own_extensions() -> None:
    class Echo(Extension):
        @tool
        async def echo(self, value: str) -> str:
            return value

    operator = Operator(extensions=[Echo(name="first"), Echo(name="second")])
    first, second = operator.tools()
    assert (first.name, second.name) == ("first.echo", "second.echo")
    assert asyncio.run(first.invoke({"value": "hello"})) == "hello"


def test_selection_preserves_absence_and_explicit_empty_on_copy():
    for operator in (Operator(), Operator(extensions=None)):
        assert operator.selection is None
        assert copy(operator).selection is None
    for operator in (Operator(extensions=[]), Operator(extensions=())):
        assert operator.selection == ()
        assert copy(operator).selection == ()


def test_selection_and_resources_are_read_only_ordered_snapshots():
    tap = fake_device().tap
    custom = Extension(name="custom")
    wait = FakeMailbox().wait_for_otp
    supplied = [tap, custom, wait]
    operator = Operator(extensions=supplied)
    supplied.clear()
    for candidate in (operator, copy(operator)):
        assert candidate.selection == (tap, custom, wait)
        assert candidate.resources == (tap, wait)
        assert candidate.selection[0] is tap
        assert candidate.selection[1] is custom
        assert candidate.resources[1] is wait
        with pytest.raises(AttributeError):
            candidate.selection = ()
        with pytest.raises(AttributeError):
            candidate.resources = ()
