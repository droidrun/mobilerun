import asyncio

from mobilerun.core.extensions import Extension, function
from mobilerun.core.operator import Operator
from mobilerun.models.context import ContextItem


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
        @function
        async def echo(self, value: str) -> str:
            return value

    operator = Operator(extensions=[Echo(name="first"), Echo(name="second")])
    first, second = operator.tools()
    assert (first.name, second.name) == ("first.echo", "second.echo")
    assert asyncio.run(first.invoke({"value": "hello"})) == "hello"
