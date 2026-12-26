"""Static typing fixture: declaring tools preserves their Python signatures."""

from typing import assert_type

from mobilerun.core.extensions import Extension, tool


class TypedTools(Extension):
    @tool
    async def list_packages(self, package: str) -> str:
        return package

    @tool(name="count")
    async def configured(self, value: int = 1) -> int:
        return value


async def check_public_signatures(vault: TypedTools) -> None:
    assert_type(await vault.list_packages("pkg"), str)
    assert_type(await vault.configured(), int)
    assert_type(await vault.configured(value=2), int)
