"""Standalone extension lifecycle and value-safety contracts."""

import asyncio
import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, cast

import pytest
from pydantic import BaseModel, Field

from mobilerun.core.extensions import Extension, compile_tools, function
from mobilerun.models import CloudCredentialReference, CloudTaskInputs
from tests.support.extensions import check_extension_contract


def test_close_releases_the_resource_once_even_with_concurrent_callers():
    class Resource(Extension):
        releases = 0

        async def on_close(self) -> None:
            await asyncio.sleep(0)
            self.releases += 1

    async def scenario():
        resource = Resource()
        await asyncio.gather(resource.close(), resource.close())
        await resource.close()
        assert resource.releases == 1

    asyncio.run(scenario())


def test_close_can_retry_failed_cleanup():
    class Resource(Extension):
        attempts = 0

        async def on_close(self) -> None:
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("cleanup failed")

    async def scenario():
        resource = Resource()
        with pytest.raises(RuntimeError, match="cleanup failed"):
            await resource.close()
        await resource.close()
        await resource.close()
        assert resource.attempts == 2

    asyncio.run(scenario())


def test_sensitive_parameter_default_is_rejected_at_declaration():
    with pytest.raises(TypeError, match="Sensitive.*default"):

        class Unsafe(Extension):
            @function(sensitive_parameters=("password",))
            async def login(self, password: str = "TOP-SECRET") -> None:
                """Use credentials."""


class SecretChoice(str, Enum):
    FIRST = "ENUM-CANARY-ONE"
    SECOND = "ENUM-CANARY-TWO"


class SecretInput(BaseModel):
    token: str = Field(default="NESTED-CANARY", examples=["EXAMPLE-CANARY"])
    kind: Literal["CONST-CANARY"] = "CONST-CANARY"
    choice: SecretChoice
    constrained: Annotated[str, Field(pattern="PATTERN-CANARY")]


def test_sensitive_schemas_strip_values_from_referenced_definitions():
    class Safe(Extension):
        @function(sensitive_parameters=("credentials",))
        async def login(
            self,
            credentials: Annotated[
                SecretInput, Field(examples=[{"token": "ROOT-CANARY"}])
            ],
            count: int = 3,
        ) -> None:
            """Use credentials without publishing examples."""

    (tool,) = compile_tools([Safe()])
    assert "CANARY" not in json.dumps(tool.input_schema)
    assert tool.input_schema["properties"]["count"]["default"] == 3


def test_sensitive_enum_registers_the_underlying_value(caplog):
    class Resource(Extension):
        @function(sensitive_parameters=("choice",))
        async def use(self, choice: SecretChoice) -> None:
            """Simulate an SDK serializing an enum into its request log."""
            logging.getLogger(__name__).warning("request value=%s", choice.value)

    asyncio.run(Resource().use(SecretChoice.FIRST))
    assert "ENUM-CANARY" not in caplog.text
    assert "***" in caplog.text


def test_nested_sensitive_functions_mask_both_scopes_without_leaking(caplog):
    logger = logging.getLogger(__name__)

    class Resource(Extension):
        @function(sensitive_parameters=("outer_value",))
        async def outer(self, outer_value: str) -> None:
            await self.inner("INNER-CANARY", outer_value)

        @function(sensitive_parameters=("value",))
        async def inner(self, value: str, outer_value: str) -> None:
            logger.warning("nested outer=%s inner=%s", outer_value, value)

    resource = Resource()
    tool = next(
        tool for tool in compile_tools([resource]) if tool.name.endswith(".outer")
    )
    asyncio.run(tool.invoke({"outer_value": "OUTER-CANARY"}))
    assert [record.getMessage() for record in caplog.records] == [
        "nested outer=*** inner=***"
    ]
    logger.warning("outside=%s", "OUTER-CANARY")
    assert caplog.records[-1].getMessage() == "outside=OUTER-CANARY"


def test_cloud_task_reference_validation_checks_fields_not_concrete_class():
    @dataclass(frozen=True)
    class Reference:
        package: str
        name: str

    reference = Reference("app", "work")
    inputs = CloudTaskInputs((cast(CloudCredentialReference, reference),))
    assert inputs.credential_references[0] is reference
    with pytest.raises(TypeError):
        CloudTaskInputs((cast(CloudCredentialReference, object()),))


def test_extension_contract_rejects_extra_value_fields_in_task_inputs():
    @dataclass(frozen=True)
    class UnsafeInputs(CloudTaskInputs):
        value: str = "private-canary"

    class Unsafe(Extension):
        async def cloud_task_inputs(self) -> CloudTaskInputs:
            return UnsafeInputs()

    with pytest.raises(AssertionError, match="references only"):
        asyncio.run(check_extension_contract(Unsafe()))
