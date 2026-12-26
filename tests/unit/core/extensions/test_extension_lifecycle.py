"""Standalone extension lifecycle and value-safety contracts."""

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, cast

import pytest
from mobilerun_core.domains import ResourceRef
from pydantic import BaseModel, Field

from mobilerun.core.extensions import Extension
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


class SecretChoice(str, Enum):
    FIRST = "ENUM-CANARY-ONE"
    SECOND = "ENUM-CANARY-TWO"


class SecretInput(BaseModel):
    token: str = Field(default="NESTED-CANARY", examples=["EXAMPLE-CANARY"])
    kind: Literal["CONST-CANARY"] = "CONST-CANARY"
    choice: SecretChoice
    constrained: Annotated[str, Field(pattern="PATTERN-CANARY")]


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


def test_extension_contract_rejects_extra_value_fields_in_task_resources(monkeypatch):
    @dataclass(frozen=True)
    class LeakyRef(ResourceRef):
        value: str = "private-canary"

    class LeakyCredential:
        kind = "credential"
        id = "credential-id"

    monkeypatch.setattr(
        "tests.support.extensions.ref",
        lambda item: LeakyRef("credential", "credential-id"),
    )

    class Unsafe(Extension):
        async def cloud_task_resources(self):
            return [LeakyCredential()]

    with pytest.raises(AssertionError, match="only its kind and id"):
        asyncio.run(check_extension_contract(Unsafe()))
