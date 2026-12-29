"""Check the public service contracts without calling devices or cloud APIs."""

import inspect
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TypeVar, get_type_hints

import pytest
from mobilerun_core import Device
from mobilerun_core.domains import (
    DictCredentials,
    EnvCredentials,
    FileCredentials,
)
from pydantic import BaseModel, TypeAdapter

from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.webhooks import CloudWebhooks, Webhooks
from mobilerun.macro.operator import MacroOperator
from mobilerun.models import CredentialMetadata, ExecutionResult


def normalize_tasks_signature(signature):
    """Normalize independently named but equivalent Operator.do type variables."""
    output = signature.parameters.get("output")
    if output is None:
        return signature
    variables = getattr(output.annotation, "__parameters__", ())
    if len(variables) != 1 or not isinstance(variables[0], TypeVar):
        return signature
    (var,) = variables
    if (
        output.annotation != (type[var] | None)
        or signature.return_annotation is not ExecutionResult[var]
    ):
        return signature
    # Replace the variable with its immutable type constraints for comparison.
    parameters = dict(signature.parameters)
    parameters["output"] = output.replace(
        annotation=(
            var.__bound__,
            var.__constraints__,
            var.__covariant__,
            var.__contravariant__,
            getattr(var, "__infer_variance__", False),
            getattr(var, "__default__", None),
        )
    )
    return signature.replace(
        parameters=parameters.values(), return_annotation=ExecutionResult
    )


def differences(contract, implementation, *, shared_members=()):
    drift = set()
    members = set(shared_members) | getattr(
        contract, "__abstractmethods__", frozenset()
    )
    for name in sorted(members):
        expected = inspect.getattr_static(contract, name, None)
        if not (isinstance(expected, property) or inspect.isfunction(expected)):
            drift.add(f"{name}: unsupported declaration")
            continue
        actual = inspect.getattr_static(implementation, name, None)
        if actual is None:
            drift.add(f"{name}: missing")
            continue
        if getattr(actual, "__isabstractmethod__", False):
            drift.add(f"{name}: abstract member")
            continue
        if isinstance(expected, property):
            if not isinstance(actual, property) or actual.fset is not None:
                drift.add(f"{name}: not a read-only property")
                continue
            expected, actual = expected.fget, actual.fget
        if not (inspect.isfunction(expected) and inspect.isfunction(actual)):
            drift.add(f"{name}: not an instance method")
            continue
        if inspect.iscoroutinefunction(expected) != inspect.iscoroutinefunction(actual):
            drift.add(f"{name}: async-ness")
        expected, actual = inspect.unwrap(expected), inspect.unwrap(actual)
        if inspect.iscoroutinefunction(expected) != inspect.iscoroutinefunction(actual):
            drift.add(f"{name}: async-ness")
        signatures = []
        for method in (expected, actual):
            hints = get_type_hints(method)
            sig = inspect.signature(method)
            signatures.append(
                sig.replace(
                    parameters=[
                        p.replace(annotation=hints.get(p.name, p.empty))
                        for p in sig.parameters.values()
                    ],
                    return_annotation=hints.get("return", sig.empty),
                )
            )
        expected_sig, actual_sig = signatures
        if name == "do" and contract is Operator:
            expected_sig, actual_sig = map(normalize_tasks_signature, signatures)
        expected_parameters = list(expected_sig.parameters.values())
        actual_parameters = [
            p
            for p in actual_sig.parameters.values()
            if not (
                p.name not in expected_sig.parameters
                and p.kind == p.KEYWORD_ONLY
                and p.default is not p.empty
            )
        ]
        if (
            expected_parameters != actual_parameters
            or any(
                type(expected.default) is not type(actual.default)
                for expected, actual in zip(
                    expected_parameters, actual_parameters, strict=True
                )
            )
            or expected_sig.return_annotation != actual_sig.return_annotation
        ):
            drift.add(f"{name}: signature ({expected_sig} != {actual_sig})")
    return drift


@pytest.mark.parametrize(
    ("contract", "implementation"),
    [
        (Webhooks, CloudWebhooks),
    ],
)
def test_implementation_conforms(contract, implementation):
    assert issubclass(implementation, contract)
    assert not (drift := differences(contract, implementation)), drift


@pytest.mark.parametrize(
    "implementation",
    [DictCredentials, EnvCredentials, FileCredentials],
)
def test_credential_collection_conformance(implementation):
    assert not issubclass(implementation, Extension)
    for name in ("list", "get"):
        assert callable(getattr(implementation, name))
    assert inspect.isasyncgenfunction(implementation.list)
    assert inspect.iscoroutinefunction(implementation.get)
    assert list(inspect.signature(implementation.get).parameters) == ["self", "id"]
    package = inspect.signature(implementation.list).parameters["package_name"]
    assert package.kind == inspect.Parameter.KEYWORD_ONLY and package.default is None


@pytest.mark.parametrize("implementation", [CloudAgentOperator, MacroOperator])
def test_operator_conformance(implementation):
    assert issubclass(implementation, Operator)
    assert not (
        drift := differences(Operator, implementation, shared_members={"do", "expect"})
    ), drift


def test_webhook_contract_members():
    assert Webhooks.__abstractmethods__ == {
        "register",
        "get",
        "list",
        "ping",
        "find_by_url",
        "delete",
    }


class Poller(ABC):
    @abstractmethod
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...


def test_conformance_detects_renamed_member():
    class Renamed:
        async def poll(self):
            pass

    assert differences(Poller, Renamed) == {"wait_for_code: missing"}


def test_conformance_detects_parameter_and_async_drift():
    class WrongPoller(Poller):
        def wait_for_code(
            self,
            sender: str | None = None,
            *,
            timeout: float = 60,
            after: datetime | None = None,
        ) -> str: ...

    drift = differences(Poller, WrongPoller)
    assert "wait_for_code: async-ness" in drift
    assert any(entry.startswith("wait_for_code: signature") for entry in drift)


def test_conformance_allows_extra_keyword_only_defaults():
    class Contract(ABC):
        @abstractmethod
        def send(self, to: str, *, text: str) -> str: ...

    class Implementation:
        def send(self, to: str, *, text: str, label: str | None = None) -> str:
            return text

    assert not (drift := differences(Contract, Implementation)), drift


def test_conformance_rejects_equal_defaults_of_different_types():
    class WrongPoller(Poller):
        async def wait_for_code(
            self,
            *,
            sender: str | None = None,
            timeout: float = 60.0,
            after: datetime | None = None,
        ) -> str: ...

    drift = differences(Poller, WrongPoller)
    assert len(drift) == 1 and next(iter(drift)).startswith(
        "wait_for_code: signature"
    ), drift


@pytest.mark.parametrize(
    ("parameters", "return_type"),
    [
        ("extra: str | None = None, *, text: str = ''", "str"),
        ("*, text: str = '', extra: str | None = None", "int"),
        ("*, text: str = '', extra: str", "str"),
        ("*, text: str = '', **kwargs", "str"),
        ("*, text: str = 'changed', extra: str | None = None", "str"),
        ("*, extra: str | None = None", "str"),
    ],
    ids=[
        "positional",
        "changed-return",
        "required-keyword",
        "variadic",
        "changed-default",
        "missing",
    ],
)
def test_conformance_rejects_extra_positional_or_changed_return(
    parameters, return_type
):
    class Contract(ABC):
        @abstractmethod
        def send(self, to: str, *, text: str = "") -> str: ...

    namespace = {}
    exec(
        f"class Implementation:\n    def send(self, to: str, {parameters}) -> {return_type}: ...",
        namespace,
    )
    (entry,) = differences(Contract, namespace["Implementation"])
    assert entry.startswith("send: signature")


def test_conformance_detects_tasks_typevar_bound_drift():
    T = TypeVar("T", bound=str)

    class WrongTasks:
        async def do(
            self,
            device: Device,
            instruction: str,
            *,
            output: type[T] | None = None,
            max_steps: int | None = None,
            timeout: float | None = None,
        ) -> ExecutionResult[T]: ...

    (entry,) = differences(Operator, WrongTasks, shared_members={"do"})
    assert entry.startswith("do: signature")


def test_conformance_detects_unrelated_tasks_output_typevar():
    T = TypeVar("T", bound=BaseModel)
    unrelated = TypeVar("T", bound=BaseModel)

    class WrongTasks:
        async def do(
            self,
            device: Device,
            instruction: str,
            *,
            output: type[T] | None = None,
            max_steps: int | None = None,
            timeout: float | None = None,
        ) -> ExecutionResult[unrelated]: ...

    assert any(
        entry.startswith("do: signature")
        for entry in differences(Operator, WrongTasks, shared_members={"do"})
    )


def test_credentials_metadata_supports_pydantic_action_schema():
    schema = TypeAdapter(list[CredentialMetadata]).json_schema()["$defs"][
        "CredentialMetadata"
    ]
    assert set(schema["properties"]) == {"package", "name", "fields", "source"}
    assert schema["properties"]["source"]["type"] == "string"
    assert set(schema["required"]) == {"package", "name", "fields"}
