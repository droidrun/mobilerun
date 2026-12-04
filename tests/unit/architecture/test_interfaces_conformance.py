"""Check the public service contracts without calling devices or cloud APIs."""

import inspect
from datetime import datetime
from typing import Protocol, TypeVar, get_type_hints

import pytest
from mobilerun_core import AsyncDevice
from mobilerun_sdk.types.numbers import MessageSendResponse
from mobilerun_sdk.types.numbers.message_list_response import Item as MessageItem
from pydantic import BaseModel, TypeAdapter

from mobilerun import interfaces
from mobilerun.core import mailbox, phone_number
from mobilerun.core.credentials import (
    CloudCredentials,
    CredentialProvider,
    DictCredentials,
    EnvCredentials,
    FileCredentials,
)
from mobilerun.core.extensions import Extension
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.operator import Operator
from mobilerun.core.operator.cloud import CloudTaskOperator
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy, CloudSocks5Proxy
from mobilerun.core.webhooks import CloudWebhooks
from mobilerun.interfaces.tasks import CloudTasks
from mobilerun.macro.operator import MacroOperator
from mobilerun.models import CredentialMetadata, ExecutionResult
from mobilerun.models.billing import Billing


def public_members(contract):
    return {
        name
        for base in contract.__mro__
        for name in vars(base).keys() | vars(base).get("__annotations__", {}).keys()
        if not name.startswith("_")
    }


def normalize_tasks_signature(signature):
    """Normalize independently named but equivalent Tasks.do type variables."""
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


def differences(contract, implementation):
    drift = set()
    for name in sorted(public_members(contract)):
        expected = inspect.getattr_static(contract, name, None)
        if not (isinstance(expected, property) or inspect.isfunction(expected)):
            drift.add(f"{name}: unsupported declaration")
            continue
        actual = inspect.getattr_static(implementation, name, None)
        if actual is None:
            drift.add(f"{name}: missing")
            continue
        if any(
            vars(base).get("_is_protocol") and vars(base).get(name) is actual
            for base in implementation.__mro__
        ):
            drift.add(f"{name}: inherited Protocol stub")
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
            namespace = None
            if method.__module__ in {
                interfaces.PhoneNumber.__module__,
                phone_number.PhoneNumber.__module__,
            }:
                namespace = {
                    **method.__globals__,
                    "MessageItem": MessageItem,
                    "MessageSendResponse": MessageSendResponse,
                }
            hints = get_type_hints(method, globalns=namespace)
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
        if name == "do" and interfaces.Tasks in contract.__mro__:
            signatures = [normalize_tasks_signature(sig) for sig in signatures]
        if signatures[0] != signatures[1]:
            drift.add(f"{name}: signature ({expected_sig} != {actual_sig})")
    return drift


@pytest.mark.parametrize(
    ("contract", "implementation"),
    [
        (interfaces.Mailbox, CloudMailbox),
        (interfaces.PhoneNumber, CloudPhoneNumber),
        (interfaces.Credentials, CredentialProvider),
        (interfaces.Credentials, CloudCredentials),
        (interfaces.Credentials, DictCredentials),
        (interfaces.Credentials, EnvCredentials),
        (interfaces.Credentials, FileCredentials),
        (interfaces.Proxy, CloudFixedProxy),
        (interfaces.Proxy, CloudRotatingProxy),
        (interfaces.Proxy, CloudSocks5Proxy),
        (interfaces.Webhooks, CloudWebhooks),
        (interfaces.Tasks, Operator),
        (CloudTasks, CloudTaskOperator),
        (interfaces.Tasks, MacroOperator),
    ],
)
def test_implementation_conforms(contract, implementation):
    assert not (drift := differences(contract, implementation)), drift


@pytest.mark.parametrize(
    ("contract", "members"),
    [
        (interfaces.Mailbox, {"address", "wait_for_code"}),
        (
            interfaces.PhoneNumber,
            {"id", "phone_number", "device_id", "messages", "send", "wait_for_code"},
        ),
        (interfaces.Credentials, {"list", "type_secret", "requires_approval"}),
        (interfaces.Proxy, {"status"}),
        (
            interfaces.Webhooks,
            {"register", "get", "list", "ping", "find_by_url", "delete"},
        ),
        (interfaces.AI, {"base_url", "api_key", "openai"}),
        (interfaces.Tasks, {"do"}),
        (CloudTasks, {"do", "expect"}),
    ],
)
def test_protocol_surface_excludes_lifecycle(contract, members):
    assert contract._is_protocol
    for lifecycle in (
        "bind",
        "attach",
        "close",
        "release",
        "purchase",
        "requires",
        "check_bind",
        "preflight",
    ):
        assert not hasattr(contract, lifecycle), lifecycle
    assert public_members(contract) == members


def test_ai_client_declaration():
    # AI is declaration-only: there is no in-repo implementation to compare.
    for name in ("base_url", "api_key"):
        member = inspect.getattr_static(interfaces.AI, name)
        assert isinstance(member, property) and member.fset is None
        assert inspect.signature(member.fget).return_annotation == "str"
    method = interfaces.AI.openai
    assert not inspect.iscoroutinefunction(method)
    assert str(inspect.signature(method)) == "(self) -> 'AsyncOpenAI'"


def test_conformance_detects_renamed_member():
    class RenamedProxy:
        async def proxy_status(self):
            pass

    assert differences(interfaces.Proxy, RenamedProxy) == {"status: missing"}


def test_conformance_rejects_an_inherited_protocol_stub():
    class IncompleteProxy(interfaces.Proxy):
        pass

    assert differences(interfaces.Proxy, IncompleteProxy) == {
        "status: inherited Protocol stub"
    }


def test_conformance_detects_parameter_and_async_drift():
    class WrongMailbox(CloudMailbox):
        def wait_for_code(
            self,
            sender: str | None = None,
            *,
            timeout: float = 60,
            after: datetime | None = None,
        ) -> str: ...

    drift = differences(interfaces.Mailbox, WrongMailbox)
    assert "wait_for_code: async-ness" in drift
    assert any(entry.startswith("wait_for_code: signature") for entry in drift)


def test_conformance_detects_sms_return_type_from_implementation_globals():
    class WrongResponse:
        pass

    namespace = {
        "Billing": Billing,
        "CloudPhoneNumber": CloudPhoneNumber,
        "MessageSendResponse": WrongResponse,
    }
    exec(
        "class WrongPhoneNumber(CloudPhoneNumber):\n"
        "    async def send(self, to: str, text: str, *, billing: Billing | str | None = None)"
        ' -> "MessageSendResponse": ...',
        namespace,
    )
    drift = differences(interfaces.PhoneNumber, namespace["WrongPhoneNumber"])
    assert any(entry.startswith("send: signature") for entry in drift), drift


def test_conformance_detects_tasks_typevar_bound_drift():
    T = TypeVar("T", bound=str)

    class WrongTasks:
        async def do(
            self,
            device: AsyncDevice,
            instruction: str,
            *,
            output: type[T] | None = None,
            max_steps: int | None = None,
            timeout: float | None = None,
        ) -> ExecutionResult[T]: ...

    (entry,) = differences(interfaces.Tasks, WrongTasks)
    assert entry.startswith("do: signature")


def test_conformance_detects_unrelated_tasks_output_typevar():
    T = TypeVar("T", bound=BaseModel)
    unrelated = TypeVar("T", bound=BaseModel)

    class WrongTasks:
        async def do(
            self,
            device: AsyncDevice,
            instruction: str,
            *,
            output: type[T] | None = None,
            max_steps: int | None = None,
            timeout: float | None = None,
        ) -> ExecutionResult[unrelated]: ...

    assert any(
        entry.startswith("do: signature")
        for entry in differences(interfaces.Tasks, WrongTasks)
    )


def test_conformance_detects_inherited_protocol_member():
    class Extra(Protocol):
        def extra(self) -> None: ...

    class ExtendedProxy(interfaces.Proxy, Extra, Protocol):
        pass

    assert differences(ExtendedProxy, CloudFixedProxy) == {"extra: missing"}


def test_conformance_reports_inherited_annotation_only_protocol_member():
    class Configurable(Protocol):
        configure: bool

    class ExtendedProxy(interfaces.Proxy, Configurable, Protocol):
        pass

    assert differences(ExtendedProxy, CloudFixedProxy) == {
        "configure: unsupported declaration"
    }


@pytest.mark.parametrize(
    ("module", "contract", "resource"),
    [
        (mailbox, interfaces.Mailbox, CloudMailbox),
        (phone_number, interfaces.PhoneNumber, CloudPhoneNumber),
    ],
)
def test_comms_implementation_base_conforms_to_the_service_contract(
    module, contract, resource
):
    base = getattr(module, contract.__name__, None)
    assert base is not None, f"{module.__name__} must export {contract.__name__}"
    assert issubclass(base, Extension)
    assert issubclass(resource, base)
    assert base.__abstractmethods__ == public_members(contract)
    assert not (drift := differences(contract, base)), drift


def test_credentials_metadata_supports_pydantic_action_schema():
    schema = TypeAdapter(list[CredentialMetadata]).json_schema()["$defs"][
        "CredentialMetadata"
    ]
    assert set(schema["properties"]) == {"package", "name", "fields", "source"}
    assert schema["properties"]["source"]["type"] == "string"
    assert set(schema["required"]) == {"package", "name", "fields"}
