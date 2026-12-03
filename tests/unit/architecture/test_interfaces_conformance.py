"""Check the public service contracts without calling devices or cloud APIs."""

import inspect
from typing import Protocol, TypeVar, get_type_hints

import pytest
from mobilerun_core import AsyncDevice
from mobilerun_sdk.types.numbers import MessageSendResponse
from mobilerun_sdk.types.numbers.message_list_response import Item as MessageItem
from pydantic import TypeAdapter

from mobilerun import interfaces
from mobilerun.core.credentials import (
    CloudCredentials,
    DictCredentials,
    EnvCredentials,
    FileCredentials,
)
from mobilerun.core.mailbox import CloudMailbox, Mailbox
from mobilerun.core.operator import Operator
from mobilerun.core.phone_number import CloudPhoneNumber, PhoneNumber
from mobilerun.core.proxy import CloudFixedProxy, CloudSocks5Proxy
from mobilerun.core.webhooks import CloudWebhooks
from mobilerun.models import CredentialMetadata, ExecutionResult


def public_members(contract):
    return {
        name
        for base in contract.__mro__
        for name in vars(base).keys() | vars(base).get("__annotations__", {}).keys()
        if not name.startswith("_")
    }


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
            # Only the Protocol needs help resolving its type-only imports.
            if (
                method is expected
                and method.__module__ == interfaces.PhoneNumber.__module__
            ):
                namespace = {
                    **expected.__globals__,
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
        if contract is interfaces.Tasks and name == "do":
            # TypeVars with the same contract can be independently declared.
            same_signature = str(expected_sig) == str(actual_sig)
            if same_signature:
                typevar_limits = []
                for sig in signatures:
                    output = sig.parameters["output"].annotation
                    typevars = getattr(output, "__parameters__", ())
                    # Pydantic specializes generic model returns at runtime.
                    result = getattr(
                        sig.return_annotation, "__pydantic_generic_metadata__", {}
                    )
                    typevars += result.get("parameters", ())
                    typevar_limits.append(
                        [(var.__bound__, var.__constraints__) for var in typevars]
                    )
                if typevar_limits[0] != typevar_limits[1]:
                    drift.add(f"{name}: generic bound or constraints")
        else:
            same_signature = expected_sig == actual_sig
        if not same_signature:
            drift.add(f"{name}: signature ({expected_sig} != {actual_sig})")
    return drift


@pytest.mark.parametrize(
    ("contract", "implementation"),
    [
        (interfaces.Mailbox, CloudMailbox),
        (interfaces.PhoneNumber, CloudPhoneNumber),
        (interfaces.Credentials, CloudCredentials),
        (interfaces.Credentials, DictCredentials),
        (interfaces.Credentials, EnvCredentials),
        (interfaces.Credentials, FileCredentials),
        (interfaces.Proxy, CloudFixedProxy),
        (interfaces.Proxy, CloudSocks5Proxy),
        (interfaces.Webhooks, CloudWebhooks),
        (interfaces.Tasks, Operator),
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


def test_conformance_detects_sms_return_type_from_implementation_globals():
    class WrongResponse:
        pass

    namespace = {
        "CloudPhoneNumber": CloudPhoneNumber,
        "MessageSendResponse": WrongResponse,
    }
    exec(
        "class WrongPhoneNumber(CloudPhoneNumber):\n"
        '    async def send(self, to: str, text: str) -> "MessageSendResponse": ...',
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

    assert differences(interfaces.Tasks, WrongTasks) == {
        "do: generic bound or constraints"
    }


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
    ("base", "methods"),
    [
        (Mailbox, ("wait_for_code",)),
        (PhoneNumber, ("messages", "send", "wait_for_code")),
    ],
)
def test_resource_abc_declares_coroutines(base, methods):
    for name in methods:
        assert inspect.iscoroutinefunction(getattr(base, name)), name


def test_credentials_metadata_supports_pydantic_action_schema():
    schema = TypeAdapter(list[CredentialMetadata]).json_schema()["$defs"][
        "CredentialMetadata"
    ]
    assert set(schema["properties"]) == {"package", "name", "fields", "source"}
    assert schema["properties"]["source"]["type"] == "string"
    assert set(schema["required"]) == {"package", "name", "fields"}
