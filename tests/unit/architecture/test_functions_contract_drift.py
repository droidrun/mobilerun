"""Compare real service declarations without calling devices or cloud APIs."""

import asyncio
import inspect
from importlib import import_module
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import AsyncDevice, ProxyStatus
from pydantic import TypeAdapter

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.mailbox import CloudMailbox, Mailbox
from mobilerun.core.operator.base import Operator
from mobilerun.core.phone_number import PhoneNumber
from mobilerun.models import CredentialMetadata, ExecutionResult

SERVICE_MEMBERS = {
    "Credentials": {"list", "type_secret", "requires_approval"},
    "Mailbox": {"address", "wait_for_code"},
    "PhoneNumber": {
        "id",
        "phone_number",
        "device_id",
        "messages",
        "send",
        "wait_for_code",
    },
    "Tasks": {"do"},
}


def signature(method):
    # Compare the public call shape without decorator wrappers or annotations.
    sig = inspect.signature(inspect.unwrap(method))
    return sig.replace(
        return_annotation=inspect.Signature.empty,
        parameters=[
            p.replace(annotation=inspect.Parameter.empty)
            for p in sig.parameters.values()
        ],
    )


def differences(contract, implementation, members):
    drift = set()
    for name in members:
        expected = inspect.getattr_static(contract, name)
        actual = inspect.getattr_static(implementation, name, None)
        if actual is None:
            drift.add(f"{name}: missing")
        elif isinstance(expected, property):
            if not isinstance(actual, property) or actual.fset is not None:
                drift.add(f"{name}: not a read-only property")
            elif signature(actual.fget) != signature(expected.fget):
                drift.add(f"{name}: property signature")
        elif not inspect.isfunction(actual):
            drift.add(f"{name}: not an instance method")
        else:
            if inspect.iscoroutinefunction(actual) != inspect.iscoroutinefunction(
                expected
            ):
                drift.add(f"{name}: async-ness")
            if signature(actual) != signature(expected):
                drift.add(f"{name}: signature")
    return drift


def test_credentials_metadata_supports_pydantic_action_schema():
    schema = TypeAdapter(list[CredentialMetadata]).json_schema()["$defs"][
        "CredentialMetadata"
    ]
    assert set(schema["properties"]) == {"package", "name", "fields", "source"}
    assert schema["properties"]["source"]["type"] == "string"
    assert set(schema["required"]) == {
        "package",
        "name",
        "fields",
    }


def optional_functions_module(suffix):
    name = f"mobilerun_functions.{suffix}"
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name is not None and (
            error.name == name or name.startswith(error.name + ".")
        ):
            return None
        raise


def mailbox_length_drift(adapter, monkeypatch):
    response = SimpleNamespace(data=SimpleNamespace(code="123456"))
    base_otp = AsyncMock(return_value=response)
    monkeypatch.setattr("mobilerun.clients.cloud.mailboxes.Mailboxes.otp", base_otp)
    sdk_otp = AsyncMock(
        return_value=SimpleNamespace(
            status_code=200, parse=AsyncMock(return_value=response)
        )
    )
    sdk = SimpleNamespace(
        mailboxes=SimpleNamespace(with_raw_response=SimpleNamespace(otp=sdk_otp))
    )
    mailbox = adapter(sdk, "mailbox-id", None)
    wait = inspect.unwrap(CloudMailbox.wait_for_code)

    async def read_codes():
        assert await wait(CloudMailbox("mailbox-id")) == "123456"
        assert await mailbox.wait_for_code() == "123456"

    asyncio.run(read_codes())
    limits = ("min_length", "max_length")
    return tuple(base_otp.await_args.kwargs.get(k) for k in limits) != tuple(
        sdk_otp.await_args.kwargs.get(k) for k in limits
    )


def return_type(method):
    raw = inspect.unwrap(method)
    return get_type_hints(
        raw,
        globalns={
            "AsyncDevice": AsyncDevice,
            "ProxyStatus": ProxyStatus,
            **raw.__globals__,
        },
    ).get("return")


# The published 0.1.0 wheel predates the service bindings in the source audit.
# An added service changes the exact baseline; do not silently bless its drift.
# Each difference is tracked in https://linear.app/droidrun/issue/DRO-4149.
KNOWN_FUNCTIONS_DRIFT = {
    "Credentials: missing service",  # DRO-4149
    "Mailbox: missing service",  # DRO-4149
    "PhoneNumber: missing service",  # DRO-4149
    "Tasks: missing service",  # DRO-4149
    "ExecutionResult: missing model",  # DRO-4149
}


def test_functions_drift_matches_installed_baseline(monkeypatch):
    functions = pytest.importorskip("mobilerun_functions")
    bindings = optional_functions_module("bindings")
    results = optional_functions_module("results")
    adapters = {
        "Credentials": (CredentialProvider, "credentials", ("CredentialsAdapter",)),
        "Mailbox": (Mailbox, "resources", ("MailboxAdapter",)),
        "Tasks": (Operator, "tasks", ("CloudTasks", "RunTasks")),
        "PhoneNumber": (PhoneNumber, "resources", ("PhoneNumberAdapter",)),
    }
    drift = set()
    for name, (contract, module, class_names) in adapters.items():
        implementations = {
            cls
            for cls in (getattr(functions, name, None), getattr(bindings, name, None))
            if cls is not None
        }
        adapter_module = optional_functions_module(f"_adapters.{module}")
        implementations.update(
            cls
            for class_name in class_names
            if (cls := getattr(adapter_module, class_name, None)) is not None
        )
        if not implementations:
            drift.add(f"{name}: missing service")
            continue
        for implementation in implementations:
            prefix = f"{name}.{implementation.__name__}"
            drift.update(
                f"{prefix}.{entry}"
                for entry in differences(
                    contract, implementation, SERVICE_MEMBERS[name]
                )
            )
            method = "list" if name == "Credentials" else None
            if (
                method
                and hasattr(implementation, method)
                and return_type(getattr(implementation, method))
                != return_type(getattr(contract, method))
            ):
                drift.add(f"{prefix}.{method}: return type")
            if implementation.__name__ == "MailboxAdapter" and mailbox_length_drift(
                implementation, monkeypatch
            ):
                drift.add(f"{prefix}.wait_for_code: OTP length limits")

    result = getattr(
        results, "ExecutionResult", getattr(functions, "ExecutionResult", None)
    )
    if result is None:
        drift.add("ExecutionResult: missing model")
    elif result is not ExecutionResult:
        drift.add("ExecutionResult: distinct model")
    assert drift == KNOWN_FUNCTIONS_DRIFT
