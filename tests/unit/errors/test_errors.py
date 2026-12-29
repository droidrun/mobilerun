"""Error hierarchy, safe diagnostics and typed cloud failures."""

import ast
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.resources import mailboxes, numbers
from mobilerun.errors import (
    CloudConflict,
    CloudServiceUnavailable,
    CredentialNotFoundError,
    ExpectationInconclusive,
    IncludedCapacityUnavailable,
)
from mobilerun.errors.base import CloudError, DeviceError, MobilerunError
from tests.support.paths import REPO_ROOT


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("mobilerun.errors.credentials", "CredentialNotFoundError"),
        ("mobilerun.errors.device", "DeviceAuthError"),
        ("mobilerun.errors.operators", "ExpectationFailed"),
        ("mobilerun.errors.cloud", "InvalidAPIKeyError"),
        ("mobilerun.errors.operators", "OperatorNotAvailable"),
        ("mobilerun.errors.operators", "OperatorNotSupported"),
        ("mobilerun.macro.errors", "MacroMismatch"),
        ("mobilerun.errors.config", "OutdatedConfigError"),
    ],
)
def test_errors_share_root(module, name):
    assert issubclass(getattr(importlib.import_module(module), name), MobilerunError)


def test_missing_credential_message_has_no_added_quotes():
    assert str(CredentialNotFoundError("Credential 'example' is missing")) == (
        "Credential 'example' is missing"
    )


def test_invalid_values_raise_typed_errors():
    from mobilerun.errors import CredentialFormatError
    from mobilerun.models.credentials import Credential

    assert issubclass(CredentialFormatError, ValueError)
    with pytest.raises(CredentialFormatError):
        Credential.from_mapping({"app": 123})


def test_error_classes_discovered_by_ast_share_root():
    root = REPO_ROOT / "mobilerun"
    named_errors = {
        "ExpectationFailed",
        "ExpectationInconclusive",
        "OperatorNotAvailable",
        "OperatorNotSupported",
        "MacroMismatch",
    }
    for path in root.rglob("*.py"):
        if path.name == "__init__.py" or "clients/cloud" in str(path):
            continue
        module = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name.startswith("Cloud") or node.name == "MobilerunError":
                continue
            if node.name.endswith("Error") or node.name in named_errors:
                cls = getattr(importlib.import_module(module), node.name)
                if issubclass(cls, BaseException):
                    assert issubclass(cls, MobilerunError), f"{module}.{node.name}"


def test_inconclusive_verdict_keeps_sensitive_details_out_of_message():
    task = SimpleNamespace(answer="secret-model-output")
    error = ExpectationInconclusive("secret-instruction", task)
    assert "secret" not in str(error)
    assert error.condition == "secret-instruction"
    assert error.task is task
    assert isinstance(error, DeviceError)


def test_number_messages_renders_only_safe_sdk_diagnostics():
    canary = "SDK-PRIVATE-CANARY"
    request = httpx.Request("GET", "https://example.invalid/numbers")
    response = httpx.Response(
        503, request=request, headers={"x-request-id": "support-id"}
    )
    original = APIStatusError(canary, response=response, body={"detail": canary})
    sdk = SimpleNamespace(
        numbers=SimpleNamespace(
            messages=SimpleNamespace(list=AsyncMock(side_effect=original))
        )
    )

    with pytest.raises(CloudServiceUnavailable) as caught:
        asyncio.run(numbers.Numbers(client=sdk).messages("number-id"))
    error = caught.value
    assert error.status == 503
    assert error.operation == "List SMS messages"
    assert error.request_id is None and "support-id" not in str(error)
    assert canary not in str(error) + repr(error)
    sdk.numbers.messages.list.assert_awaited_once()


def test_typed_cloud_fields_do_not_render_arbitrary_labels_or_status():
    canary = "FIELD-PRIVATE-CANARY"
    error = CloudError(
        operation=canary, status=canary, detail=canary, request_id="invalid/value"
    )
    assert error.status == error.detail == error.operation == canary
    assert canary not in str(error)
    assert "invalid/value" not in str(error)


def test_unknown_cloud_error_code_is_rejected():
    with pytest.raises(TypeError, match="Unknown cloud error code"):
        CloudError(code="unknown")


@pytest.mark.parametrize(
    "operation",
    [
        "Retrieve cloud phone location",
        "Retrieve cloud phone language",
        "Retrieve cloud phone timezone",
        "Release proxy",
    ],
)
def test_new_cloud_operation_labels_are_retained(operation):
    assert str(CloudError(operation=operation, status=503)).startswith(
        f"{operation} failed (HTTP 503)."
    )


def test_private_cloud_message_is_write_once():
    original = CloudServiceUnavailable(status=503)
    message = str(original)
    original.args = ("mutated",)
    assert str(original) == message
    with pytest.raises(AttributeError):
        original._CloudError__safe_message = "mutated"
    with pytest.raises(AttributeError):
        del original._CloudError__safe_message


def test_static_classvar_hint_is_allowed_and_not_read_from_instance():
    from typing import ClassVar

    class StaticHint(CloudServiceUnavailable):
        _hint: ClassVar[str] = "Wait for the service to recover."

    original = StaticHint(status=503)
    assert "Wait for the service to recover." in str(original)


@pytest.mark.parametrize(
    "module,resource,plural",
    [(numbers, "numbers", "phone numbers"), (mailboxes, "mailboxes", "mailboxes")],
)
@pytest.mark.parametrize("code", ["included_capacity_unavailable", "other_conflict"])
def test_create_capacity_conflict(module, resource, plural, code):
    request = httpx.Request("POST", "https://example.test")
    response = httpx.Response(409, request=request)
    error = APIStatusError("conflict", response=response, body={"code": code})
    sdk = SimpleNamespace(
        **{resource: SimpleNamespace(create=AsyncMock(side_effect=error))}
    )
    with pytest.raises(
        IncludedCapacityUnavailable
        if code == "included_capacity_unavailable"
        else CloudConflict
    ) as caught:
        if module is numbers:
            asyncio.run(numbers.Numbers(client=sdk).create(country="US"))
        else:
            asyncio.run(module.Mailboxes(client=sdk).create())
    if code == "included_capacity_unavailable":
        assert f"No included {plural} left" in str(caught.value)
        if resource == "numbers":
            assert "No included phone numbers left for US." in str(caught.value)
        assert 'billing_preference="included"' in str(caught.value)
        assert 'billing_preference="rent"' in str(caught.value)
    else:
        assert "Wait for the current operation" in str(caught.value)


@pytest.mark.parametrize(
    "country,expected",
    [
        ("us", "US"),
        ("gB", "GB"),
        ("US", "US"),
        ("PRIVATE-CANARY", None),
        ("UＳ", None),
        ("ß", None),
        (" US ", None),
        (123, None),
        (None, None),
    ],
)
def test_capacity_country_is_validated_before_rendering(country, expected):
    from mobilerun.errors import IncludedCapacityUnavailable

    error = IncludedCapacityUnavailable("number", country=country)
    assert error.country == expected
    assert (f"for {expected}." if expected else "for the requested country.") in str(
        error
    )
    assert "PRIVATE-CANARY" not in str(error)


def test_capacity_country_from_client_never_renders_arbitrary_text():
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://example.test")
    )
    create = AsyncMock(
        side_effect=APIStatusError(
            "conflict",
            response=response,
            body={"code": "included_capacity_unavailable"},
        )
    )
    sdk = SimpleNamespace(numbers=SimpleNamespace(create=create))
    with pytest.raises(IncludedCapacityUnavailable) as caught:
        asyncio.run(numbers.Numbers(client=sdk).create(country="PRIVATE-COUNTRY"))
    create.assert_awaited_once()
    assert "PRIVATE" not in str(caught.value)


def test_capacity_error_rejects_unknown_resource_without_echoing_it():
    from mobilerun.errors import IncludedCapacityUnavailable

    with pytest.raises(ValueError) as caught:
        IncludedCapacityUnavailable("PRIVATE-RESOURCE")
    assert "PRIVATE" not in str(caught.value)
