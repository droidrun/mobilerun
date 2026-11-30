"""Error hierarchy, safe diagnostics and typed cloud failures."""

import ast
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud import mailboxes, numbers
from mobilerun.errors import (
    BillingError,
    CloudConflict,
    CloudServiceUnavailable,
    CredentialFieldNotFound,
    ExpectationInconclusive,
)
from mobilerun.errors.base import CloudError, DeviceError, MobilerunError, is_value_safe
from mobilerun.models.billing import Billing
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
        "SandboxNotImplemented",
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


def test_free_text_cloud_error_is_not_value_safe():
    assert not is_value_safe(CloudServiceUnavailable("PRIVATE-CANARY"))


def test_value_safety_requires_a_framework_error_contract():
    assert is_value_safe(CredentialFieldNotFound("Credential field not found"))
    assert not is_value_safe(RuntimeError("PRIVATE-CANARY"))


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
        asyncio.run(
            numbers.Numbers(billing=Billing.NO_COMMERCE, client=sdk).messages(
                "number-id"
            )
        )
    error = caught.value
    assert is_value_safe(error)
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
    assert error.value_safe
    assert error.status == error.detail == error.operation == canary
    assert canary not in str(error)
    assert "invalid/value" not in str(error)
    assert not CloudError(canary).value_safe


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


@pytest.mark.parametrize("bypass", ["str", "repr", "init", "args", "opted_str"])
def test_cloud_rendering_bypasses_are_not_value_safe(bypass):
    canary = "RENDER-PRIVATE-CANARY"

    class CustomString(CloudServiceUnavailable):
        def __str__(self):
            return self.detail

    class CustomRepr(CloudServiceUnavailable):
        def __repr__(self):
            return self.detail

    class CustomInit(CloudServiceUnavailable):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    class OptedString(CustomString):
        safe_rendering = True

        def __str__(self):
            return self.detail

    error_type = {
        "str": CustomString,
        "repr": CustomRepr,
        "init": CustomInit,
        "args": CloudServiceUnavailable,
        "opted_str": OptedString,
    }[bypass]
    original = error_type(status=503, detail=canary)

    if bypass == "args":
        original.args = (canary,)
        assert canary not in str(original)
    assert not is_value_safe(original)


def test_private_cloud_message_is_write_once():
    original = CloudServiceUnavailable(status=503)
    message = str(original)
    original.args = ("mutated",)
    assert str(original) == message
    with pytest.raises(AttributeError):
        original._CloudError__safe_message = "mutated"
    with pytest.raises(AttributeError):
        del original._CloudError__safe_message


@pytest.mark.parametrize(
    "contract", ["stock", "inherited", "explicit", "payment", "purchase"]
)
def test_audited_or_explicit_safe_rendering_is_value_safe(contract):
    from mobilerun.errors import PaymentRequired, PurchaseInProgress
    from mobilerun.models.checkout import Checkout

    class Inherited(CloudServiceUnavailable):
        pass

    class Explicit(CloudServiceUnavailable):
        safe_rendering = True

        def __init__(self):
            super().__init__(status=503)

        def __str__(self):
            return super().__str__()

    async def resume(timeout):
        return None

    checkout = Checkout("https://example.invalid/checkout", None, "number", "id")
    original = {
        "stock": lambda: CloudServiceUnavailable(status=503),
        "inherited": lambda: Inherited(status=503),
        "explicit": Explicit,
        "payment": lambda: PaymentRequired(checkout, resume),
        "purchase": lambda: PurchaseInProgress("id", checkout),
    }[contract]()

    assert is_value_safe(original)


def test_computed_hint_is_never_trusted():
    canary = "HINT-PRIVATE-CANARY"

    class ComputedHint(CloudServiceUnavailable):
        @property
        def _hint(self):
            return str(self.detail)

    assert not is_value_safe(ComputedHint(status=503, detail=canary))


@pytest.mark.parametrize(
    "addition",
    [
        "method",
        "property",
        "classmethod",
        "staticmethod",
        "descriptor",
        "getattribute",
        "getattr",
        "args",
        "mutable_data",
        "nested_behavior",
    ],
)
def test_extra_subclass_behavior_is_untrusted(addition):
    def extra(self):
        return "not-rendering-related"

    class Descriptor:
        def __get__(self, instance, owner):
            return "not-rendering-related"

    attrs = {
        "method": {"extra": extra},
        "property": {"extra": property(extra)},
        "classmethod": {"extra": classmethod(extra)},
        "staticmethod": {"extra": staticmethod(extra)},
        "descriptor": {"extra": Descriptor()},
        "mutable_data": {"extra": ["not-a-constant"]},
        "nested_behavior": {"extra": ("constant", (extra,))},
        "getattribute": {
            "__getattribute__": lambda self, name: object.__getattribute__(self, name)
        },
        "getattr": {"__getattr__": lambda self, name: None},
        "args": {"args": property(lambda self: (CloudError.__str__(self),))},
    }[addition]
    custom = type("ExtraBehavior", (CloudServiceUnavailable,), attrs)
    assert not is_value_safe(custom(status=503))


@pytest.mark.parametrize(
    "attrs",
    [
        {"retryable": True},
        {"extra": "static-constant"},
        {"metadata": ("retry", (1, 2.5, False, None), frozenset({"safe"}))},
        {"__slots__": ()},
        {"__annotations__": {"retryable": bool}, "retryable": True},
    ],
)
def test_plain_constant_subclasses_are_value_safe(attrs):
    custom = type("ConstantData", (CloudServiceUnavailable,), attrs)
    assert is_value_safe(custom(status=503))


@pytest.mark.parametrize("parent_behavior", [False, True])
def test_explicit_opt_in_only_vouches_for_its_own_class(parent_behavior):
    attrs = {"retryable": True}
    if parent_behavior:
        attrs["retry"] = lambda self: None
    parent = type("Parent", (CloudServiceUnavailable,), attrs)

    class OptedIn(parent):
        safe_rendering = True

        def retry(self):
            return None

    assert is_value_safe(OptedIn(status=503)) is (not parent_behavior)


def test_static_classvar_hint_is_allowed_and_not_read_from_instance():
    from typing import ClassVar

    class StaticHint(CloudServiceUnavailable):
        _hint: ClassVar[str] = "Wait for the service to recover."

    original = StaticHint(status=503)
    assert "Wait for the service to recover." in str(original)

    assert is_value_safe(original)


def test_mro_does_not_hide_behavior_after_the_cloud_base():
    class Behavior:
        def unrelated(self):
            return None

    class Mixed(CloudServiceUnavailable, Behavior):
        pass

    assert not is_value_safe(Mixed(status=503))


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
        BillingError if code == "included_capacity_unavailable" else CloudConflict
    ) as caught:
        if module is numbers:
            asyncio.run(
                numbers.Numbers(billing=Billing.PAID, client=sdk).create(country="US")
            )
        else:
            asyncio.run(module.Mailboxes(billing=Billing.PAID, client=sdk).create())
    assert is_value_safe(caught.value)
    if code == "included_capacity_unavailable":
        assert f"No included {plural} left" in str(caught.value)
        if resource == "numbers":
            assert "No included phone numbers left for US." in str(caught.value)
        assert 'plan="auto"' in str(caught.value)
        assert 'plan="rent"' in str(caught.value)
        assert 'billing="paid"' in str(caught.value)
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
    assert is_value_safe(error)
    assert error.country == expected
    assert (f"for {expected}." if expected else "for the requested country.") in str(
        error
    )
    assert "PRIVATE-CANARY" not in str(error)


def test_capacity_country_from_client_never_renders_arbitrary_text():
    request = httpx.Request("POST", "https://example.test")
    error = APIStatusError(
        "PRIVATE-BACKEND",
        response=httpx.Response(409, request=request),
        body={"code": "included_capacity_unavailable"},
    )
    sdk = SimpleNamespace(numbers=SimpleNamespace(create=AsyncMock(side_effect=error)))
    with pytest.raises(BillingError) as caught:
        asyncio.run(
            numbers.Numbers(billing=Billing.INCLUDED, client=sdk).create(
                country="PRIVATE-COUNTRY"
            )
        )
    assert is_value_safe(caught.value)
    assert "PRIVATE" not in str(caught.value)


def test_capacity_error_rejects_unknown_resource_without_echoing_it():
    from mobilerun.errors import IncludedCapacityUnavailable

    with pytest.raises(ValueError) as caught:
        IncludedCapacityUnavailable("PRIVATE-RESOURCE")
    assert "PRIVATE" not in str(caught.value)
