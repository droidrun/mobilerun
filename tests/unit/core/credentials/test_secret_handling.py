"""Credential metadata, replay masks and scoped log redaction."""

import asyncio
import io
import logging
from contextvars import copy_context
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.core.credentials import (
    CloudCredentials,
    CredentialPolicy,
    DictCredentials,
)
from mobilerun.errors.cloud import BillingError
from mobilerun.models.credentials import Credential
from mobilerun.utils.credentials.masking import CredentialMasks


def test_credential_mapping_copies_nested_fields_and_keeps_scopes():
    fields = {"username": "fixture-user"}
    records = Credential.from_mapping(
        {"flat": "fixture-password", None: {"general": fields}, "pkg": {"app": fields}}
    )
    fields["username"] = "changed"
    assert records == [
        Credential(None, "flat", {"password": "fixture-password"}),
        Credential(None, "general", {"username": "fixture-user"}),
        Credential("pkg", "app", {"username": "fixture-user"}),
    ]


def test_cloud_credentials_invalid_billing_names_client_operation():
    with pytest.raises(BillingError) as raised:
        CloudCredentials(api_key="offline", billing="invalid")
    assert raised.value.operation == "cloud_client"


def test_cloud_paginated_cached_and_login_key(monkeypatch):

    calls = []

    async def list_page(*, page):
        calls.append(page)
        return SimpleNamespace(
            items=[
                SimpleNamespace(
                    package_name=f"com.app{page}",
                    credential_name="work",
                    fields=[
                        SimpleNamespace(field_type="password", value="private-value")
                    ],
                    source="mobilerun" if page == 1 else "onepassword",
                )
            ],
            pagination=SimpleNamespace(has_next=page < 2),
        )

    async def list_package(package):
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    package_name=package,
                    credential_name="work",
                    fields=[
                        SimpleNamespace(field_type="password", value="private-value")
                    ],
                )
            ]
        )

    client = SimpleNamespace(
        credentials=SimpleNamespace(
            list=list_page, packages=SimpleNamespace(list=list_package)
        ),
        close=AsyncMock(),
    )
    constructor = []

    def make_client(**kwargs):
        constructor.append(kwargs)
        return client

    from mobilerun.clients.cloud.transport import client as transport

    monkeypatch.setattr(transport, "AsyncMobilerun", make_client)
    monkeypatch.setattr(
        transport.LoginStore, "resolve_api_key", lambda self: "fake-login-key"
    )
    provider = CloudCredentials(base_url="https://fake.invalid")

    async def run():
        assert len(await provider.list()) == 2
        assert (await provider.list("com.app2"))[0]["name"] == "work"
        assert "private-value" not in repr(await provider.list())
        await provider.close()

    asyncio.run(run())
    assert calls == [1, 2]
    assert constructor == [
        {"api_key": "fake-login-key", "base_url": "https://fake.invalid"}
    ]


def test_sensitive_extra_fields_and_to_thread_are_redacted():
    from mobilerun.utils.redaction import secret_scope

    secret = "extra-thread-canary"
    stream = io.StringIO()
    logger = logging.getLogger("thirdparty.extra-field-test")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(request)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(logging.WARNING)

    async def run():
        with secret_scope(secret):
            await asyncio.to_thread(
                logger.warning, "request", extra={"request": {"secret": secret}}
            )
            await asyncio.get_running_loop().run_in_executor(
                None,
                copy_context().run,
                partial(logger.warning, "executor", extra={"request": secret}),
            )

    try:
        asyncio.run(run())
    finally:
        logger.removeHandler(handler)
        logger.propagate = True
    assert secret not in stream.getvalue()
    assert "***" in stream.getvalue()


def test_secret_record_factory_chains_and_is_idempotent():
    from mobilerun.utils.redaction import secret_scope

    original = logging.getLogRecordFactory()
    calls = []

    def previous(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    logging.setLogRecordFactory(previous)
    try:
        with secret_scope("factory-canary"):
            installed = logging.getLogRecordFactory()
            with secret_scope("nested"):
                assert logging.getLogRecordFactory() is installed
                record = logging.getLogger("factory-test").makeRecord(
                    "factory-test",
                    logging.INFO,
                    __file__,
                    1,
                    "%s",
                    ("factory-canary",),
                    None,
                )
                assert record.getMessage() == "***"
                assert calls == [True]
    finally:
        logging.setLogRecordFactory(original)


def test_reordered_split_echo_masks_only_bounded_fragments():
    masks = CredentialMasks()
    masks.register("pin", "123456")
    state = {
        "phone_state": {},
        "nodes": [
            {"text": text, "content_description": f"Order 1234; group {echo}"}
            for text, echo in [("123", "456"), ("456", "123")]
        ],
    }
    assert [node["content_description"] for node in masks.snapshot(state)["nodes"]] == [
        "Order 1234; group [secret:pin]"
    ] * 2


def test_split_pin_masks_echoes_without_erasing_description_text():
    masks = CredentialMasks()
    masks.register("pin", "123456")
    state = {
        "phone_state": {},
        "nodes": [
            {"text": p, "content_description": f"Digit group: {p}; done"}
            for p in ("123", "456")
        ],
    }
    for node in masks.snapshot(state)["nodes"]:
        assert node["text"] == "[secret:pin]"
        assert node["content_description"] == "Digit group: [secret:pin]; done"


def snapshot(masks, *texts):
    return masks.snapshot({"phone_state": {}, "nodes": [{"text": t} for t in texts]})


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_overlapping_pin_and_card_mask_outer_span(monkeypatch, reverse, split):
    masks = CredentialMasks()
    masks.register("pin", "4111")
    masks.mask_card_numbers = True
    if reverse:
        rules = tuple(masks._rules())
        monkeypatch.setattr(masks, "_rules", lambda: reversed(rules))
    card = "4111 1111 1111 1111"
    texts = card.split() if split else [card]
    assert [node["text"] for node in snapshot(masks, *texts)["nodes"]] == [
        "[secret:card_number]"
    ] * len(texts)


def test_package_independent_mask_registers_every_matching_field():
    masks = CredentialMasks()
    vault = DictCredentials(
        {p: {"login": {"password": v}} for p, v in [("a", "first"), ("b", "second")]}
    )
    vault.policies = (CredentialPolicy("login", mask_from_start=True),)
    asyncio.run(vault.prepare_masks(masks))
    assert [n["text"] for n in snapshot(masks, "first", "second")["nodes"]] == [
        "[secret:login]"
    ] * 2


def test_nested_mask_scope_restores_outer_masks_after_failure():
    with CredentialMasks.scope() as outer:
        outer.register("outer", "sample-outer")
        with pytest.raises(RuntimeError):
            with CredentialMasks.scope() as inner:
                inner.register("inner", "sample-inner")
                assert CredentialMasks.current.get() is inner
                raise RuntimeError("abort scope")
        assert not inner.active
        assert CredentialMasks.current.get() is outer
        assert snapshot(outer, "sample-outer sample-inner")["nodes"] == [
            {"text": "[secret:outer] sample-inner"}
        ]
    assert CredentialMasks.current.get() is None
    assert not outer.active


def test_masks_preserve_digit_word_boundaries_and_unrelated_label_text():
    masks = CredentialMasks()
    masks.register("pin", "123")
    masks.register("name", "Ann")
    assert snapshot(masks, "Order 1234", "Order 9123")["nodes"] == [
        {"text": "Order 1234"},
        {"text": "Order 9123"},
    ]
    text = "Ann versus Annie: 123 or 1234"
    assert (
        snapshot(masks, text)["nodes"][0]["text"]
        == "[secret:name] versus Annie: [secret:pin] or 1234"
    )
