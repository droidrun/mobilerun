import asyncio
import importlib
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from mobilerun.config.settings import Settings
from mobilerun.models import Billing
from mobilerun.utils.timestamps import to_api_timestamp


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2025, 1, 2, tzinfo=timezone.utc), "2025-01-02T00:00:00Z"),
        (
            datetime(2025, 1, 2, 3, tzinfo=timezone(timedelta(hours=2))),
            "2025-01-02T01:00:00Z",
        ),
    ],
    ids=["utc", "offset"],
)
def test_api_timestamp_normalizes_to_utc(value, expected):
    assert to_api_timestamp(value) == expected


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        to_api_timestamp(datetime(2025, 1, 2))


def test_mailbox_wait_for_code_passes_api_timestamp_string():
    from mobilerun.core.mailbox.cloud import CloudMailbox

    async def poll(fetch, **kwargs):
        await fetch(None)
        return "1234"

    with (
        patch(
            "mobilerun.clients.cloud.resources.mailboxes.Mailboxes.otp",
            new_callable=AsyncMock,
        ) as otp,
        patch("mobilerun.core.mailbox.cloud.wait_for_code", side_effect=poll),
    ):
        otp.return_value = None
        assert (
            asyncio.run(CloudMailbox("mailbox-id").wait_for_code(timeout=1)) == "1234"
        )
        otp.assert_awaited_once()
        after = otp.await_args.kwargs["after"]
        assert isinstance(after, str)
        assert after.endswith("Z")


def test_workspace_file_is_an_immutable_value_object() -> None:
    from mobilerun.models import WorkspaceFile

    now = datetime.now(timezone.utc)
    workspace = WorkspaceFile("id", "photo.jpg", "image/jpeg", 12, now)
    assert workspace.name == "photo.jpg"
    assert workspace.size_bytes == 12
    with pytest.raises(FrozenInstanceError):
        workspace.name = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("RunRecord", "recording"),
        ("RunStep", "recording"),
        ("Fingerprint", "recording"),
        ("DeviceInfo", "recording"),
        ("RunKind", "recording"),
        ("RunStatus", "recording"),
        ("Actor", "recording"),
        ("CredentialMetadata", "credentials"),
        ("ExecutionResult", "results"),
        ("WebhookEndpoint", "webhooks"),
        ("PaymentSnapshot", "checkout"),
    ],
)
def test_public_value_model_identity(name: str, module: str) -> None:
    models = importlib.import_module("mobilerun.models")
    home = importlib.import_module(f"mobilerun.models.{module}")
    assert getattr(models, name) is getattr(home, name)


def test_run_schema_serializes_utc_and_round_trips_json_values() -> None:
    from mobilerun.models import DeviceInfo, Fingerprint, RunRecord, RunStep

    t = datetime(2026, 1, 1, 2, tzinfo=timezone(timedelta(hours=2)))
    record = RunRecord(
        schema_version=2,
        run_id="a1",
        kind="recording",
        device=DeviceInfo(platform="android", identifier="local"),
        started_at=t,
    )
    step = RunStep(
        schema_version=2,
        i=1,
        started_at=t,
        finished_at=t + timedelta(seconds=1),
        action="tap",
        args={"point": [0, 5]},
        ok=True,
        by="script",
        after=Fingerprint(app="example", activity=None, elements=("class:Button",)),
    )
    assert record.model_dump(mode="json")["started_at"] == "2026-01-01T00:00:00Z"
    assert record.status == "running"
    assert step.model_dump(mode="json")["started_at"] == "2026-01-01T00:00:00Z"
    assert step.model_dump(mode="json")["finished_at"] == "2026-01-01T00:00:01Z"
    assert RunStep.model_validate_json(step.model_dump_json()) == step
    assert step.action.started_at == step.started_at
    assert step.model_dump_json().count("started_at") == 1


@pytest.mark.parametrize(
    "override", [{"i": 0}, {"started_at": datetime(2026, 1, 1)}, {"by": "other"}]
)
def test_run_step_rejects_invalid_input(override) -> None:
    from mobilerun.models import RunStep

    now = datetime.now(timezone.utc)
    values = dict(
        schema_version=2,
        i=1,
        started_at=now,
        finished_at=now,
        action="tap",
        args={},
        ok=True,
        by="script",
    )
    with pytest.raises(ValidationError):
        RunStep.model_validate(values | override)


def test_billing_setting_is_enum(monkeypatch):
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
    assert Settings().MOBILERUN_BILLING is Billing.PAID
