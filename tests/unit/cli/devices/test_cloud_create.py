"""Offline coverage for cloud phone creation."""

import asyncio
import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import httpx
import pytest
from click.testing import CliRunner

from mobilerun.cli.app import cli
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices.utils import approval
from mobilerun.clients.cloud.transport import client as cloud_transport

create_module = importlib.import_module("mobilerun.cli.devices.cloud.create")


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Fake SDK client: ``create_write`` records each device-create request."""
    run = Mock()
    run.__aenter__ = AsyncMock(return_value=run)
    run.__aexit__ = AsyncMock(return_value=None)
    run.create_write = AsyncMock(return_value=SimpleNamespace(id="phone-1"))
    run.devices.wait_ready = AsyncMock(
        return_value=SimpleNamespace(id="phone-1", name="Test", state="ready")
    )
    run.with_options.return_value.devices.create = run.create_write
    monkeypatch.setattr(
        create_module, "cloud_client", Mock(side_effect=lambda **kwargs: run)
    )
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "key"
    )
    return run


def test_create_is_listed_in_cloud_help() -> None:
    result = CliRunner().invoke(cli, ["device", "cloud", "--help"])
    assert result.exit_code == 0
    assert "create" in result.output


def test_cloud_menu_explains_reboot_does_not_start_stopped_phone() -> None:
    from mobilerun.cli.devices.cloud import cloud

    ctx = click.Context(cloud)
    hints = {item.value: item.hint for item in cloud.menu_choices(ctx)}
    assert "resume" in hints["reboot"]
    assert "stopped" in hints["reboot"]


def test_create_json_maps_options(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "device",
            "cloud",
            "create",
            "--name",
            "Test",
            "--plan",
            "minute",
            "--proxy",
            "proxy-1",
            "--yes",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": "phone-1",
        "name": "Test",
        "state": "ready",
    }
    kwargs = fake_run.create_write.await_args.kwargs
    assert kwargs.pop("idempotency_key")
    assert kwargs == {
        "proxy": {"connect": {"id": "proxy-1"}},
        "name": "Test",
        "billing": "minute",
    }
    fake_run.with_options.assert_called_once_with(max_retries=0)
    fake_run.devices.wait_ready.assert_awaited_once_with("phone-1", timeout=300.0)


def test_create_sends_every_option_as_the_sdk_request(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "device", "cloud", "create", "--proxy", "proxy-1", "--yes",
            "--device-type", "ios_phone", "--country", "de", "--locale", "de-DE",
            "--timezone", "Europe/Berlin", "--android-version", "14",
            "--app", "com.a", "--app", "com.b", "--ready-timeout", "42",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    kwargs = fake_run.create_write.await_args.kwargs
    assert kwargs.pop("idempotency_key")
    assert kwargs == {
        "device_type": "ios_phone",
        "proxy": {"connect": {"id": "proxy-1"}},
        "body_country": "de",
        "locale": "de-DE",
        "timezone": "Europe/Berlin",
        "android_version": 14,
        "apps": ["com.a", "com.b"],
    }
    fake_run.devices.wait_ready.assert_awaited_once_with("phone-1", timeout=42.0)


def test_create_requires_approval(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1"]
    )
    assert result.exit_code == 1 and "--yes" in result.stderr
    fake_run.create_write.assert_not_awaited()


def test_create_json_keeps_approval_output_off_stdout(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(approval, "is_interactive", lambda: True)

    async def confirm(*args: object, **kwargs: object) -> bool:
        print("Approval prompt")
        return True

    monkeypatch.setattr(approval, "confirm_prompt_async", confirm)
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "phone-1"
    assert "Approval prompt" in result.stderr


def test_declined_create_does_not_create(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "proxy-1"]
    )
    assert result.exit_code == 1
    prompt.assert_awaited_once_with(
        "Approve device create cloud?\nPhone time uses included credits first, then prepaid credits and permitted paid overage.",
        default=True,
    )
    fake_run.create_write.assert_not_awaited()


def test_missing_proxy_noninteractive(fake_run: Mock) -> None:
    result = CliRunner().invoke(cli, ["device", "cloud", "create", "--yes"])
    assert result.exit_code != 0 and "--proxy" in result.stderr
    fake_run.create_write.assert_not_awaited()


@pytest.mark.parametrize("found", [True, False])
def test_interactive_proxy_picker(
    fake_run: Mock, monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    module = create_module
    monkeypatch.setattr(module, "is_interactive", lambda: True)
    monkeypatch.setattr(
        module.choices,
        "proxies",
        lambda ctx, *, usable_only: (
            [SelectChoice("proxy-1", "proxy-1")] if found and usable_only else []
        ),
    )
    picker = AsyncMock(return_value="proxy-1")
    monkeypatch.setattr(module, "select_prompt_async", picker)
    result = CliRunner().invoke(cli, ["device", "cloud", "create", "--yes"])
    if found:
        assert result.exit_code == 0, result.output
        picker.assert_awaited_once()
        assert fake_run.create_write.await_args.kwargs["proxy"] == {
            "connect": {"id": "proxy-1"}
        }
    else:
        assert (
            result.exit_code != 0
            and "No Connect proxy found. Create one first: mobilerun proxy create --country de"
            in result.stderr
        )
        picker.assert_not_awaited()


CREATE_ARGS = ["device", "cloud", "create", "--proxy", "proxy-1", "--yes"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--template", "base", "--app", "com.a"], "--template cannot be combined"),
        (["--template", "base", "--android-version", "14"], "--template cannot"),
        (["--name", "  "], "--name must not be empty"),
        (["--locale", " "], "--locale must not be empty"),
        (["--country", "deu"], "two-letter country code"),
        (["--app", " "], "--app must not be empty"),
        (["--ready-timeout", "inf"], "--ready-timeout must be a finite number"),
    ],
)
def test_invalid_options_never_reach_the_create(
    fake_run: Mock, extra: list[str], message: str
) -> None:
    result = CliRunner().invoke(cli, [*CREATE_ARGS, *extra])
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    fake_run.create_write.assert_not_awaited()


def test_invalid_proxy_id_never_reaches_the_create(fake_run: Mock) -> None:
    result = CliRunner().invoke(
        cli, ["device", "cloud", "create", "--proxy", "bad id!", "--yes"]
    )
    assert result.exit_code == 2, result.output
    assert "--proxy must be a Connect proxy ID" in result.stderr
    fake_run.create_write.assert_not_awaited()


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (
            SimpleNamespace(id="phone-1", name="Test", state="running"),
            "did not report the device as ready",
        ),
        (
            SimpleNamespace(id="phone-2", name="Test", state="ready"),
            "different device ID",
        ),
    ],
)
def test_success_needs_the_same_id_in_state_ready(
    fake_run: Mock, record: SimpleNamespace, message: str
) -> None:
    fake_run.devices.wait_ready = AsyncMock(return_value=record)
    result = CliRunner().invoke(cli, [*CREATE_ARGS, "--json"])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert message in result.stderr
    assert "Cloud creation kept device phone-1" in result.stderr
    assert fake_run.create_write.await_count == 1


def test_wait_failure_shows_the_kept_id_without_a_second_create(
    fake_run: Mock,
) -> None:
    fake_run.devices.wait_ready = AsyncMock(side_effect=httpx.ConnectError("offline"))
    result = CliRunner().invoke(cli, CREATE_ARGS)
    assert result.exit_code == 1, result.output
    assert "Cloud creation kept device phone-1" in result.stderr
    assert fake_run.create_write.await_count == 1


def test_mapped_create_error_shows_the_request_key(fake_run: Mock) -> None:
    fake_run.create_write.side_effect = httpx.ConnectError("offline")
    result = CliRunner().invoke(cli, CREATE_ARGS)
    assert result.exit_code == 1, result.output
    key = fake_run.create_write.await_args.kwargs["idempotency_key"]
    assert f"Cloud create outcome unknown; request key {key}" in result.stderr


def cancelling_client(fake_run: Mock, create_result: object) -> list[str]:
    """Cancel the command task right after the create is dispatched."""
    seen: list[str] = []
    outer: list[asyncio.Task] = []

    async def enter(*_: object) -> Mock:
        outer.append(asyncio.current_task())
        return fake_run

    async def create(**kwargs: object) -> object:
        seen.append(str(kwargs["idempotency_key"]))
        outer[0].cancel()
        await asyncio.sleep(0)
        if isinstance(create_result, BaseException):
            raise create_result
        return create_result

    fake_run.__aenter__ = enter
    fake_run.create_write.side_effect = create
    return seen


def test_cancel_after_dispatch_prints_the_retained_id(
    fake_run: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    cancelling_client(fake_run, SimpleNamespace(id="phone-1"))
    with pytest.raises(asyncio.CancelledError):
        create_module.create.main(CREATE_ARGS[3:], standalone_mode=False)
    assert "Cloud create was interrupted; device phone-1 was created and kept" in (
        capsys.readouterr().err
    )
    assert fake_run.create_write.await_count == 1
    fake_run.devices.wait_ready.assert_not_awaited()


def test_cancel_with_an_unknown_outcome_prints_the_request_key(
    fake_run: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = cancelling_client(fake_run, httpx.ConnectError("lost"))
    with pytest.raises(asyncio.CancelledError):
        create_module.create.main(CREATE_ARGS[3:], standalone_mode=False)
    assert (
        f"Cloud create outcome unknown; request key {seen[0]}"
        in capsys.readouterr().err
    )
    assert fake_run.create_write.await_count == 1
