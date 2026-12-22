from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from mobilerun_sdk import APIStatusError


def conflict(code):
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://fake.invalid")
    )
    return APIStatusError("conflict", response=response, body={"code": code})


def test_cli_create_requires_confirmation_before_create(monkeypatch):
    from click.testing import CliRunner

    from mobilerun.cli.phone_number import number

    purchase = AsyncMock()
    monkeypatch.setattr("mobilerun.cli.phone_number.checkout", purchase)
    result = CliRunner().invoke(number, ["create", "--country", "US"])
    assert result.exit_code != 0
    purchase.assert_not_awaited()


def test_cli_status_uses_borrowed_core_handle(monkeypatch):
    from click.testing import CliRunner

    from mobilerun.cli.phone_number import number

    item = SimpleNamespace(id="n1", state="active", phone_number="+123", device_id=None)
    namespace = SimpleNamespace(connect=AsyncMock(return_value=item))

    class Run:
        async def __aenter__(self):
            return SimpleNamespace(phone_numbers=namespace)

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr("mobilerun.cli.phone_number.AsyncMobilerun", Run)
    result = CliRunner().invoke(number, ["status", "n1", "--json"])
    assert result.exit_code == 0, result.output
    assert '"status": "active"' in result.output
    namespace.connect.assert_awaited_once_with("n1")


def test_cli_create_forwards_only_supplied_fields_to_core(monkeypatch):
    from click.testing import CliRunner

    from mobilerun.cli.phone_number import number

    handle = SimpleNamespace(id="n1", state="active", phone_number="+123")
    create = AsyncMock(return_value=handle)

    class Run:
        async def __aenter__(self):
            return SimpleNamespace(phone_numbers=SimpleNamespace(create=create))

        async def __aexit__(self, *args):
            pass

    async def finish(run, pending, **kwargs):
        return await pending

    monkeypatch.setattr("mobilerun.cli.phone_number.AsyncMobilerun", Run)
    monkeypatch.setattr("mobilerun.cli.phone_number.checkout", finish, raising=False)
    result = CliRunner().invoke(number, ["create", "--yes", "--plan", "rent", "--json"])
    assert result.exit_code == 0, result.output
    create.assert_awaited_once_with(billing_preference="rent")


def test_cli_conflict_does_not_adopt_or_retry(monkeypatch):
    from click.testing import CliRunner

    from mobilerun.cli.phone_number import number

    namespace = SimpleNamespace(
        create=AsyncMock(side_effect=conflict("purchase_in_progress")),
        list=AsyncMock(),
        connect=AsyncMock(),
    )

    class Run:
        async def __aenter__(self):
            return SimpleNamespace(phone_numbers=namespace)

        async def __aexit__(self, *args):
            pass

    async def finish(run, pending, **kwargs):
        return await pending

    monkeypatch.setattr("mobilerun.cli.phone_number.AsyncMobilerun", Run)
    monkeypatch.setattr("mobilerun.cli.phone_number.checkout", finish)
    result = CliRunner().invoke(number, ["create", "--yes", "--country", "US"])
    assert result.exit_code != 0
    namespace.create.assert_awaited_once_with(country="US")
    namespace.list.assert_not_awaited()
    namespace.connect.assert_not_awaited()
