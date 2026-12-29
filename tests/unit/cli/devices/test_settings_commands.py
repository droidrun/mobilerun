"""Exercise settings through Click and core without a phone or cloud access."""

import json
from collections.abc import Callable
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner, Result
from mobilerun_core import Device

from mobilerun.cli.devices import device
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.devices import FakeDriver, fake_device

CLOUD_ID = "11111111-1111-1111-1111-111111111111"
BASE_URL = "https://cloud.example.invalid/v1"
Trace = list[tuple[str, str, object]]

READS = [
    ("language", [], {"locale": "de-DE"}, "Language: de-DE\n"),
    ("timezone", [], {"timezone": "Europe/Berlin"}, "Timezone: Europe/Berlin\n"),
    ("timezone", [], {"timezone": None}, "Timezone: Not available\n"),
    (
        "location",
        [],
        {"latitude": 52.52, "longitude": 13.405},
        "Location: 52.5200, 13.4050\n",
    ),
    (
        "location",
        ["--json"],
        {"latitude": 52.52, "longitude": 13.405},
        '{"latitude": 52.52, "longitude": 13.405}\n',
    ),
    ("location", [], None, "Location: Not available\n"),
    ("location", ["--json"], None, "null\n"),
]
WRITES = [
    (
        "language",
        ["set", "de-DE"],
        "device.set_locale",
        "POST",
        {"locale": "de-DE"},
        "Language set to de-DE on",
    ),
    (
        "timezone",
        ["set", "Europe/Berlin"],
        "device.set_timezone",
        "POST",
        {"timezone": "Europe/Berlin"},
        "Timezone set to Europe/Berlin on",
    ),
    (
        "location",
        ["set", "52.52", "13.40"],
        "device.set_location",
        "POST",
        {"latitude": 52.52, "longitude": 13.4},
        "Location set to 52.52, 13.4 on",
    ),
    (
        "location",
        ["reset"],
        "device.reset_location",
        "DELETE",
        None,
        "Location reset on",
    ),
]


@pytest.fixture
def cloud_trace(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Trace]:
    """Keep real cloud routing and consent; replace the network transport."""
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-key"
    )

    def install(response: dict[str, object] | None = None) -> Trace:
        calls: Trace = []

        async def send(
            client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
        ) -> httpx.Response:
            assert request.url.host == "cloud.example.invalid"
            path = request.url.path
            prefix = f"/v1/devices/{CLOUD_ID}"
            assert path == prefix or path.startswith(f"{prefix}/")
            if path == prefix:
                assert request.method == "GET"
                return httpx.Response(
                    200, json={"id": CLOUD_ID, "type": "android"}, request=request
                )
            if path == f"{prefix}/capabilities":
                assert request.method == "GET"
                return httpx.Response(
                    200, json={"capabilities": {"browser": False}}, request=request
                )
            calls.append(
                (
                    request.method,
                    path.removeprefix(f"{prefix}/"),
                    json.loads(request.content or b"null"),
                )
            )
            if request.method == "GET":
                return httpx.Response(
                    200,
                    content=json.dumps(response),
                    headers={"content-type": "application/json"},
                    request=request,
                )
            return httpx.Response(204, request=request)

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        return calls

    return install


def invoke(*args: str) -> Result:
    return CliRunner().invoke(device, ["settings", *args], env={"NO_COLOR": "1"})


@pytest.mark.parametrize("setting,flags,response,output", READS)
def test_reads_preserve_output(
    cloud_trace: Callable[..., Trace],
    setting: str,
    flags: list[str],
    response: dict[str, object] | None,
    output: str,
) -> None:
    calls = cloud_trace(response)
    result = invoke(setting, "get", CLOUD_ID, "--base-url", BASE_URL, *flags)
    assert result.exit_code == 0, (result.output, result.exception)
    assert result.stdout == output
    assert result.stderr == ""
    assert calls == [("GET", setting, None)]


@pytest.mark.parametrize("setting,args,operation,method,body,output", WRITES)
@pytest.mark.parametrize(
    "interactive,yes,confirmed,error",
    [
        (False, False, False, "pass --yes"),
        (True, False, False, "not approved"),
        (True, False, True, None),
        (False, True, False, None),
    ],
)
def test_writes_use_one_cli_confirmation(
    cloud_trace: Callable[..., Trace],
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    args: list[str],
    operation: str,
    method: str,
    body: dict[str, object] | None,
    output: str,
    interactive: bool,
    yes: bool,
    confirmed: bool,
    error: str | None,
) -> None:
    calls = cloud_trace()
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)

    async def confirm(message: str, *, default: bool) -> bool:
        assert calls == []
        return confirmed

    prompt = AsyncMock(side_effect=confirm)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    flags = ["--yes"] if yes else []
    result = invoke(setting, *args, CLOUD_ID, "--base-url", BASE_URL, *flags)

    if interactive and not yes:
        label = operation.replace(".", " ").replace("_", " ")
        prompt.assert_awaited_once_with(f"Approve {label}?", default=False)
    else:
        prompt.assert_not_awaited()

    if error:
        assert result.exit_code == 1, (result.output, result.exception)
        assert result.stdout == ""
        assert error in result.stderr
        assert calls == []
        return

    assert result.exit_code == 0, (result.output, result.exception)
    assert result.stdout == f"✓ {output} {CLOUD_ID}\n"
    assert result.stderr == ""
    assert calls == [(method, setting, body)]


@pytest.mark.parametrize(
    "setting,answers,body",
    [
        ("language", {"Locale": "de-DE"}, {"locale": "de-DE"}),
        ("timezone", {"Timezone": "Europe/Berlin"}, {"timezone": "Europe/Berlin"}),
    ],
)
def test_set_prompts_for_missing_operands_after_connecting(
    cloud_trace: Callable[..., Trace],
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    answers: dict[str, str],
    body: dict[str, object],
) -> None:
    calls = cloud_trace()
    connected = False
    from mobilerun_core.domains import CloudDevices

    connect = CloudDevices.get

    async def track_connect(run: CloudDevices, *args, **kwargs):
        nonlocal connected
        phone = await connect(run, *args, **kwargs)
        connected = True
        return phone

    async def answer(label: str) -> str:
        assert connected
        assert not calls
        return answers[label]

    monkeypatch.setattr(CloudDevices, "get", track_connect)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", answer)

    result = invoke(setting, "set", "--device", CLOUD_ID, "--base-url", BASE_URL, "-y")
    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == [("POST", setting, body)]


@pytest.mark.parametrize(
    "args,verb",
    [
        (["language", "get"], "get_locale"),
        (["language", "set", "de-DE"], "set_locale"),
        (["location", "get"], "get_location"),
        (["location", "set", "52.52", "13.40"], "set_location"),
        (["location", "reset"], "reset_location"),
        (["timezone", "get"], "get_timezone"),
        (["timezone", "set", "Europe/Berlin"], "set_timezone"),
    ],
)
def test_unsupported_backend_is_a_cli_error(
    monkeypatch: pytest.MonkeyPatch, args: list[str], verb: str
) -> None:
    driver = FakeDriver(device_id="serial")

    class Factory:
        def __init__(self, **kwargs: object) -> None:
            self.phone = fake_device(driver=driver)

        async def __aenter__(self) -> "Factory":
            return self

        async def __aexit__(self, *exc_info: object) -> None:
            await self.phone.aclose()

        async def get(
            self, identifier: str, *, backend: str, **kwargs: object
        ) -> Device:
            assert (identifier, backend) == ("serial", "local-android-adb")
            return self.phone

    from mobilerun.cli.devices.utils.connection import device as routes

    monkeypatch.setattr(routes, "LocalDevices", Factory)
    monkeypatch.setattr(routes, "Devices", Factory)
    monkeypatch.setenv("MOBILERUN_API_KEY", "test")
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)

    result = invoke(*args, "serial", "--android", "--yes")
    assert result.exit_code == 1, (result.output, result.exception)
    assert result.stdout == ""
    assert result.stderr.startswith(f"Error: {verb!r} is not supported")
    assert "Traceback" not in result.stderr
    assert driver.calls == []
    prompt.assert_not_awaited()


@pytest.mark.parametrize(
    "coordinates,expected",
    [
        (["999", "2"], "Invalid value for 'LATITUDE': 999.0 is not in the range"),
        (["1", "181"], "Invalid value for 'LONGITUDE': 181.0 is not in the range"),
        (["nan", "2"], "Invalid value for 'LATITUDE': must be a finite number"),
    ],
)
def test_location_rejects_bad_coordinates_before_connecting(
    monkeypatch, coordinates, expected
):
    connect = AsyncMock()
    monkeypatch.setattr("mobilerun.cli.devices.base.device.connect_device", connect)

    result = invoke("location", "set", *coordinates, "--device", "serial", "--android")

    assert result.exit_code == 2, result.output
    assert expected in result.stderr
    assert "Traceback" not in result.stderr
    connect.assert_not_awaited()


def test_location_rejects_bad_prompted_coordinate_before_connecting(monkeypatch):
    from mobilerun.cli.base import menu

    connect = AsyncMock()
    monkeypatch.setattr("mobilerun.cli.devices.base.device.connect_device", connect)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda _: "999")

    result = invoke("location", "set", "--device", "serial", "--android")

    assert result.exit_code == 2, result.output
    assert "999.0 is not in the range -90<=x<=90" in result.stderr
    assert "Traceback" not in result.stderr
    connect.assert_not_awaited()


def test_location_accepts_negative_coordinates_without_separator(cloud_trace):
    calls = cloud_trace()

    result = invoke(
        "location",
        "set",
        "-33.86",
        "-151.21",
        "--device",
        CLOUD_ID,
        "--base-url",
        BASE_URL,
        "--yes",
    )

    assert result.exit_code == 0, result.output
    assert calls == [("POST", "location", {"latitude": -33.86, "longitude": -151.21})]
