import json
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core.models.webhooks import WebhookEndpoint, WebhookRegistration
from mobilerun_sdk import (
    BadRequestError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    UnprocessableEntityError,
)

from mobilerun.cli.app import cli
from tests.support.async_listing import listing_mock

URL = (
    "https://example.invalid:8443/path?token=private-token&opaque-sentinel&other=value"
)
SECRET = "test-only-signature"
ID = "0b177bf3-abda-4746-a7bc-559924eb9436"
USAGE = "Use it as endpointId in a flow's webhooks.send step."


def invoke(*args, **kwargs):
    return CliRunner().invoke(cli, ["webhook", *args], **kwargs)


def test_webhook_group():
    result = invoke("--help")
    assert result.exit_code == 0
    assert "register" in result.output


@pytest.fixture
def hooks(monkeypatch):
    from mobilerun_core.config import DEFAULT_WEBHOOK_EVENT

    import mobilerun.cli.webhook as group

    endpoint = WebhookEndpoint(
        ID,
        "http",
        URL,
        "ACTIVE",
        "healthy",
        (DEFAULT_WEBHOOK_EVENT,),
    )
    fake = AsyncMock()
    fake.find_by_url.return_value = None
    fake.connect.return_value = endpoint
    fake.create.return_value = WebhookRegistration(endpoint, SECRET)
    fake.list = listing_mock([endpoint])
    fake.ping.return_value = (True, 200)
    run = AsyncMock()
    run.__aenter__.return_value = run
    run.webhooks = fake
    monkeypatch.setattr(group, "AsyncMobilerun", lambda: run, raising=False)
    return fake


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_register_then_duplicate(hooks, flags):
    hooks.create.return_value = WebhookRegistration(
        replace(
            hooks.connect.return_value,
            event_types=("workflow.step.emit", "sms.received"),
        ),
        SECRET,
    )
    args = [
        "register",
        URL,
        "--event-type",
        "workflow.step.emit",
        "--event-type",
        "sms.received",
        *flags,
    ]
    result = invoke(*args)
    assert result.exit_code == 0
    assert result.output.count(SECRET) == 1
    assert "store" in result.output.lower()
    if flags:
        assert json.loads(result.stdout)["secret"] == SECRET
        assert json.loads(result.stdout)["url"] == URL
    hooks.create.assert_awaited_once_with(
        url=URL, event_types=("workflow.step.emit", "sms.received")
    )
    hooks.find_by_url.return_value = hooks.create.return_value.endpoint
    result = invoke(*args)
    assert result.exit_code == 0 and ID in result.output
    assert "already" in result.output.lower()
    assert USAGE in result.output
    assert SECRET not in result.output
    if flags:
        assert json.loads(result.stdout)["url"] == URL
    assert hooks.create.await_count == 1


@pytest.mark.parametrize(
    "args",
    [
        ("register",),
        ("get",),
        ("ping",),
        ("delete", "--yes"),
    ],
)
def test_missing_input(hooks, args):
    assert invoke(*args).exit_code == 2
    hooks.create.assert_not_awaited()
    hooks.delete.assert_not_awaited()


@pytest.mark.parametrize("command", ["list", "get"])
def test_read_shows_destination_and_omits_signing_secret(hooks, command):
    args = [command] if command == "list" else [command, ID]
    result = invoke(*args, "--json")
    assert result.exit_code == 0
    assert SECRET not in result.output
    assert "healthy" in result.output
    data = json.loads(result.stdout)
    row = data[0] if command == "list" else data
    assert row["id"] == ID and "secret" not in row
    assert row["url"] == URL
    human = invoke(*args)
    assert human.exit_code == 0 and SECRET not in human.output
    assert all(
        label in human.output for label in ("ID", "URL", "Events", "State", "Health")
    )


def test_delete_requires_confirmation(hooks, monkeypatch):
    import mobilerun.cli.webhook as group

    assert invoke("delete", ID).exit_code != 0
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(group, "confirm_prompt", lambda *a, **kw: False)
    assert invoke("delete", ID).exit_code != 0
    hooks.delete.assert_not_awaited()
    monkeypatch.setattr(group, "confirm_prompt", lambda *a, **kw: True)
    monkeypatch.setattr(group, "select_prompt", lambda _, choices: choices[0].value)
    assert invoke("delete").exit_code == 0
    hooks.delete.assert_awaited_once_with(ID)
    monkeypatch.setattr(group, "is_interactive", lambda: False)
    assert invoke("delete", ID, "--yes").exit_code == 0
    assert hooks.delete.await_count == 2


def test_url_is_the_only_prompt(hooks, monkeypatch):
    import mobilerun.cli.webhook as group

    monkeypatch.setattr(group, "is_interactive", lambda: True)

    result = invoke("register", input=f"{URL}\n")
    assert result.exit_code == 0 and URL in result.output
    assert result.output.count("Webhook URL (http:// or https://…)") == 1
    hooks.find_by_url.assert_awaited_once_with(URL)
    hooks.create.assert_awaited_once_with(url=URL, event_types=("workflow.step.emit",))


def test_default_and_flow_hint(hooks):
    result = invoke("register", URL)
    assert result.exit_code == 0
    assert result.stdout.splitlines() == [
        f"Registered webhook: {ID}",
        f"Signing secret (shown once, store it now): {SECRET}",
        f"Test it: mobilerun webhook ping {ID}",
        USAGE,
    ]
    assert "workflow.step.emit" in invoke("register", "--help").output
    hooks.create.assert_awaited_once_with(url=URL, event_types=("workflow.step.emit",))


@pytest.mark.parametrize("flags", [[], ["--json"]])
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"state": "DISABLED"}, "disabled"),
        ({"health": "blocked"}, "blocked"),
        ({"event_types": ("sms.received",)}, "filter excludes workflow.step.emit"),
    ],
)
def test_unusable_existing(hooks, flags, changes, reason):
    hooks.find_by_url.return_value = replace(hooks.connect.return_value, **changes)
    result = invoke("register", URL, *flags)
    assert result.exit_code == 1
    lines = (result.stderr if flags else result.stdout).splitlines()
    assert len(lines) == 2 and lines[0] == f"Webhook already registered: {ID}"
    assert reason in lines[1]
    assert "@cloud" not in result.output and SECRET not in result.output
    if flags:
        data = json.loads(result.stdout)
        assert (
            data["error"] == lines[1] and data["created"] is False and data["id"] == ID
        )
    hooks.create.assert_not_awaited()
    hooks.delete.assert_not_awaited()


def sdk_status(status, code=None):
    request = httpx.Request("POST", "https://example.invalid/?token=private")
    response = httpx.Response(status, request=request)
    error_type = {
        400: BadRequestError,
        404: NotFoundError,
        409: ConflictError,
        422: UnprocessableEntityError,
        503: InternalServerError,
    }[status]
    return error_type("SDK error message", response=response, body={"code": code})


@pytest.mark.parametrize(("events", "exit_code"), [((), 0), (("sms.received",), 1)])
def test_duplicate_race_rechecks_once(hooks, events, exit_code):
    hooks.find_by_url.side_effect = [
        None,
        replace(hooks.connect.return_value, event_types=events),
    ]
    hooks.create.side_effect = sdk_status(409, "conflict")
    result = invoke("register", URL)
    assert result.exit_code == exit_code and "already registered" in result.stdout
    assert (USAGE in result.stdout) == (exit_code == 0)
    assert hooks.find_by_url.await_count == 2 and hooks.create.await_count == 1


@pytest.mark.parametrize("lookup_fails", [False, True])
def test_registration_conflict_without_match_still_fails(hooks, lookup_fails):
    hooks.create.side_effect = sdk_status(409, "conflict")
    if lookup_fails:
        hooks.find_by_url.side_effect = [
            None,
            sdk_status(503),
        ]
    result = invoke("register", URL)

    assert result.exit_code == 1
    assert f"HTTP {503 if lookup_fails else 409}" in result.output
    assert "SDK error message" in result.output
    assert "already registered" not in result.output
    assert hooks.find_by_url.await_count == 2 and hooks.create.await_count == 1


def test_other_conflict_still_fails(hooks):
    hooks.create.side_effect = sdk_status(409, "unrelated_conflict")
    result = invoke("register", URL)
    assert result.exit_code == 1 and "HTTP 409" in result.output
    assert hooks.find_by_url.await_count == 2


def test_registration_not_found_reports_original_status(hooks):
    hooks.create.side_effect = sdk_status(404)
    result = invoke("register", URL)
    assert result.exit_code == 1
    assert "HTTP 404" in result.output
    assert SECRET not in result.output
    hooks.find_by_url.assert_awaited_once_with(URL)


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_replay_without_secret(hooks, flags):
    hooks.create.return_value = WebhookRegistration(hooks.connect.return_value, None)
    result = invoke("register", URL, *flags)
    assert result.exit_code == 0
    lines = (result.stderr if flags else result.stdout).splitlines()
    assert ID in lines[0] and lines[1].startswith(
        "Signing secret unavailable (already issued);"
    )
    assert "rotate_secret" in lines[1] and lines[-1] == USAGE
    if flags:
        assert "secret" not in json.loads(result.stdout)


@pytest.mark.parametrize(
    "flags,existing_events",
    [([], ("sms.received",)), (["--json"], ())],
    ids=["exact-human", "unfiltered-json"],
)
def test_custom_filter_retry_reuses_covering_endpoint(hooks, flags, existing_events):
    endpoint = replace(hooks.connect.return_value, event_types=("sms.received",))
    hooks.create.return_value = WebhookRegistration(endpoint, SECRET)
    args = ("register", URL, "--event-type", "sms.received", *flags)
    created = invoke(*args)
    assert created.exit_code == 0 and "@cloud" not in created.output

    hooks.find_by_url.return_value = replace(endpoint, event_types=existing_events)
    reused = invoke(*args)
    assert reused.exit_code == 0 and "already registered" in reused.output
    assert (USAGE in reused.output) == (not existing_events)
    assert SECRET not in reused.output
    hooks.create.assert_awaited_once_with(url=URL, event_types=("sms.received",))
    if flags:
        assert json.loads(created.stdout)["created"] is True
        assert json.loads(reused.stdout)["created"] is False


@pytest.mark.parametrize(
    "flags,also_request_flow",
    [([], False), (["--json"], True)],
    ids=["sms-human", "mixed-json"],
)
def test_flow_only_endpoint_cannot_be_reused_for_sms(hooks, flags, also_request_flow):
    hooks.find_by_url.return_value = hooks.connect.return_value
    flow = ("--event-type", "workflow.step.emit") if also_request_flow else ()
    result = invoke("register", URL, *flow, "--event-type", "sms.received", *flags)

    assert result.exit_code == 1
    assert "filter excludes sms.received" in result.output
    assert "@cloud" not in result.output
    if flags:
        assert "filter excludes sms.received" in json.loads(result.stdout)["error"]
    hooks.create.assert_not_awaited()


@pytest.mark.parametrize("status", [400, 422])
def test_validation_error_passes_through(hooks, status):
    hooks.create.side_effect = sdk_status(status, "validation_error")
    result = invoke("register", URL, "--event-type", "test")
    assert result.exit_code == 1
    assert f"HTTP {status}" in result.output
    assert "SDK error message" in result.output


@pytest.mark.parametrize("command", ["get", "delete", "ping"])
def test_select_endpoint_or_empty(hooks, monkeypatch, command):
    import mobilerun.cli.webhook as group

    monkeypatch.setattr(group, "is_interactive", lambda: True)

    def select(_, choices):
        label = choices[0].label
        for field in (ID[:8], URL, "ACTIVE", "healthy", "workflow.step.emit"):
            assert field in label
        return choices[0].value

    monkeypatch.setattr(group, "select_prompt", select)
    args = ["--yes"] if command == "delete" else []
    result = invoke(command, *args)
    assert result.exit_code == 0
    getattr(hooks, "connect" if command == "get" else command).assert_awaited_once_with(
        ID
    )
    hooks.list.return_value = []
    result = invoke(command, *args)
    assert (
        result.exit_code == 0
        and "No webhooks. Create one: mobilerun webhook register <url>" in result.output
    )
    assert getattr(hooks, "connect" if command == "get" else command).await_count == 1


@pytest.mark.parametrize(
    ("outcome", "text", "code"),
    [
        ((True, 200), "Delivered: HTTP 200 OK", 0),
        (
            (False, 405),
            "Failed: HTTP 405 Method Not Allowed (the receiver rejected the POST)",
            1,
        ),
        ((False, 599), "Failed: HTTP 599 (the receiver rejected the POST)", 1),
        (
            (False, None),
            "Failed: no HTTP response from the receiver (possible network error or timeout).",
            1,
        ),
    ],
)
def test_ping_result(hooks, outcome, text, code):
    hooks.ping.return_value = outcome
    result = invoke("ping", ID)
    assert (
        result.exit_code == code
        and f"Ping sent to {ID}" in result.output
        and text in result.output
    )
    assert URL not in result.output


def test_smoke_cleans_up_before_failing_on_missing_secret(hooks, monkeypatch, capsys):
    from tests.unit.smoke.test_webhook_cli import test_webhook_cli_lifecycle

    token = "f067e40a-0cc8-45ae-9005-d80d345e05ba"
    calls = []

    def receiver(client, method, path, **kwargs):
        calls.append((method, path))
        return httpx.Response(200, json={"uuid": token})

    monkeypatch.setattr(httpx.Client, "request", receiver)
    hooks.create.return_value = WebhookRegistration(hooks.connect.return_value, None)
    with pytest.raises(pytest.fail.Exception, match="signing secret"):
        test_webhook_cli_lifecycle(real_env=None)
    hooks.delete.assert_awaited_once_with(ID)
    assert calls == [("POST", "/token"), ("DELETE", f"/token/{token}")]
    output = capsys.readouterr()
    assert "receiver deleted" in output.out and token not in output.out + output.err
