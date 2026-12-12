"""Exercise the remote wire protocol with an offline transport and device."""

import asyncio
import gzip
import json
from base64 import b64decode
from contextlib import asynccontextmanager
from io import BytesIO

import httpx
import pytest
from mobilerun_core import Secret
from PIL import Image

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.extensions import Extension, function
from mobilerun.core.operator.remote import RemoteAgentOperator
from mobilerun.core.runs import ActionRecording
from mobilerun.errors import (
    ExpectationInconclusive,
    InvalidParameter,
    OperatorNotSupported,
)
from tests.support.devices import FakeDriver, fake_device

URL = "https://agent.example.invalid/choose"
DONE = {"done": True, "success": True, "answer": "complete"}


def test_borrowed_recorder_requires_operator_extensions(tmp_path):
    phone = fake_device()
    extension = Extension(name="missing")
    recorder = ActionRecording(phone, runs_dir=tmp_path)
    operator = RemoteAgentOperator(URL, extensions=[extension], recorder=recorder)
    with pytest.raises(ValueError, match="missing"):
        operator.check(phone)


@pytest.mark.anyio
async def test_element_tap_not_advertised_without_ui_tree():
    async with remote(DONE) as (client, requests):
        await RemoteAgentOperator(
            URL, client=client, record=False, include=("tools",)
        ).do(fake_device(), "go")
    assert "tap_element" not in {tool["name"] for tool in requests[0]["tools"]}


@asynccontextmanager
async def remote(*replies):
    requests = []
    responses = iter(replies)

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == URL
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, stream=httpx.ByteStream(json.dumps(next(responses)).encode())
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        yield client, requests
        assert not client.is_closed


@pytest.mark.anyio
async def test_default_masks_secret_after_vault_typing():
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    phone = fake_device(driver=driver)
    vault = DictCredentials({"login": "held-secret-canary"}, device=phone)
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            driver.ui_tree["a11y_tree"][0]["text"] = "held-secret-canary"
            reply = {"action": "vault.type_secret", "arguments": {"name": "login"}}
        else:
            reply = DONE
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(reply).encode()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await RemoteAgentOperator(
            URL, client=client, extensions=[vault], record=False
        ).do(phone, "login")
    assert result.success
    assert requests[1]["last_result"]["ok"]
    assert "held-secret-canary" not in json.dumps(requests[1])
    with Image.open(BytesIO(b64decode(requests[1]["screen"]["screenshot"]))) as masked:
        assert masked.convert("RGB").getpixel((15, 25)) == (0, 0, 0)


@pytest.mark.anyio
async def test_oversized_response_stops_stream():
    class Stream(httpx.AsyncByteStream):
        def __init__(self):
            self.chunks = 0

        async def __aiter__(self):
            for _ in range(10):
                self.chunks += 1
                yield b"x" * 8

    stream = Stream()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        )
    ) as client:
        result = await RemoteAgentOperator(
            URL, client=client, record=False, max_response_bytes=16
        ).do(fake_device(), "choose")
    assert not result.success
    assert "response exceeded" in result.answer
    assert stream.chunks == 3


@pytest.mark.anyio
async def test_screenshot_only_device_requires_explicit_mask_opt_out():
    phone = fake_device(driver=FakeDriver(supported={"screenshot", "tap"}))
    async with remote(DONE) as (client, requests):
        with pytest.raises(OperatorNotSupported, match="mask=False"):
            await RemoteAgentOperator(URL, client=client, record=False).do(
                phone, "observe"
            )
        assert not requests
    RemoteAgentOperator(URL, record=False, mask=False).check(phone)
    RemoteAgentOperator(URL, record=False, include=()).check(phone)


@pytest.mark.anyio
async def test_compressed_response_is_rejected_and_identity_requested():
    def handle(request):
        assert request.headers.get_list("accept-encoding") == ["identity"]
        return httpx.Response(
            200, content=gzip.compress(b"{}"), headers={"Content-Encoding": "gzip"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await RemoteAgentOperator(
            URL, client=client, record=False, headers={"accept-encoding": "gzip"}
        ).do(fake_device(), "choose")
    assert not result.success
    assert "unsupported content encoding" in result.answer


def test_invalid_parameters_use_public_error():
    with pytest.raises(InvalidParameter):
        RemoteAgentOperator(URL, max_steps=0)


@pytest.mark.anyio
async def test_tap_type_done():
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    async with remote(
        {"action": "tap", "arguments": {"x": 0, "y": 0}},
        {"action": "type", "arguments": {"text": "hello"}},
        DONE,
    ) as (client, requests):
        result = await RemoteAgentOperator(URL, client=client, record=False).do(
            phone, "Enter hello"
        )

    assert (result.success, result.answer, result.steps) == (True, "complete", 3)
    assert [call[:2] for call in driver.calls if call[0] in {"tap", "input_text"}] == [
        ("tap", (0, 0)),
        ("input_text", ("hello",)),
    ]
    assert [body["step"] for body in requests] == [1, 2, 3]
    assert {body["run_id"] for body in requests} == {result.task_id}
    first = requests[0]
    assert first["protocol"] == 1
    assert first["task"] == "Enter hello"
    assert first["last_result"] is None
    assert requests[1]["last_result"] == {
        "action": "tap",
        "ok": True,
        "error": None,
        "result": None,
    }
    assert requests[2]["last_result"]["action"] == "type"
    assert first["screen"]["focused_app"] == "example.app"
    assert "EditText" in first["screen"]["ui_tree"]
    assert b64decode(first["screen"]["screenshot"]).startswith(b"\x89PNG\r\n\x1a\n")
    tools = {tool["name"]: tool for tool in first["tools"]}
    assert tools["tap"]["input_schema"]["required"] == ["x", "y"]
    assert "type_secret" not in tools


@pytest.mark.anyio
async def test_vault_tool_records_only_the_reference(tmp_path):
    runs_dir = tmp_path / "runs"
    phone = fake_device()
    vault = DictCredentials({"login": "held-value-canary"}, device=phone)
    async with remote(
        {"action": "vault.type_secret", "arguments": {"name": "login"}}, DONE
    ) as (client, requests):
        result = await RemoteAgentOperator(
            URL, client=client, extensions=[vault], runs_dir=runs_dir
        ).do(phone, "Enter the login")

    assert result.success
    assert requests[1]["last_result"] == {
        "action": "vault.type_secret",
        "ok": True,
        "error": None,
        "result": None,
    }
    assert requests[0]["context"][0]["data"] == {
        "credentials": [{"package": None, "name": "login", "fields": ["password"]}]
    }
    assert "held-value-canary" not in json.dumps(requests)
    (run,) = runs_dir.iterdir()
    (row,) = (run / "steps.jsonl").read_text().splitlines()
    assert json.loads(row)["action"] == "extension_call"
    assert json.loads(row)["args"] == {
        "name": "vault.type_secret",
        "arguments": {"name": "login"},
    }
    assert json.loads((run / "run.json").read_text())["status"] == "succeeded"
    assert vault.recorder is None


@pytest.mark.anyio
async def test_unknown_tool_and_invalid_arguments_are_reported_to_agent():
    driver = FakeDriver()
    async with remote(
        {"action": "close", "arguments": {}},
        {"action": "tap", "arguments": {"x": "not-an-int", "y": 0}},
        DONE,
    ) as (client, requests):
        result = await RemoteAgentOperator(URL, client=client, record=False).do(
            fake_device(driver=driver), "recover"
        )
    assert result.success
    assert not any(name == "tap" for name, *_ in driver.calls)
    for reply, action, error in zip(
        requests[1:], ("close", "tap"), ("Unknown", "Invalid"), strict=True
    ):
        feedback = reply["last_result"]
        assert feedback["action"] == action
        assert feedback["ok"] is False
        assert error in feedback["error"]


@pytest.mark.anyio
@pytest.mark.parametrize("status", [307, 503, None])
async def test_http_failure_is_not_retried(status, tmp_path):
    runs_dir = tmp_path / "runs"
    attempts = 0

    def handle(request):
        nonlocal attempts
        attempts += 1
        if status is None:
            raise httpx.ReadTimeout("private transport details", request=request)
        return httpx.Response(status, headers={"Location": "https://other.invalid"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), follow_redirects=True
    ) as client:
        result = await RemoteAgentOperator(URL, client=client, runs_dir=runs_dir).do(
            fake_device(), "choose"
        )
    assert not result.success and result.steps == attempts == 1
    expected = {
        307: "307 Temporary Redirect",
        503: "503 Service Unavailable",
        None: "timed out",
    }
    assert expected[status] in result.answer
    (run,) = runs_dir.iterdir()
    assert json.loads((run / "run.json").read_text())["status"] == "failed"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer", ['{"passed":true,"reason":"visible"}', '{"passed":"yes"}']
)
async def test_expect_validates_answer(answer):
    async with remote({**DONE, "answer": answer}) as (client, requests):
        operator = RemoteAgentOperator(URL, client=client, record=False)
        if "visible" in answer:
            verdict = await operator.expect(fake_device(), "inventory is visible")
            assert verdict.passed and verdict.reason == "visible"
        else:
            with pytest.raises(ExpectationInconclusive):
                await operator.expect(fake_device(), "inventory is visible")
        assert "inventory is visible" in requests[0]["task"]
        assert requests[0]["output_schema"]["required"] == ["passed", "reason"]


@pytest.mark.anyio
async def test_include_filters_and_disables_screenshot_capture():
    driver = FakeDriver()
    async with remote(DONE) as (client, requests):
        await RemoteAgentOperator(
            URL, client=client, include=("context",), record=False
        ).do(fake_device(driver=driver), "observe")
    assert requests[0]["screen"] == {"focused_app": "example.app"}
    assert requests[0]["context"] == []
    assert "tools" not in requests[0]
    assert "candidates" not in requests[0]
    assert not any(name == "screenshot" for name, *_ in driver.calls)


@pytest.mark.anyio
@pytest.mark.parametrize("mask", [True, False])
async def test_mask_controls_the_transmitted_screen(mask):
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "held-secret-canary"
    phone = fake_device(driver=driver)
    vault = DictCredentials({"login": "held-secret-canary"}, device=phone)
    async with remote(DONE) as (client, requests):
        await RemoteAgentOperator(
            URL, client=client, extensions=[vault], mask=mask, record=False
        ).do(phone, "observe")
    assert ("held-secret-canary" in requests[0]["screen"]["ui_tree"]) is not mask


@pytest.mark.anyio
@pytest.mark.parametrize("record", [True, False])
async def test_borrowed_recording_lifetime_and_opt_out(record, tmp_path):
    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path / "runs") as recorder:
        async with remote({"action": "tap", "arguments": {"x": 1, "y": 2}}, DONE) as (
            client,
            _,
        ):
            result = await RemoteAgentOperator(
                URL, client=client, recorder=recorder, record=record, include=()
            ).do(phone, "tap")
        assert result.success
        assert recorder.step_index == int(record)
        if not record:
            assert not recorder.run_dir.exists()
        await phone.tap(3, 4)
        assert recorder.step_index == int(record) + 1
        recorder.finish("succeeded")


@pytest.mark.anyio
async def test_headers_are_sent_but_not_logged_or_represented(caplog):
    caplog.set_level("DEBUG")

    def handle(request):
        assert request.headers["X-Private"] == "header-value-canary"
        assert request.headers["X-Other"] == "plain-value-canary"
        return httpx.Response(401, text="header-value-canary plain-value-canary")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        operator = RemoteAgentOperator(
            URL,
            client=client,
            record=False,
            headers={
                "X-Private": Secret("header-value-canary"),
                "X-Other": "plain-value-canary",
            },
        )
        result = await operator.do(fake_device(), "observe")
    assert not result.success
    for exposed in (caplog.text, repr(operator), repr(result)):
        assert "header-value-canary" not in exposed
        assert "plain-value-canary" not in exposed


@pytest.mark.anyio
async def test_max_steps_bounds_remote_calls(tmp_path):
    runs_dir = tmp_path / "runs"
    async with remote({"action": "tap", "arguments": {"x": 1, "y": 2}}) as (
        client,
        requests,
    ):
        result = await RemoteAgentOperator(
            URL, client=client, max_steps=1, runs_dir=runs_dir, record=False, include=()
        ).do(fake_device(), "tap")
    assert not result.success and result.steps == len(requests) == 1
    assert not runs_dir.exists()


def test_rejects_non_https_endpoint():
    with pytest.raises(ValueError, match="HTTPS"):
        RemoteAgentOperator("http://agent.example.invalid")


@pytest.mark.anyio
async def test_request_wall_clock_timeout_stops_stalled_transport():
    async def handle(request):
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        operator = RemoteAgentOperator(
            URL, client=client, record=False, request_timeout=0.01
        )
        result = await asyncio.wait_for(operator.do(fake_device(), "choose"), 1)
    assert not result.success
    assert result.answer == "Remote agent request timed out"


@pytest.mark.anyio
async def test_default_run_timeout_bounds_stalled_transport():
    async def handle(request):
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        operator = RemoteAgentOperator(
            URL, client=client, record=False, run_timeout=0.01, request_timeout=1
        )
        result = await asyncio.wait_for(operator.do(fake_device(), "choose"), 1)
    assert not result.success
    assert result.answer == "Remote agent run timed out"


@pytest.mark.anyio
async def test_atomic_alias_is_advertised_and_parent_is_not_callable():
    calls = []

    def aliases(bound):
        async def alias() -> None:
            await bound("allowed")

        return (alias,)

    class Example(Extension):
        @function(to_atomic=aliases)
        async def parent(self, value: str) -> None:
            calls.append(value)

    async with remote(
        {"action": "example.parent", "arguments": {"value": "hidden"}},
        {"action": "example.alias", "arguments": {}},
        DONE,
    ) as (client, requests):
        result = await RemoteAgentOperator(
            URL,
            client=client,
            record=False,
            atomic_tools=True,
            extensions=[Example(name="example")],
        ).do(fake_device(), "choose")
    assert result.success
    names = {tool["name"] for tool in requests[0]["tools"]}
    assert "example.alias" in names and "example.parent" not in names
    assert requests[1]["last_result"]["error"] == "Unknown tool"
    assert calls == ["allowed"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reply",
    [
        {
            "done": True,
            "success": True,
            "answer": "ok",
            "action": "tap",
            "arguments": {"x": 1, "y": 2},
        },
        {"action": "tap", "arguments": {"x": 1, "y": 2}, "extra": True},
        {"done": 1, "success": True, "answer": "ok"},
    ],
)
async def test_malformed_decisions_fail_without_dispatch(reply):
    driver = FakeDriver()
    async with remote(reply) as (client, _):
        result = await RemoteAgentOperator(URL, client=client, record=False).do(
            fake_device(driver=driver), "choose"
        )
    assert (
        not result.success
        and result.answer == "Remote agent returned an invalid decision"
    )
    assert not any(name == "tap" for name, *_ in driver.calls)


@pytest.mark.anyio
async def test_non_atomic_mode_advertises_and_dispatches_parent():
    calls = []

    def aliases(bound):
        async def alias() -> None:
            await bound("alias")

        return (alias,)

    class Example(Extension):
        @function(to_atomic=aliases)
        async def parent(self, value: str) -> None:
            calls.append(value)

    async with remote(
        {"action": "example.alias", "arguments": {}},
        {"action": "example.parent", "arguments": {"value": "parent"}},
        DONE,
    ) as (client, requests):
        result = await RemoteAgentOperator(
            URL,
            client=client,
            record=False,
            extensions=[Example(name="example")],
        ).do(fake_device(), "choose")
    assert result.success
    names = {tool["name"] for tool in requests[0]["tools"]}
    assert "example.parent" in names and "example.alias" not in names
    assert requests[1]["last_result"]["error"] == "Unknown tool"
    assert calls == ["parent"]


@pytest.mark.anyio
async def test_serializable_results_are_returned_but_secrets_are_omitted():
    class Example(Extension):
        @function()
        async def apps(self) -> list[str]:
            return ["app.one", "app.two"]

        @function()
        async def private(self) -> object:
            return Secret("secret-canary")

    async with remote(
        {"action": "example.apps", "arguments": {}},
        {"action": "example.private", "arguments": {}},
        DONE,
    ) as (client, requests):
        await RemoteAgentOperator(
            URL, client=client, record=False, extensions=[Example(name="example")]
        ).do(fake_device(), "choose")
    assert requests[1]["last_result"]["result"] == ["app.one", "app.two"]
    assert "result" not in requests[2]["last_result"]
    assert "secret-canary" not in json.dumps(requests)
