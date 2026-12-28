"""Cloud task inputs, execution lifecycle, and offline SDK contracts."""

import ast
import asyncio
import json
import logging
import traceback
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import FrozenInstanceError, asdict, replace
from functools import update_wrapper
from http import HTTPStatus
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core import Device, DeviceInfo
from mobilerun_core.domains import DictCredentials
from mobilerun_core.testing import FakeCredential, FakeMailbox
from mobilerun_sdk import (
    APIStatusError,
    APITimeoutError,
    AsyncConnectProxy,
    AsyncMobilerun,
    AsyncPhoneNumber,
)
from pydantic import BaseModel

from mobilerun.clients.cloud.resources.tasks import Tasks as TaskResource
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.proxy import apply_proxy
from mobilerun.errors import (
    CloudAPIError,
    CloudResourceNotFound,
    CloudServiceUnavailable,
    CloudTaskCredentialInvalid,
    CloudTaskCredentialServiceUnavailable,
    CloudTaskTimeout,
    CloudTimeout,
    CloudValidationError,
    OperatorNotSupported,
)
from mobilerun.errors.base import InvalidParameter
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)
from tests.support.cloud import REQUEST_DEFAULTS
from tests.support.devices import FakeDriver, fake_device
from tests.support.paths import REPO_ROOT


@pytest.fixture
def cloud_phone() -> Device:
    # The task operator uses only public device identity and backend metadata.
    return cast(
        Device,
        SimpleNamespace(
            id="phone",
            device_id="phone",
            info=lambda: DeviceInfo("phone", "cloud"),
        ),
    )


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(
            lambda: {"tools": [FakeMailbox().wait_for_otp]}, id="bound-method"
        ),
        pytest.param(
            lambda: {"tools": [apply_proxy(AsyncConnectProxy(None, "proxy"))]},
            id="apply-proxy",
        ),
        pytest.param(lambda: {"tools": [Extension(name="custom")]}, id="custom"),
    ],
)
def test_cloud_task_rejects_non_native_extensions(factory, cloud_phone, monkeypatch):
    execute = AsyncMock()
    monkeypatch.setattr(TaskResource, "run", execute)
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace()), **factory()
    )
    with pytest.raises(OperatorNotSupported, match="non-cloud-native extensions"):
        asyncio.run(operator.do(cloud_phone, "task"))
    execute.assert_not_awaited()


def test_default_cloud_task_contract_and_reference_only_models():
    assert Extension.cloud_native is False
    login = FakeCredential("app", "login", ["password"])
    (namespace,) = CloudAgentOperator(tools=[login]).extensions
    assert namespace.name == "extensions"
    assert asyncio.run(namespace.cloud_task_resources()) == ()
    assert asyncio.run(Extension().cloud_task_inputs()) == CloudTaskInputs()
    inputs = CloudTaskInputs((CloudCredentialReference("app", "login"),))
    assert json.loads(json.dumps(asdict(inputs))) == {
        "credential_references": [{"package": "app", "name": "login"}]
    }
    with pytest.raises(FrozenInstanceError):
        inputs.credential_references = ()
    with pytest.raises(TypeError):
        CloudCredentialReference("app", "login", values={"password": "secret"})
    with pytest.raises(TypeError):
        CloudCredentialReference("app", {"password": "secret"})


def test_task_status_forwards_id():
    status = AsyncMock(return_value="status")
    resource = TaskResource(
        client=SimpleNamespace(tasks=SimpleNamespace(get_status=status))
    )
    assert asyncio.run(resource.status("task")) == "status"
    status.assert_awaited_once_with("task", **REQUEST_DEFAULTS)


def test_task_progress_streams():
    class Stream:
        async def iter_lines(self):
            yield "data: {}"

    @asynccontextmanager
    async def attach(*args, **kwargs):
        yield Stream()

    resource = TaskResource(
        client=SimpleNamespace(
            tasks=SimpleNamespace(
                with_streaming_response=SimpleNamespace(attach=attach)
            )
        ),
    )

    async def consume():
        return [line async for line in resource.progress("task")]

    assert asyncio.run(consume()) == ["data: {}"]


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_cloud_operator_merges_only_opted_in_extensions(monkeypatch, cloud_phone):
    class Contribution(Extension):
        cloud_native = True

        async def cloud_task_inputs(self) -> CloudTaskInputs:
            return CloudTaskInputs(
                (
                    CloudCredentialReference("app", self.name),
                    CloudCredentialReference("app", "shared"),
                )
            )

    run = AsyncMock(return_value=SimpleNamespace(id="task-1"))
    monkeypatch.setattr(TaskResource, "run", run)
    service = Tasks()
    client = cast(AsyncMobilerun, SimpleNamespace(tasks=service))
    operator = CloudAgentOperator(
        client=client,
        tools=[Contribution(name="first"), Contribution(name="second")],
    )
    asyncio.run(operator.do(cloud_phone, "sign in"))
    assert service.closed
    assert run.await_args.kwargs["device_id"] == "phone"
    assert run.await_args.kwargs["credentials"] == [
        {"package_name": "app", "credential_names": ["first", "second", "shared"]}
    ]


def test_tool_errors_stay_wrapped_without_backend_details():
    class Failing(Extension):
        @tool
        async def fail(self) -> None:
            """Demonstrate safe tool error conversion."""
            raise RuntimeError("private backend details")

    async def scenario():
        extension = Failing()
        operator = CloudAgentOperator(
            client=cast(AsyncMobilerun, SimpleNamespace()), tools=[extension]
        )
        (compiled,) = operator.tools()
        for call in (extension.fail, lambda: compiled.invoke({})):
            with pytest.raises(ToolInvocationError) as raised:
                await call()
            assert "private backend details" not in "".join(
                traceback.format_exception(raised.value)
            )

    asyncio.run(scenario())


class Output(BaseModel):
    ok: bool


@pytest.mark.parametrize(
    "options",
    [
        {"device_id": " "},
        {"task": None},
        {"execution_timeout": True},
        {"accessibility": "yes"},
        {"apps": "foo"},
        {"max_steps": True},
        {"unknown_canary": "secret"},
        {"credentials": [{"package_name": "pkg", "credential_names": "secret"}]},
    ],
)
def test_task_invalid_options_never_open_sdk(options):
    endpoint = AsyncMock()
    params = {"device_id": "phone", "task": "task", **options}
    with pytest.raises(InvalidParameter):
        asyncio.run(
            TaskResource(
                client=SimpleNamespace(tasks=SimpleNamespace(run=endpoint))
            ).run(**params)
        )
    endpoint.assert_not_awaited()


@pytest.mark.parametrize(
    "method", ["status", "stop", "trajectory", "screenshots", "progress"]
)
def test_task_blank_id_rejected_before_sdk(method):
    resource = TaskResource(client=SimpleNamespace())

    async def invoke():
        result = getattr(resource, method)(" ")
        if method == "progress":
            await anext(result)
        else:
            await result

    with pytest.raises(InvalidParameter):
        asyncio.run(invoke())


def test_task_credentials_generator_is_not_consumed():
    endpoint = AsyncMock(return_value="ok")
    credentials = (
        {"package_name": "pkg", "credential_names": ["name"]} for _ in range(1)
    )
    resource = TaskResource(client=SimpleNamespace(tasks=SimpleNamespace(run=endpoint)))
    assert (
        asyncio.run(
            resource.run(
                device_id="phone",
                task="task",
                credentials=credentials,
                vpn_country="DE",
                execution_timeout=2700,
            )
        )
        == "ok"
    )
    assert endpoint.await_args.kwargs["credentials"] is credentials
    assert len(list(credentials)) == 1


class Tasks:
    def __init__(self, *, block=False):
        self.block = block
        self.started = asyncio.Event()
        self.stop = AsyncMock()
        self.run = AsyncMock(return_value=SimpleNamespace(id="task-1"))
        self.get_status = AsyncMock(
            return_value=SimpleNamespace(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                output={"ok": True},
                steps=2,
            )
        )
        self.get_trajectory = AsyncMock(return_value="trajectory")
        self.screenshots = SimpleNamespace(list=AsyncMock(return_value=["image"]))
        self.with_streaming_response = self

    @asynccontextmanager
    async def attach(self, task_id, *, timeout):
        assert task_id == "task-1" and timeout is None
        try:
            yield self
        finally:
            self.closed = True

    async def iter_lines(self):
        self.started.set()
        yield "event: progress"
        yield 'data: {"secret": "do-not-log"}'
        if self.block:
            await asyncio.Event().wait()


def test_task_submission_uses_sdk_payload_contract():
    import inspect
    from typing import Unpack, get_type_hints

    from mobilerun_sdk.types import TaskRunParams

    assert get_type_hints(TaskResource.run)["params"] == Unpack[TaskRunParams]
    params = inspect.signature(TaskResource.run).parameters
    assert tuple(params) == ("self", "params")


def test_execution_timeout_extends_default_wait(cloud_phone, monkeypatch):
    original = asyncio.timeout
    observed = []

    def capture(seconds):
        observed.append(seconds)
        return original(seconds)

    monkeypatch.setattr(asyncio, "timeout", capture)
    tasks = Tasks()
    asyncio.run(
        CloudAgentOperator(client=SimpleNamespace(tasks=tasks)).do(
            cloud_phone, "go", execution_timeout=2400
        )
    )
    assert observed[0] > 2400


@pytest.mark.parametrize("stage", ["submit", "rejected", "error"])
def test_cancel_warns_when_remote_task_may_still_run(
    stage, cloud_phone, caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)

    async def scenario():
        tasks = Tasks(block=True)
        if stage == "submit":

            async def submit(**kwargs):
                tasks.started.set()
                await asyncio.Event().wait()

            tasks.run.side_effect = submit
        elif stage == "rejected":
            tasks.stop.return_value = SimpleNamespace(cancelled=False)
        else:
            tasks.stop.side_effect = RuntimeError("network")
        warnings = []
        operator = CloudAgentOperator(
            client=SimpleNamespace(tasks=tasks), on_task_warning=warnings.append
        )
        pending = asyncio.create_task(operator.do(cloud_phone, "go"))
        await tasks.started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert len(warnings) == 1
        if stage == "submit":
            assert "may have started" in warnings[0]
            assert "dashboard" in warnings[0]
        else:
            assert "mobilerun task stop task-1" in warnings[0]
        assert warnings[0] in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize("method", ["do", "expect"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"llm_model": "custom-model"},
        {"vision": False},
        {"reasoning": True},
        {"execution_timeout": 0},
    ],
)
def test_operator_forwards_optional_task_options(method, options, cloud_phone):
    tasks = Tasks()
    tasks.get_status.return_value.output = {"passed": True, "reason": "verified"}
    operator = CloudAgentOperator(client=SimpleNamespace(tasks=tasks))
    asyncio.run(getattr(operator, method)(cloud_phone, "check", **options))
    sent = tasks.run.await_args.kwargs
    assert {key: sent[key] for key in options} == options
    for key in {
        "llm_model",
        "vision",
        "reasoning",
        "execution_timeout",
    } - options.keys():
        assert key not in sent


def test_operator_owns_factory_clients_but_not_borrowed(monkeypatch, cloud_phone):
    tasks = Tasks()
    closed = []

    class Client:
        def __init__(self):
            self.tasks = tasks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(True)

    created = []

    def factory(api_key, base_url):
        created.append((api_key, base_url))
        return Client()

    monkeypatch.setattr(
        "mobilerun.clients.cloud.transport.client.cloud_client", factory
    )
    asyncio.run(
        CloudAgentOperator(api_key="key", base_url="https://example.test").do(
            cloud_phone, "go"
        )
    )
    assert created and all(item == ("key", "https://example.test") for item in created)
    assert len(closed) == len(created)
    created.clear()
    closed.clear()
    asyncio.run(CloudAgentOperator(client=Client()).do(cloud_phone, "go"))
    assert not created and not closed


@pytest.mark.parametrize("borrowed", [True, False])
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_operator_client_ownership_on_submission_failure(
    monkeypatch, cloud_phone, borrowed, error
):
    tasks = Tasks()
    tasks.run.side_effect = error("failed")
    closed = []

    class Client:
        def __init__(self):
            self.tasks = tasks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(True)

    monkeypatch.setattr(
        "mobilerun.clients.cloud.transport.client.cloud_client", lambda *args: Client()
    )
    operator = CloudAgentOperator(client=Client() if borrowed else None)
    with pytest.raises(error):
        asyncio.run(operator.do(cloud_phone, "go"))
    assert closed == ([] if borrowed else [True])


def test_unknown_model_surfaces_validation_reason(cloud_phone):
    tasks = Tasks()
    response = httpx.Response(
        422, request=httpx.Request("POST", "https://sdk.test/v1/tasks")
    )
    tasks.run.side_effect = APIStatusError(
        "rejected", response=response, body={"detail": "Unknown model"}
    )
    with pytest.raises(CloudValidationError, match="Unknown model"):
        asyncio.run(
            CloudAgentOperator(client=SimpleNamespace(tasks=tasks)).do(
                cloud_phone, "go", llm_model="unknown"
            )
        )


def test_stream_output_and_lazy_artifacts(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)

    async def run():
        tasks = Tasks()
        with caplog.at_level("INFO", logger="mobilerun.actions"):
            result = await CloudAgentOperator(
                client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
            ).do(
                SimpleNamespace(
                    id="device",
                    device_id="device",
                    info=lambda: SimpleNamespace(backend="cloud"),
                ),
                "go",
                output=Output,
            )
        assert result.output is not None
        assert result.task_id is not None
        assert result.output.ok and tasks.closed
        client = cast(AsyncMobilerun, SimpleNamespace(tasks=tasks))
        assert (
            await TaskResource(client=client).trajectory(result.task_id) == "trajectory"
        )
        assert await TaskResource(client=client).screenshots(result.task_id) == [
            "image"
        ]
        tasks.run.assert_awaited_once_with(
            device_id="device", task="go", output_schema=Output.model_json_schema()
        )
        assert not caplog.records
        assert "_cloud_client" not in result.model_dump()

    asyncio.run(run())


def test_progress_closes_stream_when_consumer_closes_generator():
    async def run():
        tasks = Tasks()
        resource = TaskResource(
            client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        )
        progress = resource.progress("task-1")
        assert await anext(progress) == "event: progress"
        await progress.aclose()
        assert tasks.closed

    asyncio.run(run())


@pytest.mark.parametrize("stop_fails", [False, True], ids=["stop-ok", "stop-error"])
@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_cancellation_stop_remote_task(cancel, stop_fails):
    async def run():
        tasks = Tasks(block=True)
        if stop_fails:
            tasks.stop.side_effect = RuntimeError("stop unavailable")
        pending = asyncio.create_task(
            CloudAgentOperator(
                client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
            ).do(
                SimpleNamespace(
                    id="device",
                    device_id="device",
                    info=lambda: SimpleNamespace(backend="cloud"),
                ),
                "go",
                timeout=10 if cancel else 0.02,
            )
        )
        await asyncio.wait_for(tasks.started.wait(), timeout=2)
        if cancel:
            pending.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else CloudTaskTimeout):
            await pending
        tasks.stop.assert_awaited_once_with(
            "task-1", idempotency_key=None, **REQUEST_DEFAULTS
        )
        assert tasks.closed

    asyncio.run(run())


@pytest.mark.parametrize(
    ("cancel_first", "expected_message"),
    [
        pytest.param(False, "cancelled during stop", id="deadline"),
        pytest.param(True, "initial cancellation", id="caller-cancellation"),
    ],
)
def test_remote_stop_completes_despite_cancellation_during_cleanup(
    cancel_first: bool, expected_message: str
) -> None:
    async def run() -> None:
        tasks = Tasks(block=True)
        stop_started = asyncio.Event()
        finish_stop = asyncio.Event()
        stopped = []

        async def stop(task_id: str, **kwargs) -> None:
            stop_started.set()
            await finish_stop.wait()
            stopped.append(task_id)

        tasks.stop.side_effect = stop
        pending = asyncio.create_task(
            CloudAgentOperator(
                client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
            ).do(
                SimpleNamespace(
                    id="device",
                    device_id="device",
                    info=lambda: SimpleNamespace(backend="cloud"),
                ),
                "go",
                timeout=10 if cancel_first else 0,
            )
        )
        async with asyncio.timeout(2):
            if cancel_first:
                await tasks.started.wait()
                pending.cancel("initial cancellation")
            await stop_started.wait()
            pending.cancel("cancelled during stop")
            await asyncio.sleep(0)  # Deliver cancellation while the stop is blocked.
            exited_before_stop = pending.done()
            finish_stop.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending

        assert stopped == ["task-1"]
        assert not exited_before_stop
        assert caught.value.args == (expected_message,)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(RuntimeError("status unavailable"), RuntimeError, id="read-error"),
        pytest.param(
            APITimeoutError(
                httpx.Request("GET", "https://sdk.test/v1/tasks/task-1/status")
            ),
            CloudTimeout,
            id="sdk-timeout",
        ),
        pytest.param(TimeoutError("read timed out"), TimeoutError, id="plain-timeout"),
    ],
)
def test_status_error_does_not_stop_remote_task(
    error: Exception, expected: type[Exception]
) -> None:
    async def run() -> None:
        tasks = Tasks()
        tasks.get_status.side_effect = error
        with pytest.raises(expected) as caught:
            await CloudAgentOperator(
                client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
            ).do(
                SimpleNamespace(
                    id="device",
                    device_id="device",
                    info=lambda: SimpleNamespace(backend="cloud"),
                ),
                "go",
            )
        assert type(caught.value) is expected
        tasks.get_status.assert_awaited_once_with("task-1", **REQUEST_DEFAULTS)
        tasks.stop.assert_not_awaited()

    asyncio.run(run())


def test_keyboard_interrupt_stops_remote_task() -> None:
    async def run() -> None:
        tasks = Tasks()
        tasks.get_status.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            await CloudAgentOperator(
                client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
            ).do(
                SimpleNamespace(
                    id="device",
                    device_id="device",
                    info=lambda: SimpleNamespace(backend="cloud"),
                ),
                "go",
            )
        tasks.stop.assert_awaited_once_with(
            "task-1", idempotency_key=None, **REQUEST_DEFAULTS
        )

    asyncio.run(run())


def test_local_credentials_rejected_before_any_api(monkeypatch, cloud_phone):
    execute = AsyncMock()
    monkeypatch.setattr(TaskResource, "run", execute)
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace()),
        tools=[asyncio.run(DictCredentials({"secret": "value"}).get("/secret"))],
    )
    with pytest.raises(OperatorNotSupported, match="non-cloud-native resources"):
        asyncio.run(operator.do(cloud_phone, "go"))
    execute.assert_not_awaited()


def test_expectation_retains_task_id_without_transport_context():
    task = ExecutionResult[ExpectationVerdict](
        success=True, device="cloud", task_id="id"
    )
    result = ExpectationResult(
        passed=True, condition="visible", reason="yes", task=task
    )
    assert result.task.task_id == "id"
    assert not hasattr(result, "trajectory")
    assert not hasattr(task, "_cloud_client") and not hasattr(task, "_billing")


@pytest.fixture
def cloud_device(monkeypatch: pytest.MonkeyPatch) -> Device:
    """A real device object that reports the cloud backend and a device ref."""
    phone = fake_device(driver=FakeDriver(device_id="phone"))
    metadata = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(phone, "info", lambda: metadata)
    monkeypatch.setattr(phone, "cloud_resolvable", True)
    return phone


CREDENTIAL_ID = "3f2c1c0e-5d0b-4c53-9a58-8e4c4f2a7b11"


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_real_sdk_stream_and_wire_credentials(cloud_device):
    seen = []
    bodies = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/v1/tasks":
            body = json.loads(request.content)
            bodies.append(body)
            assert body["outputSchema"] == Output.model_json_schema()
            return httpx.Response(
                200, json={"id": "task-1", "status": "queued", "streamUrl": ""}
            )
        if request.url.path.endswith("/attach"):
            return httpx.Response(
                200,
                text="event: progress\ndata: {}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "terminal": True,
                "succeeded": True,
                "message": "done",
                "output": {"ok": True},
                "steps": 1,
            },
        )

    class References(Extension):
        cloud_native = True

        async def cloud_task_inputs(self):
            return CloudTaskInputs((CloudCredentialReference("com.example", "login"),))

    async def run():
        async with AsyncMobilerun(
            api_key="test",
            base_url="https://sdk.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ) as client:
            result = await CloudAgentOperator(client=client, tools=[References()]).do(
                cloud_device, "go", output=Output
            )
            assert result.output is not None
            assert result.success and result.output.ok

    asyncio.run(run())
    assert seen == ["/v1/tasks", "/v1/tasks/task-1/attach", "/v1/tasks/task-1/status"]
    (body,) = bodies
    assert body["deviceId"] == "phone"
    assert body["credentials"] == [
        {"packageName": "com.example", "credentialNames": ["login"]}
    ]
    assert "password" not in json.dumps(body)
    assert "extensions" not in body
    assert "credentialIds" not in body
    assert "resources" not in body


@pytest.mark.anyio
@pytest.mark.parametrize("extensions", [[], ()])
@pytest.mark.parametrize("method", ["preflight", "do", "expect"])
async def test_empty_selection_fails_before_io(cloud_device, extensions, method):
    requests = []

    def reject(request):
        requests.append(request.url.path)
        return httpx.Response(422, json={"detail": "Unexpected submission"})

    async with AsyncMobilerun(
        api_key="offline",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject)),
    ) as client:
        operator = CloudAgentOperator(client=client, tools=extensions)
        for candidate in (operator, copy(operator)):
            with pytest.raises(OperatorNotSupported, match="empty selection"):
                if method == "preflight":
                    candidate.preflight(cloud_device)
                else:
                    await getattr(candidate, method)(cloud_device, "go")
    assert requests == []


@pytest.mark.anyio
@pytest.mark.parametrize("options", [{}, {"extensions": None}])
@pytest.mark.parametrize("method", ["do", "expect"])
async def test_default_selection_submits_cloud_task(cloud_device, options, method):
    bodies = []

    def handler(request):
        if request.method == "POST":
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200, json={"id": "task-1", "status": "queued", "streamUrl": ""}
            )
        if request.url.path.endswith("/attach"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "terminal": True,
                "succeeded": True,
                "message": "done",
                "output": {"passed": True, "reason": "visible"},
                "steps": 1,
            },
        )

    async with AsyncMobilerun(
        api_key="offline",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        operator = CloudAgentOperator(client=client, **options)
        await getattr(operator, method)(cloud_device, "go")
    (body,) = bodies
    assert body["deviceId"] == "phone"
    assert "extensions" not in body


@pytest.mark.anyio
@pytest.mark.parametrize("source", ["mailbox", "mixed", "handles", "hook"])
async def test_selected_resources_rejected_before_io(cloud_device, source):
    requests = []

    def reject(request):
        requests.append(request.url.path)
        return httpx.Response(422, json={"detail": "Unsupported resource"})

    class References(Extension):
        cloud_native = True

        async def cloud_task_inputs(self):
            pytest.fail("A mixed request must fail before reading legacy inputs")

    class Selected(Extension):
        cloud_native = True

        async def cloud_task_resources(self):
            return [
                FakeMailbox(id="mail-2"),
                AsyncPhoneNumber(None, "number-2"),
                AsyncConnectProxy(None, "proxy-2"),
            ]

    credential = FakeCredential("com.example", "login", ["password"], id=CREDENTIAL_ID)
    selections = {
        "mailbox": [FakeMailbox()],
        "mixed": [References(), credential, FakeMailbox()],
        "handles": [
            FakeMailbox(id="mail-1"),
            AsyncPhoneNumber(None, "number-1"),
            AsyncConnectProxy(None, "proxy-1"),
        ],
        "hook": [Selected()],
    }
    async with AsyncMobilerun(
        api_key="offline",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject)),
    ) as client:
        operator = CloudAgentOperator(client=client, tools=selections[source])
        with pytest.raises(OperatorNotSupported, match="selected resources") as error:
            await operator.do(cloud_device, "go")
    assert CREDENTIAL_ID not in str(error.value)
    assert requests == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "grant",
    [
        pytest.param(
            lambda phone: update_wrapper(
                apply_proxy(AsyncConnectProxy(None, "proxy")),
                AsyncConnectProxy(None, "proxy"),
                assigned=(),
                updated=(),
            ),
            id="wrapped-partial",
        ),
        pytest.param(lambda phone: phone, id="device"),
        pytest.param(lambda phone: phone.tap, id="device-method"),
        pytest.param(lambda phone: FakeMailbox().wait_for_otp, id="mailbox-method"),
        pytest.param(
            lambda phone: apply_proxy(AsyncConnectProxy(None, "proxy")),
            id="apply-proxy",
        ),
    ],
)
async def test_extension_cannot_turn_local_grants_into_references(
    grant, cloud_device, monkeypatch
):
    class Selected(Extension):
        cloud_native = True

        async def cloud_task_resources(self):
            return [grant(cloud_device)]

    execute = AsyncMock()
    monkeypatch.setattr(TaskResource, "run", execute)
    operator = CloudAgentOperator(tools=[Selected()])
    with pytest.raises(OperatorNotSupported):
        await operator.do(cloud_device, "go")
    execute.assert_not_awaited()


def test_local_results_have_no_cloud_artifacts():
    result = ExecutionResult(success=True, device="local")
    assert not hasattr(result, "trajectory")
    assert not hasattr(result, "screenshots")


@pytest.mark.parametrize(
    ("status", "code", "error_type", "base_error"),
    [
        (
            422,
            "credential_reference_invalid",
            CloudTaskCredentialInvalid,
            CloudValidationError,
        ),
        (
            503,
            "credential_service_unavailable",
            CloudTaskCredentialServiceUnavailable,
            CloudServiceUnavailable,
        ),
    ],
)
def test_task_credential_errors_are_classified_by_wire_code(
    status: int,
    code: str,
    error_type: type[CloudAPIError],
    base_error: type[CloudAPIError],
) -> None:
    """Classify by code without carrying the underlying credential information."""
    body = {
        "title": HTTPStatus(status).phrase,
        "status": status,
        "detail": "private backend detail",
        "errors": [
            {
                "code": code,
                "references": [
                    {"packageName": "test.app", "credentialName": "private login"}
                ],
            }
        ],
        "code": code,
    }
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://sdk.test/v1/tasks")
    )
    exc = APIStatusError(str(body), response=response, body=body)

    error = CloudErrorMapper.from_exception(exc, "Tasks.run")

    assert type(error) is error_type
    assert "private" not in str(error)
    assert error.detail is None
    assert type(CloudErrorMapper.from_exception(exc, "Tasks.status")) is base_error
    del body["code"]
    assert type(CloudErrorMapper.from_exception(exc, "Tasks.run")) is base_error


@pytest.mark.parametrize(
    ("body", "key"),
    [
        (
            {
                "title": "Not Found",
                "status": 404,
                "detail": "Device d not found.",
                "errors": [],
            },
            "Tasks.run",
        ),
        (
            {
                "title": "Not Found",
                "status": 404,
                "detail": "Task not found",
                "errors": [],
            },
            "Tasks.status",
        ),
        (None, "Tasks.run"),
        (["not a dictionary"], "Tasks.run"),
        ({"code": ["credential_reference_invalid"]}, "Tasks.run"),
        ({"code": "unrecognized-private-code"}, "Tasks.run"),
    ],
)
def test_task_missing_or_unrecognized_codes_keep_status_fallback(
    body: object, key: str
) -> None:
    """Do not guess a more specific error from a 404 response's text or shape."""
    response = httpx.Response(
        404, request=httpx.Request("GET", "https://sdk.test/v1/tasks/task-1/status")
    )
    error = CloudErrorMapper.from_exception(
        APIStatusError(str(body), response=response, body=body), key
    )
    assert type(error) is CloudResourceNotFound
    assert error.code == "request_failed"
    assert "private" not in str(error)


def test_task_boundary_does_not_probe_sdk_error_body():
    path = REPO_ROOT / "mobilerun/clients/cloud/resources/tasks.py"
    tree = ast.parse(path.read_text())
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "body"
        for node in ast.walk(tree)
    )


@pytest.mark.anyio
async def test_group_selected_cloud_credentials(monkeypatch, cloud_device):
    from mobilerun_core import Credentials
    from mobilerun.core.credentials import CloudCredentials

    selected = [
        FakeCredential("com.example", "second", ["password"]),
        FakeCredential("com.example", "first", ["password"]),
        FakeCredential("com.other", "second", ["password"]),
    ]

    async def inventory(self, *, package_name):
        for handle in selected:
            handle.source = "cloud"
            yield handle

    monkeypatch.setattr(Credentials, "list", inventory)
    run = AsyncMock(return_value=SimpleNamespace(id="task-1"))
    monkeypatch.setattr(TaskResource, "run", run)
    client = cast(AsyncMobilerun, SimpleNamespace(tasks=Tasks()))
    vault = CloudCredentials(api_key="offline")
    try:
        await CloudAgentOperator(client=client, tools=[vault]).do(cloud_device, "go")
    finally:
        await vault.close()
    await CloudAgentOperator(client=client, tools=selected).do(cloud_device, "go")
    assert (
        run.await_args_list[0].kwargs["credentials"]
        == run.await_args.kwargs["credentials"]
    )
    assert run.await_args.kwargs["credentials"] == [
        {"package_name": "com.example", "credential_names": ["first", "second"]},
        {"package_name": "com.other", "credential_names": ["second"]},
    ]
