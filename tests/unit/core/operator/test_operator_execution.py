"""Explicit operator pairing, cloud task execution and structured expectations."""

import ast
import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar, cast
from unittest.mock import Mock

import httpx
import pytest
from mobilerun_core import ActionEvent, Device
from mobilerun_core.domains import (
    DictCredentials,
    FileCredentials,
    NotCloudResolvable,
    list_credentials,
)
from mobilerun_core.testing import FakeCredential, FakeMailbox
from mobilerun_sdk import AsyncMobilerun, NotFoundError, UnprocessableEntityError
from pydantic import BaseModel

from mobilerun.clients.cloud.resources.tasks import Tasks as TaskResource
from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator import Operator
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.errors import (
    CloudResourceNotFound,
    CloudTaskTimeout,
    CloudValidationError,
    ExpectationFailed,
    ExpectationInconclusive,
    ExtensionClosed,
    InvalidCloudDeviceId,
    OperatorNotAvailable,
    OperatorNotSupported,
)
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.macro import MacroOperator
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)
from tests.support.devices import FakeDriver, fake_device
from tests.support.paths import REPO_ROOT


@pytest.fixture(params=[Operator, CloudAgentOperator, MacroOperator])
def build_operator(request):
    if request.param is CloudAgentOperator:
        return partial(CloudAgentOperator, client=Mock())
    return request.param


def test_legacy_operator_selection_warns_at_construction(build_operator):
    class Inbox(Extension):
        @tool
        async def read(self) -> str:
            """Read the inbox."""
            return "message"

    item = Inbox(name="inbox")
    with pytest.warns(
        DeprecationWarning,
        match=(
            r"^extensions= is deprecated and will be removed in the next major version; "
            r"pass the same items in tools=\.$"
        ),
    ) as caught:
        legacy = build_operator(extensions=[item])
    assert len(caught) == 1
    assert Path(caught[0].filename) == Path(__file__)
    current = build_operator(tools=[item])
    assert legacy.selection == current.selection == (item,)
    assert [tool.name for tool in legacy.tools()] == ["inbox.read"]
    assert [tool.name for tool in current.tools()] == ["inbox.read"]


def test_operator_combines_legacy_and_current_selections_in_order(build_operator):
    first = Extension(name="first")
    second = Extension(name="second")
    with pytest.warns(DeprecationWarning, match="extensions= is deprecated"):
        operator = build_operator(tools=[second], extensions=[first])
    assert operator.selection == (first, second)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, None),
        ({"extensions": None, "tools": None}, None),
        ({"extensions": []}, ()),
        ({"extensions": ()}, ()),
        ({"tools": []}, ()),
        ({"tools": ()}, ()),
    ],
)
@pytest.mark.filterwarnings("error:extensions= is deprecated:DeprecationWarning")
def test_operator_preserves_missing_and_empty_selections(
    build_operator, options, expected
):
    assert build_operator(**options).selection == expected


@pytest.mark.filterwarnings("error:extensions= is deprecated:DeprecationWarning")
def test_copy_with_device_selection_does_not_warn():
    phone = fake_device()
    operator = Operator(tools=[phone.tap])
    clone = copy(operator)
    assert clone.selection == (phone.tap,)


def test_core_has_no_agent_imports():

    for path in (REPO_ROOT / "mobilerun" / "core").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    ("mobilerun.agents", "mobilerun_agents")
                ), path
            elif isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith(("mobilerun.agents", "mobilerun_agents"))
                    for alias in node.names
                ), path


@pytest.mark.parametrize(
    "status,body,expected",
    [
        pytest.param(
            404,
            {"detail": "Device 123 not found"},
            CloudResourceNotFound,
            id="uncoded-missing-device",
        ),
        pytest.param(
            404,
            {"detail": "Model not found"},
            CloudResourceNotFound,
            id="missing-model",
        ),
        pytest.param(
            422,
            {"detail": [{"type": "uuid_parsing", "loc": ["body", "deviceId"]}]},
            InvalidCloudDeviceId,
            id="invalid-device-id",
        ),
        pytest.param(
            422,
            {"detail": [{"type": "other", "loc": ["body", "task"]}]},
            CloudValidationError,
            id="invalid-task",
        ),
    ],
)
def test_cloud_task_classifies_sdk_errors(status, body, expected):
    sdk_error = NotFoundError if status == 404 else UnprocessableEntityError

    async def run(**kwargs):
        raise sdk_error(
            "failure",
            response=httpx.Response(
                status, request=httpx.Request("POST", "https://example.invalid")
            ),
            body=body,
        )

    with pytest.raises(expected, match=f"HTTP {status}") as caught:
        asyncio.run(
            TaskResource(
                client=SimpleNamespace(tasks=SimpleNamespace(run=run)),
            ).run(device_id="123", task="noop")
        )
    # The device-specific errors subclass the generic errors for the same status.
    assert type(caught.value) is expected


class ExampleOutput(BaseModel):
    ok: bool


class StreamedTasks:
    @property
    def with_streaming_response(self):
        return self

    @asynccontextmanager
    async def attach(self, task_id, **kwargs):
        yield self

    async def iter_lines(self):
        yield "event: progress"

    async def stop(self, task_id, **kwargs):
        pass


def test_cloud_operator_polls_and_validates_output(monkeypatch, cloud_phone):
    calls = []
    statuses = iter(
        [
            SimpleNamespace(status="completed", terminal=False),
            SimpleNamespace(
                status="running",
                terminal=True,
                succeeded=True,
                message="done",
                output={"ok": True},
                steps=4,
            ),
        ]
    )

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(id="task-z")

        async def get_status(self, task_id, **kwargs):
            assert task_id == "task-z"
            return next(statuses)

    monkeypatch.setenv("MOBILERUN_CLOUD_TASK_POLL_INTERVAL_SECONDS", "0")
    result = asyncio.run(
        CloudAgentOperator(client=SimpleNamespace(tasks=Tasks())).do(
            cloud_phone,
            "t",
            output=ExampleOutput,
            max_steps=3,
            timeout=4,
        )
    )
    assert calls == [
        {
            "device_id": "cloud-phone",
            "task": "t",
            "output_schema": ExampleOutput.model_json_schema(),
            "max_steps": 3,
        }
    ]
    assert isinstance(result, ExecutionResult)
    assert (result.task_id, result.success, result.output.ok, result.steps) == (
        "task-z",
        True,
        True,
        4,
    )


def test_cloud_operator_timeout_is_typed(cloud_phone):
    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            return SimpleNamespace(id="task-timeout")

        async def get_status(self, task_id, **kwargs):
            return SimpleNamespace(status="running", terminal=False)

    with pytest.raises(CloudTaskTimeout, match="task-timeout.*did not finish"):
        asyncio.run(
            CloudAgentOperator(client=SimpleNamespace(tasks=Tasks())).do(
                cloud_phone,
                "t",
                timeout=0,
            )
        )


def test_cloud_warning_callback_cannot_replace_timeout(cloud_phone):
    def warning(message):
        raise RuntimeError("callback failed")

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            await asyncio.Event().wait()

    with pytest.raises(CloudTaskTimeout):
        asyncio.run(
            CloudAgentOperator(
                client=SimpleNamespace(tasks=Tasks()), on_task_warning=warning
            ).do(cloud_phone, "t", timeout=0.01)
        )


@pytest.mark.parametrize("slow_phase", ["submit", "status"])
def test_cloud_operator_timeout_bounds_submit_and_status(slow_phase, cloud_phone):
    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            if slow_phase == "submit":
                await asyncio.sleep(0.05)
            return SimpleNamespace(id="slow-task")

        async def get_status(self, task_id, **kwargs):
            if slow_phase == "status":
                await asyncio.sleep(0.05)
            return SimpleNamespace(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                steps=1,
            )

    with pytest.raises(CloudTaskTimeout):
        asyncio.run(
            CloudAgentOperator(client=SimpleNamespace(tasks=Tasks())).do(
                cloud_phone,
                "t",
                timeout=0.01,
            )
        )


def test_cloud_invalid_output_returns_failed_typed_result(cloud_phone):
    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            return SimpleNamespace(id="task-invalid")

        async def get_status(self, task_id, **kwargs):
            return SimpleNamespace(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                output={"ok": "not-a-bool"},
                steps=1,
            )

    result = asyncio.run(
        CloudAgentOperator(client=SimpleNamespace(tasks=Tasks())).do(
            cloud_phone,
            "t",
            output=ExampleOutput,
            timeout=1,
        )
    )
    assert isinstance(result, ExecutionResult)
    assert result.success is False and result.output is None
    assert "validation error" in result.answer


T = TypeVar("T", bound=BaseModel)


class InputOperator(Operator):
    def __init__(
        self,
        task: ExecutionResult[ExpectationVerdict],
        *,
        tools: Sequence[Extension] = (),
    ) -> None:
        super().__init__(tools=tools)
        self.task = task
        self.checked: list[Device] = []
        self.executed: list[tuple[Device, str, object, int | None, float | None]] = []

    def check(self, device: Device) -> None:
        self.checked.append(device)

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        self.executed.append((device, instruction, output, max_steps, timeout))
        await device.tap(1, 2)
        await device.type("hello world")
        await device.swipe(1, 2, 3, 4)
        return cast(ExecutionResult[T], self.task)


@pytest.mark.anyio
async def test_do_rejects_vault_bound_to_a_different_handle() -> None:
    driver = FakeDriver()
    typed = []

    async def record(phone, event):
        if event.action.name == "type_secret":
            typed.append(phone)

    class SecretOperator(Operator):
        async def _execute(self, device, instruction, **kwargs):
            tool = next(
                tool for tool in self.tools() if tool.name == "credential_type_field"
            )
            await tool.invoke({"id": "/login", "field": "password"})
            return ExecutionResult(success=True, device="Device")

    async with (
        fake_device(driver=driver) as first,
        fake_device() as second,
        first.use_action_hooks(after=record),
    ):
        assert first.device_id == second.device_id
        vault = DictCredentials({"login": "synthetic-password"})
        operator = SecretOperator(tools=[await vault.get("/login")])
        operator.preflight(first)
        with pytest.raises(ExtensionBindError, match="different device"):
            await operator.do(second, "enter credential")
    assert typed == []
    assert driver.calls == []


@pytest.mark.anyio
async def test_do_rejects_missing_verb_before_check_or_execution() -> None:
    class ClipboardExtension(Extension):
        requires = frozenset({"get_clipboard"})

    task = ExecutionResult[ExpectationVerdict](success=True, device="Device")
    operator = InputOperator(task, tools=[ClipboardExtension()])
    async with fake_device() as phone:
        with pytest.raises(ExtensionBindError, match="get_clipboard"):
            await operator.do(phone, "read clipboard")
    assert operator.checked == []
    assert operator.executed == []


@pytest.mark.anyio
async def test_preflight_rejects_closed_extension() -> None:
    extension = Extension()
    await extension.close()
    async with fake_device() as phone:
        with pytest.raises(ExtensionClosed):
            Operator(tools=[extension]).preflight(phone)


def test_unbound_vault_preflight_does_not_require_typing() -> None:
    phone = fake_device(driver=FakeDriver(supported=()))
    assert not phone.supports("type_secret")
    vault = DictCredentials({"login": "synthetic-password"})
    operator = Operator(tools=[])
    operator.preflight(phone)
    assert not operator.tools() and not hasattr(vault, "device")
    selected = Operator(tools=[asyncio.run(vault.get("/login"))])
    with pytest.raises(ExtensionBindError, match="type_secret"):
        selected.preflight(phone)


@pytest.mark.anyio
async def test_do_keeps_device_identity_and_core_hooks() -> None:
    driver = FakeDriver()
    task = ExecutionResult[ExpectationVerdict](success=True, device="Device")
    operator = InputOperator(task)
    recorded: list[tuple[Device, str]] = []

    async def record(device: Device, event: ActionEvent) -> None:
        recorded.append((device, event.action.name))

    async with fake_device(driver=driver) as phone:
        async with phone.use_action_hooks(after=record):
            assert await operator.do(phone, "type", max_steps=4, timeout=2) is task
    assert operator.checked == [phone]
    assert operator.executed == [(phone, "type", None, 4, 2)]
    assert [name for name, _, _ in driver.calls] == ["tap", "input_text", "swipe"]
    assert recorded == [(phone, "tap"), (phone, "type"), (phone, "swipe")]


@pytest.mark.anyio
async def test_operator_base_raises_without_implementation() -> None:
    async with fake_device() as phone:
        with pytest.raises(
            OperatorNotAvailable, match="from mobilerun_agents import MobilerunAgent"
        ):
            await Operator().do(phone, "hello")


@pytest.mark.anyio
@pytest.mark.parametrize("passed", [True, False])
async def test_expect_requests_structured_verdict(passed: bool) -> None:
    task = ExecutionResult[ExpectationVerdict](
        success=True,
        output=ExpectationVerdict(passed=passed, reason="evidence"),
        device="Device",
    )
    operator = InputOperator(task)
    async with fake_device() as phone:
        if passed:
            result = await operator.expect(phone, "a blue button exists", timeout=3)
            assert isinstance(result, ExpectationResult) and result.passed
        else:
            with pytest.raises(ExpectationFailed, match="evidence") as caught:
                await operator.expect(phone, "a blue button exists", timeout=3)
            assert caught.value.result.reason == "evidence"
    [(executed_phone, instruction, output, steps, timeout)] = operator.executed
    assert (executed_phone, output, steps, timeout) == (
        phone,
        ExpectationVerdict,
        None,
        3,
    )
    assert "a blue button exists" in instruction
    assert operator.checked == [phone]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("success", "answer"), [(True, "passed=true text"), (False, "task failed")]
)
async def test_expect_without_verdict_is_inconclusive(
    success: bool, answer: str
) -> None:
    task = ExecutionResult[ExpectationVerdict](
        success=success, answer=answer, device="Device"
    )
    async with fake_device() as phone:
        with pytest.raises(ExpectationInconclusive) as caught:
            await InputOperator(task).expect(phone, "Settings is open")
    assert caught.value.condition == "Settings is open"
    assert caught.value.task is task
    assert answer not in str(caught.value)


class NativeExtension(Extension):
    cloud_native = True

    def __init__(
        self, name: str, references: tuple[CloudCredentialReference, ...]
    ) -> None:
        super().__init__(name=name)
        self.references = references
        self.reads = 0

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        self.reads += 1
        return CloudTaskInputs(self.references)

    async def on_close(self) -> None:
        pytest.fail("operator must not close borrowed extensions")

    @tool(to_atomic=lambda _: pytest.fail("cloud must not expand tools"))
    async def local_tool(self) -> None:
        pytest.fail("cloud must not invoke local tools")


@pytest.fixture
def cloud_phone(monkeypatch: pytest.MonkeyPatch) -> Device:
    phone = fake_device(driver=FakeDriver(device_id="cloud-phone"))
    monkeypatch.setattr(phone, "cloud_resolvable", True)
    metadata = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(phone, "info", lambda: metadata)
    return phone


@pytest.mark.anyio
async def test_cloud_do_rejects_pairing_from_cloud_native_override(
    cloud_phone: Device,
) -> None:
    bound_phone = fake_device()

    class BoundExtension(NativeExtension):
        def check_bind(self, device: Device, *, native: bool = True) -> None:
            super().check_bind(device, native=native)
            if device is not bound_phone:
                raise ExtensionBindError("extension is bound to another handle")

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            pytest.fail("a rejected pairing must not submit a task")

    extension = BoundExtension("bound", ())
    client = cast(AsyncMobilerun, SimpleNamespace(tasks=Tasks()))
    operator = CloudAgentOperator(client=client, tools=[extension])

    with pytest.raises(ExtensionBindError, match="bound to another handle"):
        await operator.do(cloud_phone, "noop")
    assert extension.reads == 0


@pytest.mark.anyio
@pytest.mark.parametrize("binding", ["unbound", "same", "different", "closed"])
async def test_cloud_vault_preflight_ignores_only_native_verbs(
    monkeypatch: pytest.MonkeyPatch, cloud_phone: Device, binding: str
) -> None:
    def supports(verb: str) -> bool:
        return False

    monkeypatch.setattr(cloud_phone, "supports", supports)
    target = {"same": cloud_phone, "different": fake_device()}.get(binding)
    vault = Extension(name="vault")
    vault.cloud_native = True
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, object()),
        tools=[vault, FakeCredential("app", "work", ["password"])],
    )
    if target is not None:
        operator._bind_resources(target)
    if binding == "closed":
        await vault.close()
        with pytest.raises(ExtensionClosed):
            operator.preflight(cloud_phone)
    elif binding == "different":
        with pytest.raises(ExtensionBindError, match="different device"):
            operator.preflight(cloud_phone)
    else:
        operator.preflight(cloud_phone)
        assert operator._bound_device() is cloud_phone


@pytest.mark.anyio
@pytest.mark.filterwarnings("error::DeprecationWarning")
async def test_cloud_do_submits_reference_inputs_without_deprecation(
    cloud_phone: Device,
) -> None:
    submissions = []
    started: list[str] = []

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            submissions.append(kwargs)
            return SimpleNamespace(id="task-x")

        async def get_status(self, task_id, **kwargs):
            assert task_id == "task-x"
            return SimpleNamespace(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                output={"ok": True},
                steps=4,
            )

    client = cast(AsyncMobilerun, SimpleNamespace(tasks=Tasks()))
    first = NativeExtension("first", (CloudCredentialReference("app", "work"),))
    second = NativeExtension(
        "second",
        (
            CloudCredentialReference("app", "work"),
            CloudCredentialReference("app", "home"),
            CloudCredentialReference("other", "work"),
        ),
    )
    operator = CloudAgentOperator(
        client=client,
        tools=[first, second],
        on_task_started=started.append,
    )
    result = await operator.do(
        cloud_phone, "instruction", output=ExampleOutput, max_steps=6, timeout=1
    )
    assert started == ["task-x"]
    assert (first.reads, second.reads) == (1, 1)
    assert submissions == [
        {
            "device_id": "cloud-phone",
            "task": "instruction",
            "max_steps": 6,
            "output_schema": ExampleOutput.model_json_schema(),
            "credentials": [
                {"package_name": "app", "credential_names": ["home", "work"]},
                {"package_name": "other", "credential_names": ["work"]},
            ],
        }
    ]
    assert (result.task_id, result.success, result.output, result.device) == (
        "task-x",
        True,
        ExampleOutput(ok=True),
        type(cloud_phone).__name__,
    )


class RecordingTasks(StreamedTasks):
    def __init__(self) -> None:
        self.submissions: list[dict] = []

    async def run(self, **kwargs):
        self.submissions.append(kwargs)
        return SimpleNamespace(id="task-x")

    async def get_status(self, task_id, **kwargs):
        return SimpleNamespace(
            status="completed",
            terminal=True,
            succeeded=True,
            message="done",
            output=None,
            steps=1,
        )


@pytest.mark.anyio
async def test_cloud_do_rejects_mixed_resource_sources_before_submission(
    cloud_phone: Device,
) -> None:
    tasks = RecordingTasks()
    work = FakeCredential("app", "work", ["password"], id="shared")
    mailbox = FakeMailbox("a@b.c", id="shared")

    class Selected(Extension):
        cloud_native = True

        async def cloud_task_resources(self):
            return [work, FakeMailbox("other@b.c", id="other"), mailbox]

    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=[work, Selected(), mailbox],
    )
    with pytest.raises(OperatorNotSupported, match="selected resources"):
        await operator.do(cloud_phone, "instruction", timeout=1)
    assert tasks.submissions == []


@pytest.mark.anyio
async def test_cloud_do_rejects_all_thirty_three_selected_rows_before_submission(
    monkeypatch: pytest.MonkeyPatch, cloud_phone: Device
) -> None:
    from uuid import UUID

    ids = [str(UUID(int=n + 1)) for n in range(33)]
    requests = []

    def page(request):
        requests.append(dict(request.url.params))
        number = int(request.url.params["page"])
        rows = [
            {
                "id": uid,
                "packageName": f"com.app{n}",
                "credentialName": "login",
                "fields": [{"fieldType": "password", "value": "value-canary"}],
            }
            for n, uid in enumerate(ids)
        ]
        return httpx.Response(
            200,
            json={
                "items": rows[(number - 1) * 20 : number * 20],
                "pagination": {
                    "page": number,
                    "hasNext": number == 1,
                    "hasPrev": number > 1,
                    "pages": 2,
                    "total": 33,
                    "pageSize": 20,
                },
            },
        )

    async with AsyncMobilerun(
        api_key="offline",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(page)),
    ) as sdk:
        selected = [row async for row in list_credentials(sdk)]
    assert requests == [{"page": str(i), "values": "false"} for i in (1, 2)]
    tasks = RecordingTasks()
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=selected,
    )
    (tool,) = operator.tools()
    assert tool.name == "credential_type_field"
    assert tool.input_schema["properties"]["id"]["enum"] == ids
    assert "value-canary" not in repr(await operator.context())
    with pytest.raises(OperatorNotSupported, match="selected resources"):
        await operator.do(cloud_phone, "instruction", timeout=1)
    assert tasks.submissions == []


@pytest.mark.anyio
async def test_cloud_do_rejects_local_credentials_before_any_request(
    monkeypatch: pytest.MonkeyPatch, cloud_phone: Device, tmp_path
) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text("app:\n  work:\n    password: file-canary\n")
    path.chmod(0o600)
    tasks = RecordingTasks()
    local = await FileCredentials(path).get("app/work")

    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=[local],
    )
    with pytest.raises(OperatorNotSupported, match="non-cloud-native"):
        await operator.do(cloud_phone, "instruction", timeout=1)
    assert tasks.submissions == []


@pytest.mark.anyio
async def test_cloud_do_resolves_refs_before_any_request_for_forced_local(
    monkeypatch: pytest.MonkeyPatch, cloud_phone: Device, tmp_path
) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text("app:\n  work:\n    password: file-canary\n")
    path.chmod(0o600)
    tasks = RecordingTasks()

    class Forced(Extension):
        async def cloud_task_resources(self):
            return [await FileCredentials(path).get("app/work")]

    extension = Forced()
    extension.cloud_native = True
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=[extension],
    )
    with pytest.raises(NotCloudResolvable) as caught:
        await operator.do(cloud_phone, "instruction", timeout=1)
    assert tasks.submissions == []
    assert "file-canary" not in str(caught.value)


@pytest.mark.anyio
async def test_cloud_do_without_resources_sends_neither_ids_nor_references(
    cloud_phone: Device,
) -> None:
    class Plain(Extension):
        cloud_native = True

    tasks = RecordingTasks()
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=[Plain(name="plain")],
    )
    await operator.do(cloud_phone, "instruction", timeout=1)
    assert tasks.submissions == [{"device_id": "cloud-phone", "task": "instruction"}]


@pytest.mark.anyio
async def test_cloud_rejects_local_target_or_extensions_before_reading_inputs(
    cloud_phone: Device,
) -> None:
    native = NativeExtension("native", ())
    client = cast(AsyncMobilerun, object())
    async with fake_device() as phone:
        with pytest.raises(OperatorNotSupported, match="is not a cloud device"):
            await CloudAgentOperator(client=client, tools=[native]).do(phone, "noop")
    with pytest.raises(OperatorNotSupported, match="local_only"):
        await CloudAgentOperator(
            client=client, tools=[native, Extension(name="local_only")]
        ).do(cloud_phone, "noop")
    assert native.reads == 0
