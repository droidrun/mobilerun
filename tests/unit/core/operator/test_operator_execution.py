"""Explicit operator pairing, cloud task execution and structured expectations."""

import ast
import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TypeVar, cast

import httpx
import pytest
from mobilerun_core import ActionEvent, AsyncDevice
from mobilerun_sdk import AsyncMobilerun, NotFoundError, UnprocessableEntityError
from pydantic import BaseModel

from mobilerun.clients.cloud.resources.tasks import Tasks as TaskResource
from mobilerun.core.credentials import CloudCredentials, DictCredentials
from mobilerun.core.extensions import Extension, function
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
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)
from tests.support.devices import FakeDriver, fake_device
from tests.support.paths import REPO_ROOT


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

    async def stop(self, task_id):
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

        async def get_status(self, task_id):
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

        async def get_status(self, task_id):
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

        async def get_status(self, task_id):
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

        async def get_status(self, task_id):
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
        extensions: Sequence[Extension] = (),
    ) -> None:
        super().__init__(extensions=extensions)
        self.task = task
        self.checked: list[AsyncDevice] = []
        self.executed: list[
            tuple[AsyncDevice, str, object, int | None, float | None]
        ] = []

    def check(self, device: AsyncDevice) -> None:
        self.checked.append(device)

    async def _execute(
        self,
        device: AsyncDevice,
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
                tool for tool in self.tools() if tool.name == "vault.type_secret_login"
            )
            await tool.invoke({})
            return ExecutionResult(success=True, device="AsyncDevice")

    async with (
        fake_device(driver=driver) as first,
        fake_device() as second,
        first.use_action_hooks(after=record),
    ):
        assert first.device_id == second.device_id
        vault = DictCredentials({"login": "synthetic-password"}, device=first)
        operator = SecretOperator(extensions=[vault])
        with pytest.raises(ExtensionBindError, match="different device"):
            await operator.do(second, "enter credential")
    assert typed == []
    assert driver.calls == []


@pytest.mark.anyio
async def test_do_rejects_missing_verb_before_check_or_execution() -> None:
    class ClipboardExtension(Extension):
        requires = frozenset({"get_clipboard"})

    task = ExecutionResult[ExpectationVerdict](success=True, device="AsyncDevice")
    operator = InputOperator(task, extensions=[ClipboardExtension()])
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
            Operator(extensions=[extension]).preflight(phone)


def test_unbound_vault_preflight_does_not_require_typing() -> None:
    phone = fake_device(driver=FakeDriver(supported=()))
    assert not phone.supports("type_secret")
    vault = DictCredentials({"login": "synthetic-password"})
    Operator(extensions=[vault]).preflight(phone)
    assert vault.device is None


@pytest.mark.anyio
async def test_do_keeps_device_identity_and_core_hooks() -> None:
    driver = FakeDriver()
    task = ExecutionResult[ExpectationVerdict](success=True, device="AsyncDevice")
    operator = InputOperator(task)
    recorded: list[tuple[AsyncDevice, str]] = []

    async def record(device: AsyncDevice, event: ActionEvent) -> None:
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
            OperatorNotAvailable, match="from mobilerun_agents import AgentOperator"
        ):
            await Operator().do(phone, "hello")


@pytest.mark.anyio
@pytest.mark.parametrize("passed", [True, False])
async def test_expect_requests_structured_verdict(passed: bool) -> None:
    task = ExecutionResult[ExpectationVerdict](
        success=True,
        output=ExpectationVerdict(passed=passed, reason="evidence"),
        device="AsyncDevice",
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
        success=success, answer=answer, device="AsyncDevice"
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

    @function(to_atomic=lambda _: pytest.fail("cloud must not expand tools"))
    async def local_tool(self) -> None:
        pytest.fail("cloud must not invoke local tools")


@pytest.fixture
def cloud_phone(monkeypatch: pytest.MonkeyPatch) -> AsyncDevice:
    phone = fake_device(driver=FakeDriver(device_id="cloud-phone"))
    metadata = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(phone, "info", lambda: metadata)
    return phone


@pytest.mark.anyio
async def test_cloud_do_rejects_pairing_from_cloud_native_override(
    cloud_phone: AsyncDevice,
) -> None:
    bound_phone = fake_device()

    class BoundExtension(NativeExtension):
        def check_bind(self, device: AsyncDevice, *, native: bool = True) -> None:
            super().check_bind(device, native=native)
            if device is not bound_phone:
                raise ExtensionBindError("extension is bound to another handle")

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            pytest.fail("a rejected pairing must not submit a task")

    extension = BoundExtension("bound", ())
    client = cast(AsyncMobilerun, SimpleNamespace(tasks=Tasks()))
    operator = CloudAgentOperator(client=client, extensions=[extension])

    with pytest.raises(ExtensionBindError, match="bound to another handle"):
        await operator.do(cloud_phone, "noop")
    assert extension.reads == 0


@pytest.mark.anyio
@pytest.mark.parametrize("binding", ["unbound", "same", "different", "closed"])
async def test_cloud_vault_preflight_ignores_only_native_verbs(
    monkeypatch: pytest.MonkeyPatch, cloud_phone: AsyncDevice, binding: str
) -> None:
    def supports(verb: str) -> bool:
        return False

    monkeypatch.setattr(cloud_phone, "supports", supports)
    target = {"same": cloud_phone, "different": fake_device()}.get(binding)
    vault = CloudCredentials("com.example", client=SimpleNamespace(), device=target)
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, object()), extensions=[vault]
    )
    try:
        if binding == "closed":
            await vault.close()
            with pytest.raises(ExtensionClosed):
                operator.preflight(cloud_phone)
        elif binding == "different":
            with pytest.raises(ExtensionBindError, match="different device"):
                operator.preflight(cloud_phone)
        else:
            operator.preflight(cloud_phone)
        assert vault.device is target
    finally:
        await vault.close()


@pytest.mark.anyio
async def test_cloud_do_submits_only_explicit_reference_inputs(
    cloud_phone: AsyncDevice,
) -> None:
    submissions = []
    started: list[str] = []

    class Tasks(StreamedTasks):
        async def run(self, **kwargs):
            submissions.append(kwargs)
            return SimpleNamespace(id="task-x")

        async def get_status(self, task_id):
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
        extensions=[first, second],
        on_task_started=started.append,
    )
    result = await operator.do(
        cloud_phone, "instruction", output=ExampleOutput, max_steps=6, timeout=1
    )
    assert (result.task_id, result.success, result.output, result.device) == (
        "task-x",
        True,
        ExampleOutput(ok=True),
        "AsyncDevice",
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


@pytest.mark.anyio
async def test_cloud_rejects_local_target_or_extensions_before_reading_inputs(
    cloud_phone: AsyncDevice,
) -> None:
    native = NativeExtension("native", ())
    client = cast(AsyncMobilerun, object())
    async with fake_device() as phone:
        with pytest.raises(OperatorNotSupported, match="is not a cloud device"):
            await CloudAgentOperator(client=client, extensions=[native]).do(
                phone, "noop"
            )
    with pytest.raises(OperatorNotSupported, match="local_only"):
        await CloudAgentOperator(
            client=client, extensions=[native, Extension(name="local_only")]
        ).do(cloud_phone, "noop")
    assert native.reads == 0
