"""Offline local task lifetime and failure contracts."""

import asyncio
import gc
import logging
from weakref import ref

import pytest
from mobilerun_core.domains import ResourceNotFound, wait_or_stop
from mobilerun_core.testing import FakeDevice
from mobilerun_sdk.sdk import WaitFailureError, WaitTimeoutError
from pydantic import BaseModel

from mobilerun import Tasks
from mobilerun.core.operator import Operator
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.results import ExecutionResult

pytestmark = pytest.mark.anyio


class GatedOperator(Operator):
    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def _execute(self, device, instruction, **options):
        self.started.set()
        try:
            await self.release.wait()
        finally:
            self.cleaned.set()
        return ExecutionResult(device=device.id, success=True, answer=instruction)


async def test_agent_run_returns_a_task_and_forwards_options():
    class Output(BaseModel):
        order: str

    class Agent(Operator):
        async def _execute(self, device, instruction, *, output, max_steps, timeout):
            assert device is phone
            assert instruction == "Find the order"
            assert output is Output
            assert max_steps == 3
            assert timeout == 30
            return ExecutionResult(
                device=device.id,
                success=True,
                answer="Found",
                output=Output(order="A-17"),
            )

    async with FakeDevice.build() as phone:
        started = await Agent().run(
            device=phone,
            task="Find the order",
            output_schema=Output,
            max_steps=3,
            execution_timeout=30,
        )
        status = await started.wait()
        assert status.message == "Found"
        assert status.output == {"order": "A-17"}


async def test_dropped_task_finishes_after_garbage_collection():
    suspended = asyncio.Event()
    finished = asyncio.Event()
    gate_ref = None

    class Agent(Operator):
        async def _execute(self, device, instruction, **options):
            nonlocal gate_ref
            gate = asyncio.get_running_loop().create_future()
            gate_ref = ref(gate)
            suspended.set()
            await gate
            finished.set()
            return ExecutionResult(device=device.id, success=True)

    async with FakeDevice.build() as phone:
        await Agent().run(device=phone, task="Finish in the background")
        await suspended.wait()
        gc.collect()
        gate = gate_ref()
        assert gate is not None
        gate.set_result(None)
        await asyncio.wait_for(finished.wait(), timeout=1)


async def test_invalid_options_do_not_start_tasks():
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        tasks = Tasks(device=phone, agent=operator)
        with pytest.raises(ValueError, match="device_id"):
            await tasks.run(task="test", device_id="other")
        with pytest.raises(TypeError, match="extensions"):
            await tasks.run(task="test", extensions=[phone])
        with pytest.raises(TypeError, match="unexpected keyword argument 'vision'"):
            await tasks.run(task="test", vision=True)
        with pytest.raises(TypeError, match="output_schema"):
            await tasks.run(task="test", output_schema={})
        await asyncio.sleep(0)
        assert not operator.started.is_set()
        assert [item async for item in tasks.list()] == []


async def test_operator_class_is_rejected_at_construction():
    async with FakeDevice.build() as phone:
        with pytest.raises(TypeError) as failure:
            Tasks(device=phone, agent=GatedOperator)
        assert (
            str(failure.value)
            == "agent must be an instance, for example MobilerunAgent()"
        )


async def test_stop_before_start_and_manager_scope():
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        tasks = Tasks(device=phone, agent=operator)
        first = await tasks.run(task="first")
        assert (await first.stop()).cancelled
        assert not operator.started.is_set()
        assert not (await first.stop()).cancelled
        assert (await wait_or_stop(first)).status == "cancelled"
        second = await tasks.run(task="second")
        await second.stop()
        assert await tasks.get(first.id) is first
        assert [item async for item in tasks.list()] == [first, second]

        with pytest.raises(ResourceNotFound):
            await Tasks(device=phone, agent=operator).get(first.id)


async def test_grant_from_different_handle_fails_even_with_same_device_id():
    async with FakeDevice.build() as phone, FakeDevice.build() as other:
        assert other.id == phone.id
        foreign = Tasks(device=other, agent=Operator(extensions=[phone.tap]))
        wrong = await foreign.run(task="test", device_id=phone.id)
        status = await wait_or_stop(wrong)
        assert status.status == "failed" and status.terminal
        assert status.failure_code == "agent_failed"
        assert status.message == "Resources select a different device"
        with pytest.raises(WaitFailureError) as failure:
            await wrong.wait()
        assert str(failure.value) == (
            "Local task failed: Resources select a different device"
        )
        assert isinstance(failure.value.__cause__, ExtensionBindError)


async def test_plugin_timeout_is_observed_before_wait_without_private_text(
    caplog, monkeypatch
):
    class TimedOut(Operator):
        async def _execute(self, device, instruction, **options):
            raise TimeoutError("private text")

    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)
    async with FakeDevice.build() as phone:
        with caplog.at_level(logging.DEBUG, logger="mobilerun.core.operator.task"):
            started = await Tasks(device=phone, agent=TimedOut()).run(
                task="test", execution_timeout=30
            )
            await asyncio.wait({started._run})
        assert f"Local task {started.id} failed: TimeoutError" in caplog.messages
        assert "private text" not in caplog.text
        status = await wait_or_stop(started)
        assert status.failure_code == "agent_failed"
        assert status.message == "TimeoutError"
        with pytest.raises(WaitFailureError) as failure:
            await started.wait()
        assert str(failure.value) == "Local task failed: TimeoutError"
        assert isinstance(failure.value.__cause__, TimeoutError)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
async def test_wait_validates_both_intervals_even_after_completion(value):
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        operator.release.set()
        started = await Tasks(device=phone, agent=operator).run(task="ok")
        await started.wait()
        with pytest.raises(ValueError, match="timeout"):
            await started.wait(timeout=value)
        with pytest.raises(ValueError, match="poll_interval"):
            await started.wait(poll_interval=value)


async def test_waiters_do_not_cancel_each_other_or_execution():
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        started = await Tasks(device=phone, agent=operator).run(task="ok")
        waiter = asyncio.create_task(started.wait())
        survivor = asyncio.create_task(started.wait())
        await operator.started.wait()
        with pytest.raises(WaitTimeoutError):
            await started.wait(timeout=0.001)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not operator.cleaned.is_set()
        operator.release.set()
        assert (await survivor).message == "ok"


async def test_wait_or_stop_deadline_cleans_up_and_settles_other_waiters():
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        started = await Tasks(device=phone, agent=operator).run(task="test")
        waiter = asyncio.create_task(started.wait())
        await operator.started.wait()
        with pytest.raises(WaitTimeoutError):
            await wait_or_stop(started, timeout=0.001)
        assert operator.cleaned.is_set()
        with pytest.raises(WaitFailureError) as failure:
            await waiter
        assert str(failure.value) == "Local task was cancelled"
        assert failure.value.response.status == "cancelled"


async def test_execution_timeout_is_a_terminal_failure():
    async with FakeDevice.build() as phone:
        operator = GatedOperator()
        tasks = Tasks(device=phone, agent=operator)
        started = await tasks.run(task="test", execution_timeout=0)
        status = await wait_or_stop(started)
        assert operator.cleaned.is_set()
        assert status.status == "failed" and status.terminal
        assert status.failure_code == "execution_timeout"
        assert status.message == "Execution deadline expired"


async def test_unsuccessful_result_preserves_answer_and_steps():
    class Failed(Operator):
        async def _execute(self, device, instruction, **options):
            return ExecutionResult(
                device=device.id, success=False, answer="missing", steps=2
            )

    async with FakeDevice.build() as phone:
        started = await Tasks(device=phone, agent=Failed()).run(task="find")
        status = await wait_or_stop(started)
        assert status.status == "failed" and not status.succeeded
        assert (status.message, status.steps, status.failure_code) == (
            "missing",
            2,
            "agent_failed",
        )
        with pytest.raises(WaitFailureError) as failure:
            await started.wait()
        assert str(failure.value) == "Local task failed: missing"


async def test_unsuccessful_result_without_answer_reports_failure_code():
    class Failed(Operator):
        async def _execute(self, device, instruction, **options):
            return ExecutionResult(device=device.id, success=False, answer=None)

    async with FakeDevice.build() as phone:
        started = await Tasks(device=phone, agent=Failed()).run(task="find")
        with pytest.raises(WaitFailureError) as failure:
            await started.wait()
        assert str(failure.value) == "Local task failed: agent_failed"
