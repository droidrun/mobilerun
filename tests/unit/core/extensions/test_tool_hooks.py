import asyncio

import pytest

from mobilerun.core.extensions import (
    Extension,
    ToolCall,
    ToolInvocationError,
    compile_tools,
    run_tool,
    tool,
    tool_dispatch_guard,
    tool_hooks,
)
from mobilerun.core.operator.bindings import bind_actions
from tests.support.devices import fake_device


@pytest.mark.anyio
@pytest.mark.parametrize("source", ["extension", "native", "local"])
async def test_tool_sources_have_one_call_and_outcome(source):
    class Example(Extension):
        _short_tool_names = True

        @tool
        async def submit(self, x: int, y: int) -> bool:
            return True

    calls, events = [], []

    async def before(call):
        calls.append(call)

    async def after(event):
        events.append(event)

    async def local():
        return "ok"

    args = {"x": 1, "y": 2}
    async with tool_hooks(before=before, after=after):
        if source == "extension":
            (compiled,) = compile_tools([Example(name="example")])
            name, result = compiled.name, await compiled.invoke(args)
            canonical = "example.submit"
        elif source == "native":
            (bound,) = bind_actions(fake_device(), ["tap"], wait_duration=0)
            name, result = bound.name, await bound.invoke(args, None)
            canonical = name
        else:
            name = canonical = "submit"
            result = await run_tool(ToolCall(name, name, args, "local"), local)

    (call,) = calls
    (event,) = events
    assert (call.name, call.canonical_name, call.source) == (name, canonical, source)
    assert call.arguments == args
    with pytest.raises(TypeError):
        call.arguments["x"] = 3
    assert event.call is call
    assert event.result is result and event.exception is None
    assert event.started_at <= event.finished_at


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode", ["failure", "cancel", "after_failure", "before_failure"]
)
async def test_tool_hook_failure_and_cancellation(mode):
    events = []
    invoked = False
    primary = ValueError("tool failed")
    secondary = RuntimeError("hook failed")
    started = asyncio.Event()

    async def before(call):
        if mode == "before_failure":
            raise secondary

    async def after(event):
        events.append(event)
        if mode == "after_failure":
            raise secondary

    async def invoke():
        nonlocal invoked
        invoked = True
        if mode == "cancel":
            started.set()
            await asyncio.Future()
        raise primary

    call = ToolCall("local", "local", {}, "local")
    async with tool_hooks(before=before, after=after):
        if mode == "cancel":
            task = asyncio.create_task(run_tool(call, invoke))
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
        else:
            expected = secondary if mode == "before_failure" else primary
            with pytest.raises(type(expected)) as caught:
                await run_tool(call, invoke)
            assert caught.value is expected
    if mode == "before_failure":
        assert not invoked and not events
    else:
        (event,) = events
        assert invoked and event.exception is caught.value and event.result is None


@pytest.mark.anyio
async def test_tool_hooks_unwind_outer_pair_when_inner_before_fails():
    events = []
    failure = RuntimeError("inner before failed")

    async def after(event):
        events.append(event.exception)

    async def reject(call):
        raise failure

    async def invoke():
        pytest.fail("The tool ran after a before hook failed")

    async with tool_hooks(after=after), tool_hooks(before=reject, after=after):
        with pytest.raises(RuntimeError) as caught:
            await run_tool(ToolCall("local", "local", {}, "local"), invoke)

    assert caught.value is failure
    assert events == [failure]


@pytest.mark.anyio
async def test_nested_tools_run_outer_to_inner_then_inner_to_outer():
    order = []

    def observe(label):
        async def before(call):
            order.append((label, "before", call.name))

        async def after(event):
            order.append((label, "after", event.call.name))

        return tool_hooks(before=before, after=after)

    async def inner():
        return True

    async def outer():
        return await run_tool(ToolCall("inner", "inner", {}, "local"), inner)

    async with observe("first"), observe("second"):
        assert await run_tool(ToolCall("outer", "outer", {}, "local"), outer)
    assert order == [
        ("first", "before", "outer"),
        ("second", "before", "outer"),
        ("first", "before", "inner"),
        ("second", "before", "inner"),
        ("second", "after", "inner"),
        ("first", "after", "inner"),
        ("second", "after", "outer"),
        ("first", "after", "outer"),
    ]


@pytest.mark.anyio
async def test_parallel_tool_hook_scopes_are_isolated_and_inherited():
    first_ready, second_ready = asyncio.Event(), asyncio.Event()

    async def worker(name, ready, other_ready):
        seen = []

        async def before(call):
            seen.append(call.name)

        async def invoke():
            return None

        async with tool_hooks(before=before):
            ready.set()
            await other_ready.wait()
            call = ToolCall(name, name, {}, "local")
            await asyncio.create_task(run_tool(call, invoke))
        return seen

    assert await asyncio.gather(
        worker("first", first_ready, second_ready),
        worker("second", second_ready, first_ready),
    ) == [["first"], ["second"]]


@pytest.mark.anyio
async def test_unobserved_dispatch_does_not_build_a_tool_call():
    def build():
        pytest.fail("Built the call without hooks")

    async def invoke():
        return "ok"

    assert await run_tool(build, invoke) == "ok"


@pytest.mark.anyio
async def test_extension_guard_runs_first_and_hook_sees_original_error():
    failure = ValueError("private provider details")
    events = []

    class Example(Extension):
        @tool
        async def submit(self) -> None:
            raise failure

    def deny(info):
        raise PermissionError("denied")

    async def after(event):
        events.append(event)

    extension = Example(name="example")
    async with tool_hooks(after=after):
        with tool_dispatch_guard(deny), pytest.raises(PermissionError):
            await extension.submit()
        assert events == []
        with pytest.raises(ToolInvocationError) as caught:
            await extension.submit()
    (event,) = events
    assert event.exception is failure
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.anyio
async def test_atomic_alias_and_wrapped_tool_are_both_observed():
    names = []

    def aliases(parent):
        async def pick() -> bool:
            return await parent()

        return [pick]

    class Example(Extension):
        @tool(to_atomic=aliases)
        async def submit(self) -> bool:
            return True

    async def before(call):
        names.append((call.name, call.canonical_name))

    (compiled,) = compile_tools([Example(name="example")])
    async with tool_hooks(before=before):
        assert await compiled.invoke({}) is True
    assert names == [
        ("example.pick", "example.submit"),
        ("example.submit", "example.submit"),
    ]
