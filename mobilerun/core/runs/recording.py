"""Scoped recording modes built on device action and Framework tool hooks."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    asynccontextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, ClassVar, Self
from uuid import uuid4

from mobilerun_core import Action, ActionCall, ActionEvent, Device
from pydantic import JsonValue
from pydantic_core import to_jsonable_python

from mobilerun.config.settings import get_settings
from mobilerun.models import (
    Actor,
    DeviceInfo,
    RunKind,
    RunRecord,
    RunStatus,
    RunStep,
)
from mobilerun.models.recording import RECORDING_SCHEMA_VERSION
from mobilerun.models.tool_call import ToolCall, ToolEvent
from mobilerun.utils.recording.policy import recording_policy
from mobilerun.utils.tools.dispatch import tool_hooks

from .evidence import Phase, ScreenFiles, ScreenSample
from .outcome import ExtensionOutcome
from .writer import RunWriter

if TYPE_CHECKING:
    from mobilerun.core.extensions import Extension

logger = logging.getLogger(__name__)


@dataclass
class _ToolScope:
    action: Action
    before: ScreenSample | None
    unserializable_args: list[str]
    active: bool = True


class ActionRecording:
    """Record action timings and outcomes on an existing, caller-owned device."""

    _active: ClassVar[ContextVar[tuple[ActionRecording, ...]]] = ContextVar(
        "active_action_recordings", default=()
    )

    def __init__(
        self,
        device: Device,
        *,
        runs_dir: Path | None = None,
        kind: RunKind = "recording",
        source_macro: str | None = None,
        by: Actor = "script",
        extensions: Sequence[Extension] | None = None,
    ) -> None:
        self.device = device
        self._extensions = tuple(extensions) if extensions is not None else None
        self._by = by
        self._start: datetime | None = None
        self._run_id = uuid4().hex
        self._runs_dir = runs_dir if runs_dir is not None else get_settings().runs_dir
        self._hooks: AsyncExitStack | None = None
        self._finished = False
        self._faulted = False
        self._tools: ContextVar[tuple[_ToolScope | None, ...]] = ContextVar(
            "recording_tools", default=()
        )

        def record() -> RunRecord:
            info = device.info()
            return RunRecord(
                schema_version=RECORDING_SCHEMA_VERSION,
                run_id=self._run_id,
                kind=kind,
                source_macro=(
                    self._safe_text(source_macro) if source_macro is not None else None
                ),
                device=DeviceInfo(
                    platform=self._safe_text(info.platform),
                    identifier=self._safe_text(info.id),
                ),
                started_at=self._start or datetime.now(UTC),
            )

        self._writer = RunWriter(record, self._runs_dir)

    def _safe_text(self, value: object) -> str:
        return value if isinstance(value, str) else "unknown"

    async def __aenter__(self) -> Self:
        if self._finished:
            raise RuntimeError("A finished recording cannot be reopened")
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                self.device.use_action_hooks(
                    before=self.before_action, after=self.after_action
                )
            )
            await stack.enter_async_context(
                tool_hooks(before=self._before_tool, after=self._after_tool)
            )
            token = self._active.set((*self._active.get(), self))
            stack.callback(self._active.reset, token)
            self._hooks = stack.pop_all()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if self._hooks is not None:
                try:
                    await self._hooks.__aexit__(exc_type, exc, tb)
                finally:
                    self._hooks = None
        finally:
            status: RunStatus = "cancelled"
            if exc is not None and not isinstance(exc, asyncio.CancelledError):
                status = "failed"
            try:
                self.finish(status)
            except Exception:
                if exc is None:
                    raise
                exc.add_note("Recording cleanup also failed.")

    @property
    def extensions(self) -> tuple[Extension, ...]:
        """Explicit extension instances supplied to the recorder."""
        return self._extensions or ()

    @classmethod
    def _for_extension(cls, extension: Extension) -> ActionRecording | None:
        for recorder in reversed(cls._active.get()):
            if recorder._hooks is not None and recorder._includes_extension(extension):
                return recorder
        return None

    def _includes_extension(self, extension: object) -> bool:
        return self._extensions is None or any(
            item is extension for item in self._extensions
        )

    @property
    def run_dir(self) -> Path:
        """The artifact path, even before the first recorded action."""
        return self._runs_dir / self._run_id

    @property
    def step_index(self) -> int:
        """Index of the last committed row, or zero."""
        return self._writer.step_index

    def collect_steps(self) -> AbstractContextManager[list[int]]:
        """Collect rows committed within this scope and its child tasks."""
        return self._writer.collect_steps()

    def start_run(self) -> Path | None:
        """Publish an empty run for another sink; a recording veto still applies."""
        if self._allowed():
            return self._writer.start()
        return None

    def finish(self, status: RunStatus, failed_step: int | None = None) -> None:
        """Finalize the run; the context exit detaches the hooks."""
        if status == "running":
            raise ValueError("A finished run requires a terminal status")
        if not self._finished:
            if status == "failed" and not self._faulted and self._allowed():
                self._writer.start()
            self._writer.finish(
                "failed" if self._faulted else status, failed_step=failed_step
            )
            self._finished = True

    def _allowed(self) -> bool:
        return self._hooks is not None and not self._finished and recording_policy()[0]

    def _in_tool(self) -> bool:
        return any(scope is not None and scope.active for scope in self._tools.get())

    async def before_action(self, device: Device, call: ActionCall) -> None:
        """Reject new actions on a faulted writer before they dispatch."""
        if self._allowed() and self._faulted:
            raise RuntimeError("Recording sink failed; finish the run")

    async def after_action(self, device: Device, event: ActionEvent) -> None:
        """Persist one native outcome. Override and call super to add a custom mode."""
        if not self._allowed() or self._in_tool():
            return
        action = event.action
        args = {}
        unserializable_args = []
        for name, value in action.arguments.items():
            if (
                action.name == "tap_element"
                and name == "element"
                and (event.exception is not None or event.result is False)
            ):
                continue
            try:
                args[name] = to_jsonable_python(value)
            except Exception:
                unserializable_args.append(name)
        if unserializable_args:
            logger.warning(
                "Action %s has unserializable arguments: %s",
                action.name,
                ", ".join(unserializable_args),
            )
        await self._write(
            replace(event, action=Action(action.name, args, action.scope)),
            self._before_sample(),
            unserializable_args=unserializable_args,
        )

    def _before_sample(self) -> ScreenSample | None:
        return None

    async def _sample(self, *, after: bool = False) -> ScreenSample | None:
        return None

    async def _write(
        self,
        event: ActionEvent,
        before: ScreenSample | None,
        *,
        unserializable_args: list[str] | None = None,
    ) -> None:
        try:
            after = (
                None
                if isinstance(event.exception, asyncio.CancelledError)
                else await self._sample(after=True)
            )
            if not self._allowed():
                return
            error = (
                type(event.exception).__name__ if event.exception is not None else None
            )
            if event.result is False and error is None:
                error = "returned_false"
            action = event.action
            if action.name == "tap_element" and error is None:
                match event.result:
                    case (x, y) if type(x) is int and type(y) is int:
                        action = Action("tap", {"x": x, "y": y}, "device")
            result: JsonValue = None
            if type(event.result) is bool or (
                action.name == "start_app" and type(event.result) is str
            ):
                result = event.result
            self._start = self._start or event.started_at
            run_dir = self._writer.start()
            index = self.step_index + 1
            screens: dict[Phase, ScreenFiles] = {}
            if before is not None and (files := before.save(run_dir, index, "before")):
                screens["before"] = files
            if after is not None and (files := after.save(run_dir, index, "after")):
                screens["after"] = files
            self._writer.append(
                RunStep(
                    schema_version=RECORDING_SCHEMA_VERSION,
                    i=index,
                    started_at=event.started_at,
                    finished_at=event.finished_at,
                    action=action,
                    ok=error is None,
                    error=self._safe_text(error) if error is not None else None,
                    unserializable_args=unserializable_args or [],
                    result=result,
                    before=before.fingerprint if before is not None else None,
                    after=after.fingerprint if after is not None else None,
                    by=recording_policy()[1] or self._by,
                    screens=screens or None,
                )
            )
        except Exception:
            self._faulted = True
        else:
            return
        # Core chains ordinary hook exceptions. Do not expose the original I/O error,
        # filesystem paths, inputs, or sink exception messages to that chain.
        raise RuntimeError("Recording sink failed")

    async def _before_tool(self, call: ToolCall) -> None:
        scope = None
        # Core records native calls. Atomic aliases rely on the calls they wrap.
        if call.source == "local" or (
            call.source == "extension"
            and not call._atomic
            and self._includes_extension(call._extension)
        ):
            scope = await self._begin_tool(call)
        # Each entered pair needs a slot, even when it produces no row.
        self._tools.set((*self._tools.get(), scope))

    async def _begin_tool(self, call: ToolCall) -> _ToolScope | None:
        if not self._allowed() or self._in_tool():
            return None
        if self._faulted:
            raise RuntimeError("Recording sink failed; finish the run")
        kind = "extension_call" if call.source == "extension" else "tool_call"
        unserializable_args = []
        try:
            projected = to_jsonable_python(dict(call.arguments))
        except Exception:
            # A snapshot is evidence, not a prerequisite for executing the tool.
            projected = None
            for key, value in call.arguments.items():
                try:
                    to_jsonable_python(value)
                except Exception:
                    unserializable_args.append(key)
            if not unserializable_args:
                unserializable_args.append("arguments")
            logger.warning(
                "Action %s has unserializable arguments: %s",
                kind,
                ", ".join(unserializable_args),
            )
        action = Action(
            kind,
            {
                "name": self._safe_text(call._record_as or call.canonical_name),
                "arguments": projected,
            },
            "extension" if call.source == "extension" else "tool",
        )
        return _ToolScope(action, await self._sample(), unserializable_args)

    async def _after_tool(self, event: ToolEvent) -> None:
        *outer, scope = self._tools.get()
        self._tools.set(tuple(outer))
        await self._end_tool(scope, event)

    async def _end_tool(self, scope: _ToolScope | None, event: ToolEvent) -> None:
        if scope is None:
            return
        scope.active = False
        if self._allowed():
            result = (
                False if event.result is False and event.exception is None else None
            )
            await self._write(
                ActionEvent(
                    scope.action,
                    event.started_at,
                    event.finished_at,
                    result,
                    event.exception,
                ),
                scope.before,
                unserializable_args=scope.unserializable_args,
            )

    @asynccontextmanager
    async def record_extension(
        self, name: str, arguments: Mapping[str, object]
    ) -> AsyncIterator[ExtensionOutcome]:
        """Group one authorized, validated tool call; await all its child work inside."""
        call = ToolCall(name, name, arguments, "extension")
        outcome = ExtensionOutcome()
        scope = await self._begin_tool(call)
        token = self._tools.set((*self._tools.get(), scope))
        started = datetime.now(UTC)
        failure: BaseException | None = None
        try:
            yield outcome
        except BaseException as error:
            failure = error
            raise
        finally:
            self._tools.reset(token)
            try:
                await self._end_tool(
                    scope,
                    ToolEvent(
                        call,
                        started,
                        datetime.now(UTC),
                        not outcome.returned_false,
                        failure,
                    ),
                )
            except BaseException:
                if failure is None:
                    raise
                failure.add_note("Writing the recorded tool outcome also failed.")
