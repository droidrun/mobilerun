"""Run local device actions chosen by a caller-configured HTTPS agent."""

from __future__ import annotations

import asyncio
import json
import math
from base64 import b64encode
from collections.abc import Collection, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, TypeVar, cast
from uuid import uuid4

import httpx
from mobilerun_core import AsyncDevice, Secret
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import to_jsonable_python

from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import Extension, Tool, compile_tools
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    recording_policy,
    recording_scope,
)
from mobilerun.core.screen import ScreenProvider, ScreenSnapshot
from mobilerun.errors import InvalidParameter, OperatorNotSupported
from mobilerun.errors.tools import ToolArgumentsError
from mobilerun.models.results import ExecutionResult
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.network.quiet import quiet_transport_logs
from mobilerun.utils.tools.dispatch import authorize_tool

from .base import Operator

T = TypeVar("T", bound=BaseModel)


class _ActionResult(TypedDict):
    action: str
    ok: bool
    error: str | None
    result: NotRequired[object]


class _ElementIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int


class RemoteAgentOperator(Operator):
    """Dispatch a trusted agent's decisions, masking screens by default."""

    def __init__(
        self,
        url: str,
        *,
        extensions: Sequence[Extension] = (),
        atomic_tools: bool = False,
        headers: Mapping[str, str | Secret] | None = None,
        include: Collection[Literal["tools", "ui_tree", "screenshot", "context"]] = (
            "tools",
            "ui_tree",
            "screenshot",
            "context",
        ),
        mask: bool = True,
        max_steps: int = 30,
        request_timeout: float | None = None,
        run_timeout: float | None = None,
        max_response_bytes: int | None = None,
        record: bool = True,
        runs_dir: Path | None = None,
        full_evidence: bool = False,
        mask_recording: bool = False,
        recorder: ActionRecording | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(extensions=extensions)
        try:
            endpoint = httpx.URL(url)
        except httpx.InvalidURL:
            endpoint = httpx.URL("")
        if endpoint.scheme != "https" or not endpoint.host or endpoint.userinfo:
            raise InvalidParameter("url", "use HTTPS without URL credentials")
        if type(max_steps) is not int or max_steps < 1:
            raise InvalidParameter("max_steps", "use a positive integer")
        settings = get_settings()
        max_response_bytes = (
            max_response_bytes
            if max_response_bytes is not None
            else settings.MOBILERUN_REMOTE_AGENT_MAX_RESPONSE_BYTES
        )
        if type(max_response_bytes) is not int or max_response_bytes < 1:
            raise InvalidParameter("max_response_bytes", "use a positive integer")
        request_timeout = (
            request_timeout
            if request_timeout is not None
            else settings.MOBILERUN_REMOTE_AGENT_REQUEST_TIMEOUT_SECONDS
        )
        run_timeout = (
            run_timeout
            if run_timeout is not None
            else settings.MOBILERUN_REMOTE_AGENT_RUN_TIMEOUT_SECONDS
        )
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise InvalidParameter("request_timeout", "use a positive finite number")
        if not math.isfinite(run_timeout) or run_timeout <= 0:
            raise InvalidParameter("run_timeout", "use a positive finite number")
        self._url = endpoint
        self._atomic_tools = atomic_tools
        self._headers = dict(headers or {})
        self._include = frozenset(include)
        self._mask = mask
        self._max_steps = max_steps
        self._request_timeout = request_timeout
        self._run_timeout = run_timeout
        self._max_response_bytes = max_response_bytes
        self._record = record
        self._runs_dir = runs_dir
        self._full_evidence = full_evidence
        self._mask_recording = mask_recording
        self._recorder = recorder
        self._client = client

    def check(self, device: AsyncDevice) -> None:
        """Validate the device and extensions of a borrowed recorder."""
        if (
            self._mask
            and "screenshot" in self._include
            and not device.state_provider.tree_supported
        ):
            raise OperatorNotSupported(
                "Screenshot masking requires a UI tree; pass mask=False to send unmasked screenshots."
            )
        if self._recorder is not None and self._recorder.device is not device:
            raise InvalidParameter("recorder", "use a recorder for the same device")
        if self._recorder is not None:
            for extension in self.extensions:
                if extension not in self._recorder.extensions:
                    raise InvalidParameter(
                        "recorder", f"missing extension {extension.name}"
                    )

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        limit = self._max_steps if max_steps is None else max_steps
        if type(limit) is not int or limit < 1:
            raise InvalidParameter("max_steps", "use a positive integer")
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise InvalidParameter("timeout", "use a non-negative finite number")
        provider = ScreenProvider(device, extensions=self.extensions, mask=self._mask)
        tools = (
            self.tools()
            if self._atomic_tools
            else compile_tools(self.extensions, expand_atomics=False)
        )
        extension_tools = {tool.name: tool for tool in tools}
        native_tools = {
            name: (
                (
                    "Tap an element by its displayed index."
                    if name == "tap_element"
                    else spec.description
                ),
                _ElementIndex if name == "tap_element" else spec.arguments,
            )
            for name, spec in device.native_actions().items()
            if not spec.protected_parameters
            and device.supports(name)
            and (
                name != "tap_element"
                or ("ui_tree" in self._include and device.state_provider.tree_supported)
            )
        }
        common: dict[str, object] = {"protocol": 1, "task": instruction}
        if "tools" in self._include:
            common["tools"] = [
                {
                    "name": name,
                    "description": description,
                    "input_schema": model.model_json_schema(),
                }
                for name, (description, model) in native_tools.items()
            ] + [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in extension_tools.values()
            ]
        if output is not None:
            common["output_schema"] = output.model_json_schema()

        enabled = self._record and recording_policy()[0]
        async with AsyncExitStack() as stack:
            stack.enter_context(recording_scope(enabled=enabled, by="agent"))
            recorder = self._recorder if enabled else None
            owns_recording = enabled and recorder is None
            if owns_recording:
                if self._full_evidence:
                    recorder = ScreenRecording(
                        device,
                        runs_dir=self._runs_dir,
                        kind="agent",
                        extensions=self.extensions,
                        mask=self._mask_recording,
                    )
                else:
                    recorder = ActionRecording(
                        device,
                        runs_dir=self._runs_dir,
                        kind="agent",
                        extensions=self.extensions,
                    )
                await stack.enter_async_context(recorder)
                recorder.start_run()
            run_id = (
                recorder.run_dir.name if owns_recording and recorder else uuid4().hex
            )
            client = self._client
            if client is None:
                client = await stack.enter_async_context(httpx.AsyncClient())

            headers = httpx.Headers(
                {
                    name: value.reveal() if isinstance(value, Secret) else value
                    for name, value in self._headers.items()
                }
            )
            headers["accept-encoding"] = "identity"

            success = False
            parsed_output = None
            answer = "Remote agent reached the step limit"
            last_result: _ActionResult | None = None
            step = 0
            deadline = asyncio.timeout(
                self._run_timeout if timeout is None else timeout
            )
            try:
                async with deadline:
                    for step in range(1, limit + 1):
                        snapshot = await provider.observe(
                            screenshot="screenshot" in self._include
                        )
                        screen: dict[str, object] = {
                            "focused_app": snapshot.ui.phone_state.get("packageName")
                            or snapshot.ui.phone_state.get("currentApp"),
                        }
                        if "ui_tree" in self._include:
                            screen["ui_tree"] = snapshot.ui.formatted_text
                        if "screenshot" in self._include:
                            pixels = snapshot.screenshot
                            screen["screenshot"] = (
                                b64encode(pixels).decode("ascii") if pixels else None
                            )
                        request = {
                            **common,
                            "run_id": run_id,
                            "step": step,
                            "screen": screen,
                            "last_result": last_result,
                        }
                        if "context" in self._include:
                            request["context"] = [
                                asdict(item) for item in await self.context()
                            ]
                        try:
                            with quiet_transport_logs():
                                async with asyncio.timeout(self._request_timeout):
                                    async with client.stream(
                                        "POST",
                                        self._url,
                                        json=request,
                                        headers=headers,
                                        timeout=self._request_timeout,
                                        follow_redirects=False,
                                    ) as response:
                                        if not response.is_success:
                                            reason = httpx.codes.get_reason_phrase(
                                                response.status_code
                                            )
                                            answer = f"Remote agent returned HTTP {response.status_code} {reason}".rstrip()
                                            break
                                        if (
                                            response.headers.get(
                                                "content-encoding", "identity"
                                            ).lower()
                                            != "identity"
                                        ):
                                            answer = "Remote agent returned an unsupported content encoding"
                                            break
                                        body = bytearray()
                                        async for chunk in response.aiter_raw():
                                            body.extend(chunk)
                                            if len(body) > self._max_response_bytes:
                                                break
                                        if len(body) > self._max_response_bytes:
                                            answer = "Remote agent response exceeded the size limit"
                                            break
                        except (httpx.TimeoutException, TimeoutError):
                            answer = "Remote agent request timed out"
                            break
                        except (
                            httpx.HTTPError,
                            httpx.InvalidURL,
                            httpx.StreamError,
                            ValueError,
                        ):
                            answer = "Remote agent request failed"
                            break
                        try:
                            reply = json.loads(body)
                        except (ValueError, UnicodeDecodeError, RecursionError):
                            reply = None
                        if isinstance(reply, dict):
                            if (
                                set(reply) == {"done", "success", "answer"}
                                and reply.get("done") is True
                            ):
                                if type(reply.get("success")) is bool and isinstance(
                                    reply.get("answer"), str
                                ):
                                    success, answer = reply["success"], reply["answer"]
                                    if success and output is not None:
                                        try:
                                            parsed_output = output.model_validate_json(
                                                answer, strict=True
                                            )
                                        except ValidationError:
                                            success, answer = (
                                                False,
                                                "Remote agent answer did not match the output schema",
                                            )
                                    break
                            elif (
                                set(reply) == {"action", "arguments"}
                                and isinstance(action := reply.get("action"), str)
                                and isinstance(
                                    arguments := reply.get("arguments"), dict
                                )
                            ):
                                last_result = await self._dispatch(
                                    device,
                                    snapshot,
                                    extension_tools,
                                    native_tools,
                                    action,
                                    arguments,
                                )
                                continue
                        answer = "Remote agent returned an invalid decision"
                        break
            except TimeoutError:
                if not deadline.expired():
                    raise
                answer = "Remote agent run timed out"

            if owns_recording and recorder is not None:
                recorder.finish("succeeded" if success else "failed")
            result_type = (
                cast(
                    type[ExecutionResult[T]], ExecutionResult.__class_getitem__(output)
                )
                if output is not None
                else ExecutionResult
            )
            return result_type(
                success=success,
                answer=answer,
                output=parsed_output,
                steps=step,
                task_id=run_id,
                device=type(device).__name__,
                trajectory_path=(
                    str(recorder.run_dir / "steps.jsonl")
                    if owns_recording and recorder
                    else None
                ),
            )

    @staticmethod
    async def _dispatch(
        device: AsyncDevice,
        snapshot: ScreenSnapshot,
        extensions: Mapping[str, Tool],
        native: Mapping[str, tuple[str, type[BaseModel]]],
        action: str,
        arguments: dict[str, object],
    ) -> _ActionResult:
        """Admit only compiled tools; avoid sharing raw argument or backend errors."""
        error = None
        if action not in extensions and action not in native:
            error = "Unknown tool"
        else:
            try:
                if action in extensions:
                    result = await extensions[action].invoke(arguments)
                else:
                    model = native[action][1].model_validate(arguments, strict=True)
                    args = dict(model)
                    if isinstance(model, _ElementIndex):
                        args = {"element": snapshot.element(model.index)}
                    geometry = snapshot.ui.geometry
                    if (
                        geometry.model_size is not None
                        and geometry.input_size is not None
                    ):
                        for x, y in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
                            if x in args and y in args:
                                args[x], args[y] = geometry.to_device(args[x], args[y])
                    authorize_tool(ToolCallInfo(action, action))
                    result = await getattr(device, action)(**args)
                if result is False:
                    error = "Tool returned false"
            except (ValueError, ToolArgumentsError):
                error = "Invalid arguments"
            except Exception:
                error = "Tool failed"
        feedback: _ActionResult = {
            "action": action,
            "ok": error is None,
            "error": error,
        }
        if error is None:
            try:
                feedback["result"] = to_jsonable_python(result)
            except Exception:
                pass
        return feedback
