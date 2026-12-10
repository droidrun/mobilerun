"""Deterministic, guarded replay on a caller-owned core device."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import cast

from mobilerun_core import AsyncDevice, DeviceDisconnectedError
from pydantic import JsonValue

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.extensions import Extension, Tool, compile_tools
from mobilerun.core.runs import ActionRecording, observation_fingerprint
from mobilerun.errors.operators import ExtensionBindError, ExtensionClosed
from mobilerun.errors.tools import ToolArgumentsError, ToolCompilationError
from mobilerun.macro.errors import (
    MacroError,
    MacroMismatch,
    MacroMissingExtension,
    MacroPreflightError,
    MacroSecretError,
)
from mobilerun.macro.models import MacroStep
from mobilerun.macro.replay_actions import ExtensionCall, validate_action
from mobilerun.macro.settings import get_macro_settings
from mobilerun.macro.utils import compare_states
from mobilerun.models import Fingerprint

logger = logging.getLogger("mobilerun-macro")


@dataclass(frozen=True)
class _PreparedAction:
    step: MacroStep
    arguments: dict[str, object] = field(repr=False)
    tool: Tool | None = None
    missing_extension: MacroMissingExtension | None = None


class MacroPlayer:
    """Replay steps without constructing, recording or closing the device."""

    def __init__(
        self,
        device: AsyncDevice,
        delay_between_actions: float | None = None,
        state_timeout: float | None = None,
        state_threshold: float | None = None,
        state_poll_interval: float | None = None,
        *,
        extensions: Sequence[Extension] = (),
        recorder: ActionRecording | None = None,
    ) -> None:
        if recorder is not None and recorder.device is not device:
            raise ValueError("Macro recorder belongs to a different device")
        settings = get_macro_settings()
        self.device = device
        self.extensions = tuple(extensions)
        self._recorder = recorder
        self.delay_between_actions = (
            settings.MOBILERUN_MACRO_DELAY
            if delay_between_actions is None
            else delay_between_actions
        )
        self.state_timeout = (
            settings.MOBILERUN_MACRO_STATE_TIMEOUT
            if state_timeout is None
            else state_timeout
        )
        self.state_threshold = (
            settings.MOBILERUN_MACRO_STATE_THRESHOLD
            if state_threshold is None
            else state_threshold
        )
        self.state_poll_interval = (
            settings.MOBILERUN_MACRO_POLL_INTERVAL
            if state_poll_interval is None
            else state_poll_interval
        )
        self.executed_steps = 0

    async def get_current_fingerprint(self) -> Fingerprint | None:
        """Read the same structural guard as the screen recorder."""
        try:
            return observation_fingerprint(await self.device.observe())
        except (DeviceDisconnectedError, OSError, NotImplementedError):
            return None

    async def _wait_for_guard(
        self, expected: Fingerprint
    ) -> tuple[bool, Fingerprint | None]:
        deadline = time.monotonic() + self.state_timeout
        while True:
            observed = await self.get_current_fingerprint()
            if compare_states(expected, observed, self.state_threshold):
                return True, observed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, observed
            # Engine polling is not an authored device wait.
            await asyncio.sleep(min(remaining, self.state_poll_interval))

    async def _preflight(self, steps: Sequence[MacroStep]) -> list[_PreparedAction]:
        parsed = [(step, validate_action(step)) for step in steps]
        tools: dict[str, Tool] = {}
        if any(isinstance(args, ExtensionCall) for _, args in parsed):
            try:
                tools = {
                    tool.canonical_name: tool
                    for tool in compile_tools(self.extensions, expand_atomics=False)
                }
            except ToolCompilationError:
                raise MacroPreflightError(
                    "Could not compile macro extensions"
                ) from None
        vaults = {
            f"{extension.name}.type_secret": extension
            for extension in self.extensions
            if isinstance(extension, CredentialProvider)
        }
        extension_names = {extension.name for extension in self.extensions}
        prepared = []
        for step, args in parsed:
            if not isinstance(args, ExtensionCall):
                prepared.append(_PreparedAction(step, dict(args)))
                continue
            tool = tools.get(args.name)
            if tool is None:
                if args.name.partition(".")[0] not in extension_names:
                    prepared.append(
                        _PreparedAction(
                            step,
                            {},
                            missing_extension=MacroMissingExtension(step.i, args.name),
                        )
                    )
                    continue
                error = (
                    MacroSecretError
                    if args.name.endswith(".type_secret")
                    else MacroPreflightError
                )
                raise error(f"Extension tool is unavailable at step {step.i}")
            try:
                values = dict(tool.validate_arguments(args.arguments))
            except ToolArgumentsError:
                raise MacroPreflightError(
                    f"Invalid extension arguments at step {step.i}"
                ) from None
            vault = vaults.get(args.name)
            if vault is not None:
                if vault.device is None:
                    raise MacroSecretError(
                        f"Credential provider must use the same device at step {step.i}"
                    )
                try:
                    vault.check_bind(self.device)
                except (ExtensionBindError, ExtensionClosed) as exc:
                    raise MacroSecretError(f"{exc} at step {step.i}") from None
                await self._validate_credential(vault, values, step.i)
            prepared.append(_PreparedAction(step, dict(args.arguments), tool))
        return prepared

    @staticmethod
    async def _validate_credential(
        vault: CredentialProvider, values: dict[str, object], index: int
    ) -> None:
        name, package, field_name = (
            values.get("name"),
            values.get("package"),
            values.get("field"),
        )
        unscoped = values.get("unscoped") is True
        if (
            not isinstance(name, str)
            or not name.strip()
            or (package is not None and not isinstance(package, str))
            or (field_name is not None and not isinstance(field_name, str))
            or (unscoped and package is not None)
        ):
            raise MacroSecretError(f"Invalid credential reference at step {index}")
        try:
            metadata = await vault.list(package)
        except Exception:
            metadata = None
        if metadata is not None:
            match_package = unscoped or package is not None
            matches = [
                item
                for item in metadata
                if item["name"] == name
                and (not match_package or item["package"] == package)
                and (field_name is None or field_name in item["fields"])
            ]
            if len(matches) == 1:
                fields = matches[0]["fields"]
                if field_name is None:
                    field_name = (
                        "password"
                        if "password" in fields
                        else (fields[0] if len(fields) == 1 else None)
                    )
                if field_name is not None:
                    return
        # Resolver errors can include values: do not attach an exception chain.
        raise MacroSecretError(f"Could not resolve the credential at step {index}")

    async def _play_step(self, action: _PreparedAction, *, delay: bool = False) -> None:
        if delay:
            # Only explicit macro waits are recorded as device actions.
            await asyncio.sleep(self.delay_between_actions)
        if action.missing_extension is not None:
            raise action.missing_extension
        step = action.step
        before = None
        if step.before is not None:
            matched, before = await self._wait_for_guard(step.before)
            if not matched:
                raise MacroMismatch(step, "before", before)
        try:
            if action.tool is not None:
                if self._recorder is None:
                    result = await action.tool.invoke(action.arguments)
                else:
                    # Preflight validated these source JSON arguments. Keep omitted defaults omitted.
                    arguments = cast(dict[str, JsonValue], action.arguments)
                    async with self._recorder.extension_call(
                        action.tool.canonical_name, arguments
                    ) as outcome:
                        result = await action.tool.invoke(action.arguments)
                        outcome.set_result(result)
            else:
                # Only names admitted by the closed argument-model table reach here.
                result = await getattr(self.device, step.action.name)(
                    **action.arguments
                )
        except Exception:
            # Backend error text and credential tracebacks are not replay evidence.
            result = False
        if result is False:
            raise MacroMismatch(step, "action", before)
        if step.after is not None:
            matched, after = await self._wait_for_guard(step.after)
            if not matched:
                raise MacroMismatch(step, "after", after)
        self.executed_steps += 1

    async def play_step(self, step: MacroStep) -> None:
        """Preflight one standalone step, then play it with its guards."""
        (action,) = await self._preflight([step])
        await self._play_step(action)

    async def replay_macro(
        self,
        steps: Sequence[MacroStep],
        start_from_step: int = 0,
        max_steps: int | None = None,
        *,
        run_step: (
            Callable[[MacroStep, Callable[[], Awaitable[None]]], Awaitable[bool]] | None
        ) = None,
    ) -> bool:
        """Preflight the file, then replay the requested positional slice.

        If supplied, ``run_step`` wraps each prepared action. It awaits the
        provided playback callable once, may handle its errors, and returns
        whether replay should continue.
        """
        self.executed_steps = 0
        if start_from_step < 0 or (max_steps is not None and max_steps < 0):
            raise MacroError("Step limits must not be negative")
        end = None if max_steps is None else start_from_step + max_steps
        selected = (await self._preflight(steps))[start_from_step:end]
        for index, action in enumerate(selected):
            logger.info("Replaying macro step %s", action.step.i)
            if run_step is None:
                await self._play_step(action, delay=index > 0)
            elif not await run_step(
                action.step, partial(self._play_step, action, delay=index > 0)
            ):
                return False
        return True
