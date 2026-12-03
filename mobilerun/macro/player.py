"""Deterministic, guarded replay on a caller-owned core device."""

import asyncio
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    MacroHandoffRefused,
    MacroMismatch,
    MacroPreflightError,
    MacroSecretError,
    MismatchPhase,
)
from mobilerun.macro.models import MacroStep
from mobilerun.macro.replay_actions import ExtensionCall, MaskedSecret, validate_action
from mobilerun.macro.settings import get_macro_settings
from mobilerun.macro.utils import compare_states
from mobilerun.models import Fingerprint
from mobilerun.utils.credentials.masking import CredentialMasks
from mobilerun.utils.redaction import Redactor, mask_step_args

logger = logging.getLogger("mobilerun-macro")


@dataclass
class _ReplayMasks:
    masks: CredentialMasks
    redactor: Redactor
    prepared: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class _PreparedAction:
    step: MacroStep
    arguments: dict[str, object] = field(repr=False)
    tool: Tool | None = None
    credential: bool = False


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
        self._tainted = False
        self._replay_masks: ContextVar[_ReplayMasks | None] = ContextVar(
            "macro_replay_masks", default=None
        )

    @property
    def tainted(self) -> bool:
        """Whether the player or its recorder has seen sensitive input; sticky."""
        return self._tainted or (
            self._recorder is not None and self._recorder.redactor.sensitive_ui
        )

    @contextmanager
    def replay_scope(self) -> Iterator[None]:
        """Share credential masks across sequential play_step calls, then clear them."""
        with self._mask_scope():
            yield

    @contextmanager
    def _mask_scope(self) -> Iterator[_ReplayMasks]:
        existing = self._replay_masks.get()
        if existing is not None:
            yield existing
            return
        redactor = self._recorder.redactor if self._recorder is not None else Redactor()
        with CredentialMasks.scope(redactor=redactor) as masks:
            state = _ReplayMasks(masks, redactor)
            token = self._replay_masks.set(state)
            try:
                yield state
            finally:
                self._replay_masks.reset(token)

    async def get_current_fingerprint(self) -> Fingerprint | None:
        """Read the same structural guard as the screen recorder."""
        state = self._replay_masks.get()
        try:
            return observation_fingerprint(
                await self.device.observe(), redactor=state.redactor if state else None
            )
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
        prepared = []
        for step, args in parsed:
            if isinstance(args, MaskedSecret):
                raise MacroSecretError(
                    f"No credential reference for masked secret at step {step.i}; "
                    "re-record it using a credentials extension"
                )
            if not isinstance(args, ExtensionCall):
                prepared.append(_PreparedAction(step, dict(args)))
                continue
            tool = tools.get(args.name)
            if tool is None:
                error = (
                    MacroSecretError
                    if args.name.endswith(".type_secret")
                    else MacroPreflightError
                )
                raise error(f"Extension tool is unavailable at step {step.i}")
            if tool.sensitive_parameters & args.arguments.keys():
                raise MacroPreflightError(
                    f"Cannot replay sensitive extension arguments at step {step.i}"
                )
            try:
                with ExitStack() as scope:
                    values = dict(tool.validate_arguments(args.arguments, scope=scope))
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
            prepared.append(
                _PreparedAction(
                    step, dict(args.arguments), tool, credential=vault is not None
                )
            )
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
                    if vault.requires_approval(package, field_name, name):
                        raise MacroSecretError(
                            "Protected credential replay requires host approval"
                        )
                    return
        # Resolver errors can include values: do not attach an exception chain.
        raise MacroSecretError(f"Could not resolve the credential at step {index}")

    async def _prepare_once(self, state: _ReplayMasks) -> None:
        async with state.lock:
            if state.prepared:
                return
            try:
                for extension in self.extensions:
                    if isinstance(extension, CredentialProvider):
                        await extension.prepare_masks(state.masks)
            except Exception:
                state.prepared = False
            else:
                state.prepared = True
                return
            raise MacroSecretError("Could not prepare credential masking")

    def _stop(
        self,
        step: MacroStep,
        phase: MismatchPhase,
        observed: Fingerprint | None,
        masks: CredentialMasks,
    ) -> MacroMismatch:
        if masks.active or self.tainted:
            # A repair add-on must not be handed a device with visible secrets.
            raise MacroHandoffRefused(step.i, phase)
        return MacroMismatch(step, phase, observed)

    async def _play_step(self, action: _PreparedAction, masks: CredentialMasks) -> None:
        step = action.step
        before = None
        if step.before is not None:
            matched, before = await self._wait_for_guard(step.before)
            if not matched:
                raise self._stop(step, "before", before, masks)
        if action.credential:
            self._tainted = True
        try:
            if action.tool is not None:
                if self._recorder is None:
                    result = await action.tool.invoke(action.arguments)
                else:
                    # Preflight validated these source JSON arguments. Keep omitted defaults omitted.
                    arguments = mask_step_args(
                        cast(dict[str, JsonValue], action.arguments)
                    )
                    async with self._recorder.extension_call(
                        action.tool.canonical_name, arguments
                    ) as outcome:
                        try:
                            result = await action.tool.invoke(action.arguments)
                            outcome.set_result(result)
                        finally:
                            if action.credential or masks.active:
                                self._recorder.redactor.mark_sensitive()
            else:
                # Only names admitted by the closed argument-model table reach here.
                result = await getattr(self.device, step.action.name)(
                    **action.arguments
                )
        except Exception:
            # Backend error text and credential tracebacks are not replay evidence.
            result = False
        finally:
            if masks.active:
                self._tainted = True
        if result is False:
            raise self._stop(step, "action", before, masks)
        if step.after is not None:
            matched, after = await self._wait_for_guard(step.after)
            if not matched:
                raise self._stop(step, "after", after, masks)
        self.executed_steps += 1

    async def play_step(self, step: MacroStep) -> None:
        """Preflight one standalone step, then play it with its guards."""
        (action,) = await self._preflight([step])
        with self._mask_scope() as state:
            await self._prepare_once(state)
            await self._play_step(action, state.masks)

    async def replay_macro(
        self,
        steps: Sequence[MacroStep],
        start_from_step: int = 0,
        max_steps: int | None = None,
    ) -> bool:
        """Preflight the entire file, then replay the requested positional slice."""
        self.executed_steps = 0
        if start_from_step < 0 or (max_steps is not None and max_steps < 0):
            raise MacroError("Step limits must not be negative")
        end = None if max_steps is None else start_from_step + max_steps
        selected = (await self._preflight(steps))[start_from_step:end]
        if not selected:
            return True
        with self._mask_scope() as state:
            await self._prepare_once(state)
            for index, action in enumerate(selected):
                if index:
                    # Only explicit macro waits are recorded as device actions.
                    await asyncio.sleep(self.delay_between_actions)
                logger.info("Replaying macro step %s", action.step.i)
                await self._play_step(action, state.masks)
        return True
