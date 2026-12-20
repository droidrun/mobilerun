"""Deterministic, guarded replay on a caller-owned core device."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial

from mobilerun_core import Device, DeviceDisconnectedError

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.credentials.masking import masking_providers
from mobilerun.core.extensions import Extension, Tool, compile_tools
from mobilerun.core.screen import ScreenProvider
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
from mobilerun.macro.replay_actions import (
    ExtensionCall,
    LegacyCredential,
    validate_action,
)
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
        device: Device,
        delay_between_actions: float | None = None,
        state_timeout: float | None = None,
        state_threshold: float | None = None,
        state_poll_interval: float | None = None,
        *,
        extensions: Sequence[Extension] = (),
        resources: Sequence[object] = (),
        legacy_credential_namespace: str = "vault",
    ) -> None:
        settings = get_macro_settings()
        self.device = device
        self.extensions = tuple(extensions)
        self._legacy_credential_namespace = legacy_credential_namespace
        self._resources = tuple(resources)
        self._screen: ScreenProvider | None = None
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
            if self._screen is None:
                self._screen = ScreenProvider(
                    self.device, extensions=self.extensions, resources=self._resources
                )
            return (await self._screen.observe(screenshot=False)).fingerprint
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

    async def _preflight(
        self, steps: Sequence[MacroStep], *, defer_missing_extensions: bool = False
    ) -> list[_PreparedAction]:
        parsed = [(step, validate_action(step)) for step in steps]
        # A later fingerprint guard uses every supplied vault, even on native-only runs.
        try:
            providers = masking_providers(
                self.device, (*self.extensions, *self._resources), mask=False
            )
        except (ExtensionBindError, ExtensionClosed):
            providers = None
        if providers is None:
            raise MacroSecretError("Credential provider unavailable for replay")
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
        namespace = next((e for e in self.extensions if e._credential_refs), None)
        vaults = {
            f"{ext.name}.type_secret": ext
            for ext in self.extensions
            if isinstance(ext, CredentialProvider)
        }
        extension_names = {extension.name for extension in self.extensions}
        prepared = []
        for step, args in parsed:
            if not isinstance(args, ExtensionCall):
                prepared.append(_PreparedAction(step, dict(args)))
                continue
            arguments: dict[str, object] = dict(args.arguments)
            tool = tools.get(args.name)
            if args.name in {"extensions.tasks_run", "extensions.proxy_apply"}:
                for extension in self.extensions:
                    if (
                        extension._resource_device is None
                        or extension.name != "extensions"
                    ):
                        continue
                    try:
                        if extension._resource_device() is not self.device:
                            raise ExtensionBindError
                    except ExtensionBindError:
                        raise MacroPreflightError(
                            f"{args.name} must use the replay device at step {step.i}"
                        ) from None
            legacy = args.name == f"{self._legacy_credential_namespace}.type_secret"
            if (
                legacy
                and namespace is not None
                and self._legacy_credential_namespace in extension_names
            ):
                raise MacroSecretError(
                    f"Credential namespace unavailable at step {step.i}: "
                    "already used by an extension"
                )
            if namespace is not None and (
                legacy or args.name == "extensions.credential_type_field"
            ):
                tool = tools["extensions.credential_type_field"]
                arguments = self._credential_arguments(namespace, args, step.i, legacy)
                if legacy:
                    # Preserve the validated historical row only for recording.
                    # Dispatch and authorization still use the selected resource.
                    tool = replace(tool, _record_as=(args.name, args.arguments))

            if tool is None:
                if args.name.partition(".")[0] not in extension_names:
                    missing = MacroMissingExtension(step.i, args.name)
                    if not defer_missing_extensions:
                        raise missing
                    prepared.append(
                        _PreparedAction(step, {}, missing_extension=missing)
                    )
                    continue
                error = (
                    MacroSecretError
                    if args.name.endswith(".type_secret")
                    else MacroPreflightError
                )
                raise error(f"Extension tool is unavailable at step {step.i}")
            try:
                validated = tool.validate_arguments(arguments)
            except ToolArgumentsError:
                raise MacroPreflightError(
                    f"Invalid extension arguments at step {step.i}"
                ) from None
            vault = vaults.get(args.name)
            if vault is not None:
                failure = f"Could not resolve the credential at step {step.i}"
                name = arguments.get("name")
                valid_name = isinstance(name, str) and name.strip()
                if vault.device is None or not valid_name:
                    raise MacroSecretError(failure)
                try:
                    # An override can have a different schema from the persisted selector.
                    if type(vault).type_secret is not CredentialProvider.type_secret:
                        validated = LegacyCredential.model_validate(arguments)
                    vault.check_bind(self.device)
                    await vault._resolve(**dict(validated))
                except Exception:
                    raise MacroSecretError(failure) from None
            prepared.append(_PreparedAction(step, arguments, tool))
        return prepared

    def _credential_arguments(
        self, namespace: Extension, args: ExtensionCall, index: int, legacy: bool
    ) -> dict[str, object]:
        """Resolve only selected credentials before any device action."""
        try:
            bound = namespace._resource_device
            if bound is None or bound() is not self.device:
                raise ExtensionBindError
        except ExtensionBindError:
            raise MacroSecretError(
                f"Credentials must use the same device at step {index}"
            ) from None
        if not legacy:
            for identifier, _, _, fields in namespace._credential_refs:
                if (
                    args.arguments.get("id") == identifier
                    and args.arguments.get("field") in fields
                ):
                    return dict(args.arguments)
        else:
            try:
                selector = LegacyCredential.model_validate(args.arguments)
            except ValueError:
                raise MacroSecretError(
                    f"Invalid credential reference at step {index}"
                ) from None
            if not selector.name.strip() or (
                selector.unscoped and selector.package is not None
            ):
                raise MacroSecretError(f"Invalid credential reference at step {index}")
            matches = [
                (identifier, fields)
                for identifier, package, name, fields in namespace._credential_refs
                if name == selector.name
                and (not selector.unscoped or package is None)
                and (selector.package is None or selector.package == package)
                and (selector.field is None or selector.field in fields)
            ]
            if len(matches) == 1:
                identifier, fields = matches[0]
                field_name = selector.field
                if field_name is None:
                    field_name = (
                        "password"
                        if "password" in fields
                        else (fields[0] if len(fields) == 1 else None)
                    )
                if field_name is not None:
                    return {"id": identifier, "field": field_name}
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
                result = await action.tool.invoke(action.arguments)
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
        prepared = await self._preflight(
            steps, defer_missing_extensions=run_step is not None
        )
        selected = prepared[start_from_step:end]
        for index, action in enumerate(selected):
            logger.info("Replaying macro step %s", action.step.i)
            if run_step is None:
                await self._play_step(action, delay=index > 0)
            elif not await run_step(
                action.step, partial(self._play_step, action, delay=index > 0)
            ):
                return False
        return True
