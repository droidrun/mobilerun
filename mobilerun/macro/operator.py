"""Strict macro execution on caller-owned devices."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, TypeVar, Unpack

from mobilerun_core import Device
from pydantic import BaseModel

from mobilerun.core.operator import Operator
from mobilerun.core.operator.helpers.selection import select_tools
from mobilerun.macro.builder import load_macro
from mobilerun.macro.player import MacroPlayer
from mobilerun.models.results import ExecutionResult

T = TypeVar("T", bound=BaseModel)


class PlayerOptions(TypedDict, total=False):
    delay_between_actions: float
    state_timeout: float
    state_threshold: float
    state_poll_interval: float
    legacy_credential_namespace: str


class MacroOperator(Operator):
    def __init__(
        self,
        macro_file: str | Path | None = None,
        *,
        start_from_step: int = 0,
        tools: Sequence[object] | None = None,
        extensions: Sequence[object] | None = None,
        **player_options: Unpack[PlayerOptions],
    ) -> None:
        if "resources" in player_options:
            raise TypeError("Use tools instead of resources")
        super().__init__(tools=select_tools(tools, extensions, stacklevel=3))
        self.macro_file = macro_file
        self.start_from_step = start_from_step
        self.player_options = player_options

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        if output is not None:
            raise ValueError("Strict macro replay does not produce structured output")
        player = MacroPlayer(
            device,
            extensions=self.extensions,
            resources=self._resources,
            **self.player_options,
        )
        steps = load_macro(self.macro_file or instruction)
        async with asyncio.timeout(timeout):
            success = await player.replay_macro(
                steps, start_from_step=self.start_from_step, max_steps=max_steps
            )
        return ExecutionResult(
            success=success,
            answer="Macro replay completed" if success else "Macro action failed",
            steps=player.executed_steps,
            device=type(device).__name__,
        )
