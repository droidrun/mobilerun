"""Cooperative turns for apps that can keep working in the background."""

from __future__ import annotations

import asyncio
import heapq
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from inspect import iscoroutinefunction
from math import isfinite
from time import perf_counter

from mobilerun_core import Device, Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class AppTask:
    """Start once, then optionally check fresh observations at a fixed interval.

    The caller supplies a short start callback that raises on failure. A check
    must be a synchronous predicate on the current screen. It gets no device.
    """

    app_id: str
    start: Callable[[Device, Observation], Awaitable[None]]
    ready: Callable[[Observation], bool] | None = None
    check_after: float | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.app_id):
            raise ValueError("app_id must be a package or bundle identifier")
        if not callable(self.start):
            raise TypeError("start must be callable")
        if (self.ready is None) != (self.check_after is None):
            raise ValueError("provide ready and check_after together")
        if self.ready is not None and (
            not callable(self.ready) or iscoroutinefunction(self.ready)
        ):
            raise TypeError("ready must be a synchronous predicate")
        if self.check_after is not None and (
            isinstance(self.check_after, bool)
            or not isfinite(self.check_after)
            or self.check_after <= 0
        ):
            raise ValueError("check_after must be finite and positive")

    @staticmethod
    def _now(deadline: float) -> float:
        # asyncio.timeout also covers suspended calls, but synchronous checks
        # and already-resolved awaits need not give its timer a chance to run.
        now = perf_counter()
        if now >= deadline:
            raise TimeoutError("App tasks timed out")
        return now

    async def _turn(
        self, device: Device, previous: str | None, checking: bool, deadline: float
    ) -> bool:
        """Run one verified turn and return whether the job is complete."""
        screen = await device.observe(screenshot=False)
        # focused_app can fall back to a display label. Require the package ID.
        current = screen.phone_state.package_name if screen.phone_state else None
        if not current or (previous is not None and current != previous):
            raise RuntimeError("Lost foreground ownership between app tasks")
        if current != self.app_id:
            self._now(deadline)
            await device.start_app(self.app_id)
            self._now(deadline)
            screen = await device.observe(screenshot=False)
            if not screen.phone_state or screen.phone_state.package_name != self.app_id:
                raise RuntimeError("Could not verify the requested foreground app")

        self._now(deadline)
        if not checking:
            await self.start(device, screen)
            return self.ready is None
        if self.ready is None:
            raise RuntimeError("Missing app readiness check")
        complete = self.ready(screen)
        if not isinstance(complete, bool):
            raise TypeError("ready must return a bool")
        return complete

    @staticmethod
    async def run_all(
        device: Device, tasks: Sequence[AppTask], *, timeout: float
    ) -> None:
        """Share one exclusively borrowed phone until every task is complete.

        Give one due check priority before each new start. No callback is
        preempted to run another one. Cancellation, failure or a group timeout
        abandons remaining turns without starting any background workers.
        """
        if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        jobs = tuple(tasks)
        if len({job.app_id for job in jobs}) != len(jobs):
            raise ValueError("only one task per app_id is supported")

        # Heap entries hold a deadline and submission index, never a screenshot
        # or a device action. Equal deadlines follow submission order.
        checks: list[tuple[float, int]] = []
        next_start = 0
        previous: str | None = None
        last_was_check = False
        # Use a high-resolution monotonic clock even on older Windows Python
        # versions where a coarse timer can trigger a check too early.
        deadline = perf_counter() + timeout
        async with asyncio.timeout(timeout):
            while next_start < len(jobs) or checks:
                # Deliver pending cancellation even if all device calls
                # completed inline. This yields the host loop, not the phone.
                await asyncio.sleep(0)
                now = AppTask._now(deadline)
                due = bool(checks) and checks[0][0] <= now
                checking = due and (not last_was_check or next_start == len(jobs))
                if checking:
                    _, index = heapq.heappop(checks)
                elif next_start < len(jobs):
                    index = next_start
                    next_start += 1
                else:
                    await device.wait(min(checks[0][0], deadline) - now)
                    continue

                job = jobs[index]
                done = await job._turn(device, previous, checking, deadline)
                now = AppTask._now(deadline)
                previous = job.app_id
                last_was_check = checking
                if not done and job.check_after is not None:
                    heapq.heappush(checks, (now + job.check_after, index))
