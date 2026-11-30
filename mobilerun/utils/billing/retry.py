"""Retry a rejected commerce preflight once after consent."""

import sys
from collections.abc import Awaitable, Callable
from typing import TypeVar

from mobilerun.errors.cloud import BillingRequired
from mobilerun.models.billing import Billing
from mobilerun.utils.terminal import can_prompt

R = TypeVar("R")


async def _confirm_billing(error: BillingRequired) -> bool:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.output import create_output

    session: PromptSession[str] = PromptSession(output=create_output(stdout=sys.stderr))
    try:
        answer = await session.prompt_async(f"{error.confirmation} [y/N] ")
    except EOFError:
        return False
    return answer.strip().casefold() in {"y", "yes"}


async def with_billing_retry(
    operation: Callable[[Billing], Awaitable[R]],
    billing: Billing | str,
    *,
    yes: bool = False,
    prompt: Callable[[BillingRequired], Awaitable[bool]] = _confirm_billing,
    is_interactive: Callable[[], bool] | None = None,
) -> tuple[R, Billing]:
    """Retry one operation whose billing checks run before any side effects.

    Pass a callback accepting the mode for this attempt. Return the result and
    the effective mode. Without consent or a terminal on stdin and stderr,
    re-raise BillingRequired.
    """

    mode = Billing(billing)
    try:
        return await operation(mode), mode
    except BillingRequired as error:
        if mode is Billing.PAID or error.given is not mode or error.needed is mode:
            raise
        needed = error.needed
        if yes is not True:
            interactive = (
                can_prompt(sys.stderr) if is_interactive is None else is_interactive()
            )
            if not interactive or not await prompt(error):
                raise
    return await operation(needed), needed
