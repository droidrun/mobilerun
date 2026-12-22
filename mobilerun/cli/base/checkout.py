"""CLI-owned checkout presentation."""

import sys
from collections.abc import Awaitable
from contextlib import redirect_stdout
from typing import TypeVar

import click

from mobilerun.cli.base.errors import render_annotated_cancellation
from mobilerun.utils.checkout.presentation import checkout_json_mode

T = TypeVar("T")


async def complete_checkout(purchase: Awaitable[T]) -> T:
    context = click.get_current_context(silent=True)
    token = checkout_json_mode.set(bool(context and context.params.get("as_json")))
    try:
        with redirect_stdout(sys.stderr), render_annotated_cancellation():
            return await purchase
    finally:
        checkout_json_mode.reset(token)
