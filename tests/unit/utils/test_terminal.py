"""One check decides whether a prompt on a given stream can be answered."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.cli.base import menu, safety
from mobilerun.cli.base.safety import ConsentError, confirm_paid_action
from mobilerun.utils.terminal import can_prompt


def _stream(tty):
    return None if tty is None else SimpleNamespace(isatty=lambda: tty)


@pytest.mark.parametrize(
    "stdin,output,expected",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (None, True, False),
        (True, None, False),
    ],
)
def test_prompt_needs_terminal_stdin_and_output(monkeypatch, stdin, output, expected):
    monkeypatch.setattr(sys, "stdin", _stream(stdin))
    assert can_prompt(_stream(output)) is expected


@pytest.mark.parametrize(
    "stdout,stderr,menu_prompts,consent_prompts",
    [(True, False, True, False), (False, True, False, True), (None, True, False, True)],
)
def test_cli_and_consent_checks_differ_only_by_stream(
    monkeypatch, stdout, stderr, menu_prompts, consent_prompts
):
    monkeypatch.setattr(sys, "stdin", _stream(True))
    monkeypatch.setattr(sys, "stdout", _stream(stdout))
    monkeypatch.setattr(sys, "stderr", _stream(stderr))
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    try:
        asyncio.run(
            confirm_paid_action("Send SMS", yes=False, billing=safety.SMS_BILLING)
        )
    except ConsentError:
        consented = False
    else:
        consented = True
    results = menu.is_interactive(), consented
    monkeypatch.undo()
    assert results == (menu_prompts, consent_prompts)
    assert prompt.await_count == int(consent_prompts)


def test_paid_consent_asks_about_charges_without_a_billing_mode(monkeypatch):
    monkeypatch.setattr(sys, "stdin", _stream(True))
    monkeypatch.setattr(sys, "stderr", _stream(True))
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    with pytest.raises(ConsentError, match="Cancelled"):
        asyncio.run(
            confirm_paid_action("Send SMS", yes=False, billing=safety.SMS_BILLING)
        )
    prompt.assert_awaited_once_with(
        "Send SMS?\nSMS pricing depends on your account; sending may incur charges.",
        default=True,
    )
