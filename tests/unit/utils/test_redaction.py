"""Public persistence redaction and legacy masking behavior."""

import asyncio
import logging

import pytest

from mobilerun.utils import redaction
from mobilerun.utils.codes import verification_read_codes


def test_redactor_masks_text_and_json_values_without_changing_keys():
    redactor = redaction.Redactor()
    redactor.remember_codes("482913")
    redactor.remember_sensitive(["fixture-credential"])
    value = {"fixture-credential": ["PIN 482 913", {"error": "bad fixture-credential"}]}

    assert redactor.redact("OTP 482 913; credential=fixture-credential") == (
        "OTP ***; credential=***"
    )
    assert redactor.redact_json(value) == {
        "fixture-credential": ["PIN ***", {"error": "bad ***"}]
    }
    assert redactor.redact_json([value, 482913, 42, None], whole_value=True) == [
        {"fixture-credential": ["***", {"error": "***"}]},
        "***",
        42,
        None,
    ]
    assert value["fixture-credential"][0] == "PIN 482 913"


@pytest.mark.parametrize(
    "message,compacted",
    [
        ("call 555 123 4567 ext 12", "5551234567"),
        ("at 12:34", "1234"),
        ("paid 12.34", "1234"),
        ("due 2026-11-27 10:30", "202611271030"),
    ],
)
def test_history_does_not_register_unrelated_number_groups(message, compacted):
    redactor = redaction.Redactor()
    redactor.remember_codes(*verification_read_codes("mailbox", "messages", message))
    assert redactor.redact(compacted) == compacted


def test_redactor_masks_tab_grouping_from_a_compact_code():
    redactor = redaction.Redactor()
    redactor.remember_codes("123456")
    assert redactor.redact("OTP 12\t34\t56") == "OTP ***"


@pytest.mark.parametrize(
    "message,expected",
    [
        ("12 34 56", ["12 34", "12 34 56", "34 56"]),
        ("123-456", ["123-456"]),
        ("Your code 123456 10 minutes", ["123456"]),
        ("1234 56", ["1234", "1234 56"]),
        ("call 555 123 4567 ext 12", ["4567", "555 123", "123 4567"]),
        (
            "2026-11-27 10:30",
            ["2026", "2026-11", "2026-11-27", "11-27", "11-27 10", "27 10"],
        ),
        ("Your code: 123-456 10 minutes", ["123-456", "123-456 10", "456 10"]),
        ("Your code: 123-456 5 minutes", ["123-456"]),
        ("Your code: 123 456 5 min", ["123 456"]),
    ],
)
def test_history_code_candidates(message, expected):
    assert list(verification_read_codes("mailbox", "messages", message)) == expected


def test_history_candidate_windows_are_bounded_in_a_long_run():
    group_count = 1024
    message = " ".join(["12"] * group_count)
    candidates = list(verification_read_codes("mailbox", "messages", message))
    assert len(candidates) == 3 * group_count - 6
    assert set(candidates) == {"12 12", "12 12 12", "12 12 12 12"}


@pytest.mark.parametrize(
    "message,grouped",
    [
        ("Your code: 123-456 10 minutes", "123-456"),
        ("Your code: 123-456 5 minutes", "123-456"),
        ("Your code: 123 456 5 min", "123 456"),
        ("Code 81 42 73 15 minutes left", "81 42 73"),
        ("Use 083-175-20 30 minutes after login", "083-175-20"),
        ("12 34 56 is your sign-in code", "12 34 56"),
        ("97-24-61. Do not share it.", "97-24-61"),
        ("Sign in with code 15 29 83 47", "15 29 83 47"),
        ("OTP 00 42 expires now", "00 42"),
        ("OTP: 4321-7654!", "4321-7654"),
        ("Code: 12\t34\t56\t5 min", "12\t34\t56"),
        ("Code: 41 -\t27 - 83", "41 -\t27 - 83"),
        ("Use 16\t72 48 to verify", "16\t72 48"),
        ("Code 64-25 81 to verify your device", "64-25 81"),
        ("Call 555 123 4567. Your code is 65 43 21.", "65 43 21"),
        ("Code 21 43 65 555 123 4567 is our support number", "21 43 65"),
        ("555 123 4567 77-31-92 is your one-time code", "77-31-92"),
        ("On 2026-11-27 at 10:30 use 17-48-62", "17-48-62"),
        ("Use 35 72 19 2026-11-27 is the expiration date", "35 72 19"),
        ("Purchase $12.34. Code: 36-72-19", "36-72-19"),
        ("Use 45-67-89 12.50 USD charged", "45-67-89"),
        ("At 12:34 45-67-89 was issued", "45-67-89"),
        ("Backup codes: 123-456,789-012", "123-456"),
        ("Backup codes: 123-456,789-012", "789-012"),
        ("Your code: 12 34 56 10 minutes", "12 34 56"),
        ("Support: 021 555 12 34\nYour code: 938271", "938 271"),
        ("1.5 123-456", "123-456"),
        ("10:30 123 456", "123 456"),
        ("2026-11-27 123-456", "123-456"),
        ("ref 12/34 code 12 34 56", "12 34 56"),
        ("Paid $12.34,123-456 is your code", "123-456"),
    ],
)
def test_history_masks_both_code_forms_in_realistic_messages(message, grouped):
    redactor = redaction.Redactor()
    redactor.remember_codes(*verification_read_codes("mailbox", "messages", message))
    compact = grouped.translate(str.maketrans("", "", " \t-"))
    assert redactor.redact(compact) == "***"
    assert redactor.redact(grouped) == "***"


def test_redactor_taint_and_representation():
    redactor = redaction.Redactor()
    redactor.remember_sensitive("fixture-credential")
    redactor.remember_codes("482913")
    assert redactor.redact("fixture-credential") == "***"
    assert not redactor.sensitive_ui
    redactor.mark_sensitive()
    assert redactor.sensitive_ui
    assert not redaction.Redactor().sensitive_ui
    with pytest.raises(AttributeError):
        redactor.sensitive_ui = False  # type: ignore[misc]
    for rendering in (str(redactor), repr(redactor)):
        assert "fixture-credential" not in rendering
        assert "482913" not in rendering


def test_separate_runs_and_nested_argument_scopes():
    first = redaction.Redactor()
    first.remember_sensitive("first-canary")
    with redaction.secret_scope(redactor=first) as active:
        assert active is first
        with redaction.secret_scope("temporary-canary", ""):
            assert redaction.redact("first-canary temporary-canary") == "*** ***"
        assert (
            redaction.redact("first-canary temporary-canary") == "*** temporary-canary"
        )
        with redaction.secret_scope("second-canary", redactor=redaction.Redactor()):
            assert redaction.redact("first-canary second-canary") == "first-canary ***"
        assert redaction.redact("first-canary second-canary") == "*** second-canary"

    assert first.redact("temporary-canary") == "temporary-canary"
    assert redaction.redact("first-canary 482913") == "first-canary 482913"


def test_concurrent_scopes_mask_only_their_own_codes_and_credentials():
    text = "first-canary 482913; second-canary 365901"

    async def run(secret, code, ready, peer_ready):
        with redaction.secret_scope(secret) as active:
            active.remember_codes(code)
            ready.set()
            await peer_ready.wait()
            return redaction.redact(text)

    async def run_both():
        a_ready = asyncio.Event()
        b_ready = asyncio.Event()
        return await asyncio.gather(
            run("first-canary", "482913", a_ready, b_ready),
            run("second-canary", "365901", b_ready, a_ready),
        )

    assert asyncio.run(run_both()) == [
        "*** ***; second-canary 365901",
        "first-canary 482913; *** ***",
    ]
    assert redaction.redact(text) == text


def test_active_scope_redacts_error_text_and_logged_traceback(caplog):
    logger = logging.getLogger(__name__)
    with redaction.secret_scope() as active:
        active.remember_codes("482913")
        active.remember_sensitive("fixture-credential")
        try:
            raise ValueError("PIN 482-913 with fixture-credential")
        except ValueError as error:
            assert redaction.redact(str(error)) == "PIN *** with ***"
            logger.exception("rejected fixture-credential")
    assert "rejected ***" in caplog.text
    assert "ValueError: PIN *** with ***" in caplog.text
    assert "482-913" not in caplog.text
    assert "fixture-credential" not in caplog.text


def test_recording_scope_masks_overlapping_outer_and_recording_values():
    recorder = redaction.Redactor()
    recorder.remember_sensitive("scope-canary")
    with redaction.secret_scope("outer-scope"):
        with redaction.secret_scope(redactor=recorder, recording=True):
            assert redaction.redact("outer-scope-canary") == "***"


def test_argument_masking_masks_keys_and_whole_values():
    with redaction.secret_scope("fixture-credential"):
        assert redaction.mask_step_args(
            {"prefix fixture-credential": ["error fixture-credential", "OTP 482913"]},
            contains_code=lambda text: "482913" in text,
        ) == {"prefix ***": ["***", "***"]}


def test_remember_sensitive_does_not_coerce_opaque_values():
    class OpaqueSecret:
        def __str__(self):
            raise AssertionError("opaque secret was rendered")

        __repr__ = __str__

    redactor = redaction.Redactor()
    with pytest.raises(TypeError, match="Redaction values must be strings"):
        redactor.remember_sensitive(["fixture-credential", OpaqueSecret()])
    assert redactor.redact("fixture-credential") == "fixture-credential"
