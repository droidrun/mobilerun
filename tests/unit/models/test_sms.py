from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest


def make_sms_message(**optional_fields):
    from mobilerun import models

    assert hasattr(models, "SmsMessage"), "SmsMessage must be a public framework model"
    return models.SmsMessage(
        id="message-1",
        direction="inbound",
        status="received",
        occurred_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        **optional_fields,
    )


def test_sms_message_is_frozen():
    sms_message = make_sms_message()
    with pytest.raises(FrozenInstanceError):
        sms_message.status = "changed"


def test_sms_message_optional_fields_default_none():
    sms_message = make_sms_message()
    assert sms_message.body is None
    assert sms_message.peer_number is None
    assert sms_message.detected_sender is None


def test_sms_message_repr_omits_body():
    sms_message = make_sms_message(body="Your verification code is 123456")
    assert "123456" not in repr(sms_message)


def test_sms_message_repr_omits_peer_number():
    recipient = "+15551234567"
    message = make_sms_message(peer_number=recipient)
    assert message.peer_number == recipient
    assert recipient not in repr(message)
