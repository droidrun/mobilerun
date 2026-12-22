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


def test_sms_message_repr_omits_message_and_number():
    message = make_sms_message(
        body="Your verification code is 123456", peer_number="+15551234567"
    )
    assert "123456" not in repr(message)
    assert "+15551234567" not in repr(message)
