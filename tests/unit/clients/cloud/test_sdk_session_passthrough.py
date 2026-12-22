"""The SDK session preserves core's missing-credentials error."""

import pytest
from mobilerun_core.errors import CloudCredentialsRequired

from mobilerun.clients.cloud.transport import client


def test_cloud_client_preserves_core_credentials_error(monkeypatch):
    error = CloudCredentialsRequired()

    def missing(**kwargs):
        raise error

    monkeypatch.setattr(client, "core_session", missing)
    with pytest.raises(CloudCredentialsRequired) as caught:
        client.cloud_client()
    assert caught.value is error
