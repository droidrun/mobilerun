"""Core and framework resources share a type without sharing account ownership."""

import pytest
from mobilerun_core import Credentials, Mailbox, PhoneNumber, Proxy, Resource
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_core.resources.mailbox import CloudMailbox
from mobilerun_core.resources.phone_number import CloudPhoneNumber
from mobilerun_core.resources.proxy import CloudConnectProxy, CloudSocks5Proxy

from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials


@pytest.mark.parametrize(
    ("implementation", "contract"),
    [
        (CloudCredentials, Credentials),
        (CloudMailbox, Mailbox),
        (CloudPhoneNumber, PhoneNumber),
        (CloudConnectProxy, Proxy),
        (CloudSocks5Proxy, Proxy),
        (DictCredentials, Credentials),
        (EnvCredentials, Credentials),
        (FileCredentials, Credentials),
    ],
)
def test_resource_types_share_core_contract(implementation, contract):
    assert issubclass(implementation, contract)
    assert issubclass(contract, Resource)


def test_local_resources_have_no_account_id(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH_TEST_SECRET_password", "fixture")
    for resource in (
        DictCredentials({"password": "fixture"}),
        EnvCredentials(prefix="ARCH_TEST_SECRET_"),
        FileCredentials(tmp_path / "credentials.yaml"),
    ):
        assert resource.id is None
