"""Local credential metadata and secret handling."""

import asyncio
import json

import pytest
from mobilerun_core import Secret

from mobilerun.core.credentials import DictCredentials, FileCredentials
from mobilerun.models.credentials import Credential


def test_credential_mapping_copies_nested_fields_and_keeps_scopes():
    fields = {"username": "fixture-user"}
    records = Credential.from_mapping(
        {"flat": "fixture-password", None: {"general": fields}, "pkg": {"app": fields}}
    )
    fields["username"] = "changed"
    assert records == [
        Credential(None, "flat", {"password": "fixture-password"}),
        Credential(None, "general", {"username": "fixture-user"}),
        Credential("pkg", "app", {"username": "fixture-user"}),
    ]


@pytest.mark.parametrize("kind", ["dict", "file"])
def test_local_fields_are_not_plain_strings(kind, tmp_path):
    if kind == "file":
        path = tmp_path / "credentials.json"
        path.write_text(json.dumps({"login": "password-canary"}))
        path.chmod(0o600)
        vault = FileCredentials(path)
    else:
        vault = DictCredentials({"login": "password-canary"})
    secret = asyncio.run(vault.lookup("login"))
    assert secret == Secret("password-canary")
    assert "password-canary" not in str(secret)
    assert "password-canary" not in repr(secret)
    with pytest.raises(TypeError):
        json.dumps(secret)
