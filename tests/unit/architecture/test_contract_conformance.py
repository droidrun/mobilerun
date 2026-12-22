"""Framework providers and tool schemas conform to the contracts they consume."""

import pytest
from mobilerun_core import Credentials, Secret
from pydantic import TypeAdapter

from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from mobilerun.models import CredentialMetadata


@pytest.mark.anyio
@pytest.mark.parametrize("provider", [DictCredentials, EnvCredentials, FileCredentials])
async def test_local_credential_providers_resolve_a_secret(
    provider, tmp_path, monkeypatch
):
    if provider is DictCredentials:
        credentials = provider({"example": "fixture"})
    elif provider is EnvCredentials:
        monkeypatch.setenv("ARCH_TEST_SECRET_example", "fixture")
        credentials = provider(prefix="ARCH_TEST_SECRET_")
    else:
        path = tmp_path / "credentials.yaml"
        path.touch(mode=0o600)
        path.write_text("example: fixture\n")
        credentials = provider(path)

    assert isinstance(credentials, Credentials)
    assert await credentials.lookup(
        "example", field="password", package_name=None
    ) == Secret("fixture")


def test_credentials_metadata_supports_pydantic_action_schema():
    schema = TypeAdapter(list[CredentialMetadata]).json_schema()["$defs"][
        "CredentialMetadata"
    ]
    assert set(schema["properties"]) == {"package", "name", "fields", "source"}
    assert schema["properties"]["source"]["type"] == "string"
    assert set(schema["required"]) == {"package", "name", "fields"}
