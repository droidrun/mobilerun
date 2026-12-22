import json
import traceback
from pathlib import Path

import pytest
from mobilerun_core import Credentials, Secret
from mobilerun_core.models.credentials import CredentialEntry
from mobilerun_core.resources.credentials import ANY_PACKAGE

from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from tests.support.devices import FakeDriver, fake_device

CANARY = "protected-input-canary"


@pytest.fixture(autouse=True)
def isolate_device_discovery():
    """These tests use only explicit fake devices."""


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["dict", "env", "file"])
async def test_local_provider_types_secret(kind, tmp_path: Path, monkeypatch):
    if kind == "dict":
        vault = DictCredentials({"login": CANARY})
    elif kind == "env":
        monkeypatch.setenv("TEST_VAULT_login", CANARY)
        vault = EnvCredentials("TEST_VAULT_")
    else:
        path = tmp_path / "credentials.json"
        path.write_text(json.dumps({"login": CANARY}))
        path.chmod(0o600)
        vault = FileCredentials(path)
    assert isinstance(vault, Credentials)
    assert vault.id is None
    assert vault.credential_names == ("login",)
    assert vault.entries == (CredentialEntry("login", ("password",), None),)
    assert CANARY not in repr(vault.entries)
    with pytest.raises(AttributeError):
        vault.entries = ()
    with pytest.raises(AttributeError):
        vault.credential_names = ("other",)
    assert isinstance(await vault.lookup("login"), Secret)
    assert CANARY not in repr(vault)
    driver = FakeDriver()
    received = []

    async def input_probe(text: str, **kwargs: object) -> bool:
        received.append(text)
        return True

    driver.input_text = input_probe
    async with fake_device(driver=driver) as device:
        await vault.type_secret(device, "login")
    assert received == [CANARY]
    await vault.aclose()


@pytest.mark.anyio
async def test_lookup_fields_and_ambiguity():
    vault = DictCredentials({"app": {"login": {"email": "mail", "password": CANARY}}})
    assert (await vault.lookup("login")).reveal() == CANARY
    assert (await vault.lookup("login", field="email")).reveal() == "mail"
    with pytest.raises(ValueError):
        await vault.lookup("login", field="missing")
    duplicate = DictCredentials(
        {"app": {"login": {"password": CANARY}}, "login": "other"}
    )
    with pytest.raises(ValueError):
        await duplicate.lookup("login")


@pytest.mark.anyio
async def test_subclass_lookup_failure_is_redacted():
    class CustomCredentials(DictCredentials):
        async def lookup(self, credential_name, *, field=None, package_name=None):
            raise RuntimeError(CANARY)

    vault = CustomCredentials({})
    async with fake_device() as device:
        with pytest.raises(ValueError) as caught:
            await vault.type_secret(device, "login")
    assert CANARY not in str(caught.value)
    assert CANARY not in repr(caught.value)
    assert CANARY not in "".join(traceback.format_exception(caught.value))


@pytest.mark.anyio
async def test_file_writes_refresh_lookup(tmp_path: Path):
    vault = FileCredentials(tmp_path / "secrets.yaml")
    assert vault.credential_names == ()
    assert vault.entries == ()
    await vault.save(None, "login", {"password": CANARY})
    assert vault.credential_names == ("login",)
    assert vault.entries == (CredentialEntry("login", ("password",), None),)
    assert (await vault.lookup("login")).reveal() == CANARY
    await vault.update(None, "login", "password", "changed")
    assert (await vault.lookup("login")).reveal() == "changed"
    await vault.delete(None, "login")
    assert vault.credential_names == ()
    assert vault.entries == ()
    with pytest.raises(ValueError):
        await vault.lookup("login")


def test_credential_names_preserve_duplicate_entries():
    vault = DictCredentials({"app": {"login": {"password": CANARY}}, "login": "other"})
    assert vault.credential_names == ("login", "login")
    assert CANARY not in repr(vault.credential_names)
    assert vault.entries == (
        CredentialEntry("login", ("password",), None, package_name="app"),
        CredentialEntry("login", ("password",), None),
    )


def test_entries_only_contain_populated_field_names():
    vault = DictCredentials({"app": {"login": {"email": "", "password": CANARY}}})
    assert vault.entries == (CredentialEntry("login", ("password",), None, "app"),)


@pytest.mark.anyio
async def test_lookup_and_typing_select_package():
    vault = DictCredentials({"app": {"login": {"password": CANARY}}, "login": "other"})
    assert (await vault.lookup("login", package_name="app")).reveal() == CANARY
    assert (await vault.lookup("login", package_name=None)).reveal() == "other"
    for package in (ANY_PACKAGE,):
        with pytest.raises(ValueError):
            await vault.lookup("login", package_name=package)
    with pytest.raises(ValueError):
        await vault.lookup("login")
    with pytest.raises(ValueError) as caught:
        await vault.lookup("login", package_name="missing")
    assert CANARY not in str(caught.value)
    driver = FakeDriver()
    received = []

    async def input_probe(text: str, **kwargs: object) -> bool:
        received.append(text)
        return True

    driver.input_text = input_probe
    async with fake_device(driver=driver) as device:
        await vault.type_secret(device, "login", package_name="app")
        await vault.type_secret(device, "login", package_name=None)
        with pytest.raises(ValueError) as caught:
            await vault.type_secret(device, "login", package_name="missing")
    assert received == [CANARY, "other"]
    assert CANARY not in str(caught.value)
