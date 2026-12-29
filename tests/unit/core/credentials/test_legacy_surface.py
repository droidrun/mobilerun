"""Public vault contracts from the 1.0 release."""

import pytest

from mobilerun.core import credentials
from mobilerun.core.extensions import compile_tools
from mobilerun.errors.credentials import CredentialDeviceRequired
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.credentials import Credential
from tests.support.devices import FakeDriver, fake_device


def test_vault_import_identity():
    from mobilerun.core.credentials import base, file, store

    assert file.LocalCredentialStore is store.LocalCredentialStore
    assert base.Credential is Credential
    assert base.CredentialDeviceRequired is CredentialDeviceRequired


def test_vault_exports():
    assert credentials.Credential is Credential
    assert credentials.CredentialDeviceRequired is CredentialDeviceRequired
    assert issubclass(credentials.CloudCredentials, credentials.CredentialProvider)


@pytest.mark.anyio
async def test_local_vaults(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_VAULT_login", "fixture")
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = credentials.FileCredentials(tmp_path / "private.yml", device=phone)
        await vault.save(None, "login", {"password": "first"})
        await vault.update(None, "login", "password", "fixture")
        for provider in (
            vault,
            credentials.DictCredentials({"login": "fixture"}, device=phone),
            credentials.EnvCredentials("SAMPLE_VAULT_", device=phone),
        ):
            assert await provider.list() == [
                {"name": "login", "package": None, "fields": ["password"]}
            ]
            assert [t.name for t in compile_tools([provider])] == [
                "vault.list",
                "vault.type_secret_login",
            ]
            await compile_tools([provider])[1].invoke({})
        await vault.delete(None, "login")
        assert await vault.list() == []
        assert not vault.secrets()
    assert [args[0] for verb, args, *_ in driver.calls if verb == "input_text"] == [
        "fixture"
    ] * 3


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["focus", "package", "ambiguous", "unbound"])
async def test_denied_secret_never_typed(reason):
    driver = FakeDriver()
    if reason == "focus":
        driver.ui_tree["a11y_tree"][0]["isFocused"] = False
    entries = {"login": "fixture"}
    if reason == "ambiguous":
        entries["example.app"] = {"login": {"password": "other"}}
    if reason == "package":
        entries = {"foreign.app": {"login": {"password": "fixture"}}}
    async with fake_device(driver=driver) as phone:
        provider = credentials.DictCredentials(
            entries, device=None if reason == "unbound" else phone
        )
        with pytest.raises(ToolInvocationError) as error:
            await provider.type_secret("login")
        assert (
            error.value.code
            == {
                "focus": "SecretInputRejected",
                "package": "SecretInputRejected",
                "ambiguous": "CredentialFieldNotFound",
                "unbound": "CredentialDeviceRequired",
            }[reason]
        )
        assert "fixture" not in repr(error.value)
        assert error.value.__context__ is None
    assert not any(call[0] == "input_text" for call in driver.calls)


@pytest.mark.anyio
async def test_plugin_fields_and_scoped_aliases():
    class PluginMeta(type):
        pass

    class Plugin(credentials.CredentialProvider, metaclass=PluginMeta):
        def __init__(self, phone):
            super().__init__(device=phone, name="bank")
            self._credentials = [
                Credential(None, "login", {"password": "first"}),
                Credential(
                    "example.app", "login", {"email": "second", "password": "third"}
                ),
            ]

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        provider = Plugin(phone)
        tools = compile_tools([provider])
        assert [tool.name for tool in tools] == [
            "bank.list",
            "bank.type_secret__encoded_u_n6c6f67696e",
            "bank.type_secret__encoded_p6578616d706c652e617070_n6c6f67696e",
        ]
        for tool in tools[1:]:
            await tool.invoke({})
        await provider.type_secret("login", package="example.app", field="email")
    assert [args[0] for verb, args, *_ in driver.calls if verb == "input_text"] == [
        "first",
        "third",
        "second",
    ]


@pytest.mark.anyio
async def test_app_change_during_protected_input():
    driver = FakeDriver()
    read = driver.get_ui_tree

    async def switch(*, filter: bool = True):
        tree = await read(filter=filter)
        driver.ui_tree["phone_state"]["packageName"] = "elsewhere.app"
        return tree

    driver.get_ui_tree = switch
    async with fake_device(driver=driver) as phone:
        vault = credentials.DictCredentials(
            {"example.app": {"login": {"password": "fixture"}}}, device=phone
        )
        with pytest.raises(ToolInvocationError) as error:
            await vault.type_secret("login")
        assert error.value.code == "SecretInputRejected"
    assert not any(call[0] == "input_text" for call in driver.calls)


def test_invalid_private_file_does_not_echo_content(tmp_path):
    path = tmp_path / "private.yml"
    path.write_text("login: [fixture")
    path.chmod(0o600)
    with pytest.raises(ValueError) as error:
        credentials.FileCredentials(path)
    assert "fixture" not in repr(error.value)
    assert error.value.__context__ is None
