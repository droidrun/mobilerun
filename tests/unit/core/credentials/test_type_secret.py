import asyncio
import json
from pathlib import Path

import pytest

from mobilerun.core.credentials import (
    CredentialProvider,
    DictCredentials,
    EnvCredentials,
    FileCredentials,
)
from mobilerun.core.extensions import compile_tools
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.player import MacroPlayer
from tests.support.devices import FakeDriver, fake_device

CANARY = "protected-input-canary"


@pytest.mark.parametrize("kind", ["dict", "env", "file"])
def test_local_providers_type_resolved_value(kind, tmp_path: Path, monkeypatch):
    driver = FakeDriver()
    received = []

    async def input_probe(text: str, **kwargs: object) -> bool:
        received.append(text)
        return True

    driver.input_text = input_probe

    async def run():
        async with fake_device(driver=driver) as device:
            if kind == "dict":
                vault = DictCredentials({"login": CANARY}, device=device)
            elif kind == "env":
                monkeypatch.setenv("TEST_VAULT_login", CANARY)
                vault = EnvCredentials("TEST_VAULT_", device=device)
            else:
                path = tmp_path / "credentials.json"
                path.write_text(json.dumps({"login": CANARY}))
                path.chmod(0o600)
                vault = FileCredentials(path, device=device)
            await vault.type_secret("login")
            await vault.close()

    asyncio.run(run())
    assert received == [CANARY]


@pytest.mark.anyio
async def test_secret_requires_focused_editable_input() -> None:
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["isFocused"] = False
    async with fake_device(driver=driver) as device:
        vault = DictCredentials({"login": CANARY}, device=device)
        with pytest.raises(ToolInvocationError, match="vault.type_secret") as caught:
            await vault.type_secret("login")
        assert caught.value.code == "NoFocusedInput"
        assert not any(call[0] == "input_text" for call in driver.calls)


@pytest.mark.anyio
async def test_file_credentials_skip_empty_fields(tmp_path: Path) -> None:
    path = tmp_path / "credentials.json"
    path.write_text(
        json.dumps({"app.test": {"login": {"email": "", "password": CANARY}}})
    )
    path.chmod(0o600)
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        vault = FileCredentials(path, device=device)
        assert await vault.list_metadata() == [
            {"package": "app.test", "name": "login", "fields": ["password"]}
        ]
        await vault.type_secret("login", package="app.test")
        assert any(
            call[0] == "input_text" and call[1] == (CANARY,) for call in driver.calls
        )


@pytest.mark.anyio
async def test_secret_action_hook_receives_masked_argument() -> None:
    calls = []
    async with fake_device() as device:

        async def before(device, call):
            calls.append(call)

        async with device.use_action_hooks(before=before):
            await DictCredentials({"login": CANARY}, device=device).type_secret("login")
    assert calls[-1].action.arguments["secret"] == "***"
    assert CANARY not in repr(calls)


def test_provider_needs_no_private_hooks_for_an_empty_vault() -> None:
    vault = CredentialProvider()
    assert asyncio.run(vault.list_metadata()) == []
    assert [tool.name for tool in compile_tools([vault])] == ["vault.list"]


def test_vault_exposes_read_only_device_binding() -> None:
    device = fake_device()
    vault = DictCredentials({}, device=device)
    assert vault.device is device
    assert DictCredentials({}).device is None
    with pytest.raises(AttributeError):
        vault.device = None  # type: ignore[misc]


def test_type_secret_requires_explicit_device() -> None:
    vault = DictCredentials({"github": "private-canary"})
    with pytest.raises(ToolInvocationError, match="vault.type_secret") as caught:
        asyncio.run(vault.type_secret("github"))
    assert "private-canary" not in str(caught.value)
    assert "private-canary" not in repr(caught.value)
    assert asyncio.run(vault.list_metadata()) == [
        {"package": None, "name": "github", "fields": ["password"]}
    ]


def test_compile_secret_atomics_without_exposing_values() -> None:
    vault = DictCredentials({"gmail": "private-canary", "github": "another-canary"})
    tools = compile_tools([vault])
    assert [tool.name for tool in tools] == [
        "vault.list",
        "vault.type_secret_github",
        "vault.type_secret_gmail",
    ]
    for tool in tools[1:]:
        assert tool.input_schema["properties"] == {}
        assert tool.name.removeprefix("vault.type_secret_") in tool.description
        assert "canary" not in json.dumps([tool.input_schema, tool.output_schema])


def test_duplicate_credential_names_get_distinct_package_aliases_and_replay() -> None:
    first_canary = "first-package-secret-canary"
    second_canary = "second-package-secret-canary"
    driver = FakeDriver()
    written_packages = []

    async def input_probe(
        text: str, *, clear: bool = False, humanize: bool = False
    ) -> bool:
        written_packages.append(
            "a.b" if text == first_canary else "a_b" if text == second_canary else None
        )
        return True

    driver.input_text = input_probe
    entries = {
        "a_b": {"login": {"password": second_canary}},
        "a.b": {"login": {"password": first_canary}},
        # This legal credential name would collide under naïve concatenation.
        "a_b_login": CANARY,
    }

    async def run() -> None:
        async with fake_device(driver=driver) as device:
            vault = DictCredentials(entries, device=device)
            first_name = "vault.type_secret__encoded_p612e62_n6c6f67696e"
            second_name = "vault.type_secret__encoded_p615f62_n6c6f67696e"
            tools = {tool.name: tool for tool in compile_tools([vault])}
            assert set(tools) == {
                "vault.list",
                "vault.type_secret_a_b_login",
                first_name,
                second_name,
            }
            player = MacroPlayer(device, extensions=[vault])
            for alias, package in ((first_name, "a.b"), (second_name, "a_b")):
                tool = tools[alias]
                assert tool.input_schema["properties"] == {}
                visible = repr(
                    (
                        tool.name,
                        tool.description,
                        tool.input_schema,
                        tool.output_schema,
                        tool,
                    )
                )
                if any(
                    value in visible for value in (first_canary, second_canary, CANARY)
                ):
                    pytest.fail(
                        "A credential value was exposed in its descriptor",
                        pytrace=False,
                    )
                await tool.invoke({})
                await player.play_step(
                    MacroStep(
                        schema_version=3,
                        i=1,
                        action="extension_call",
                        args={
                            "name": tool.canonical_name,
                            "arguments": {"name": "login", "package": package},
                        },
                    )
                )

    asyncio.run(run())
    assert written_packages == ["a.b", "a.b", "a_b", "a_b"]


def test_flat_credential_is_reachable_when_a_package_reuses_its_name() -> None:
    driver = FakeDriver()
    typed = []

    async def input_probe(
        text: str, *, clear: bool = False, humanize: bool = False
    ) -> bool:
        typed.append(text == CANARY)
        return True

    driver.input_text = input_probe

    async def run() -> None:
        async with fake_device(driver=driver) as device:
            vault = DictCredentials(
                {"login": CANARY, "app": {"login": {"password": "scoped-canary"}}},
                device=device,
            )
            tools = compile_tools([vault])
            assert [tool.name for tool in tools] == [
                "vault.list",
                "vault.type_secret__encoded_u_n6c6f67696e",
                "vault.type_secret__encoded_p617070_n6c6f67696e",
            ]
            for tool in tools[1:]:
                await tool.invoke({})

    asyncio.run(run())
    assert typed == [True, False]


def test_lookup_failure_discards_unsafe_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(package: str | None) -> None:
        raise RuntimeError(CANARY)

    async def run() -> None:
        async with fake_device() as device:
            vault = DictCredentials({"github": CANARY}, device=device)
            monkeypatch.setattr(vault, "_list_credentials", fail)
            with pytest.raises(ToolInvocationError) as caught:
                await vault.type_secret("github")
            assert CANARY not in str(caught.value)
            assert CANARY not in repr(caught.value)
            assert caught.value.__context__ is None

    asyncio.run(run())
