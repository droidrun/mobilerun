import asyncio
import json
from pathlib import Path

import pytest
from mobilerun_core.domains import DictCredentials, EnvCredentials, FileCredentials

from mobilerun.core.credentials.store import LocalCredentialStore
from mobilerun.core.operator import Operator
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.player import MacroPlayer
from tests.support.devices import FakeDriver, fake_device

CANARY = "protected-input-canary"


async def _operator(vault, device=None):
    operator = Operator(tools=[credential async for credential in vault.list()])
    if device is not None:
        operator.preflight(device)
    return operator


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
                vault = DictCredentials({"login": CANARY})
            elif kind == "env":
                monkeypatch.setenv("TEST_VAULT_login", CANARY)
                vault = EnvCredentials("TEST_VAULT_")
            else:
                path = tmp_path / "credentials.json"
                path.write_text(
                    json.dumps({"example.app": {"login": {"password": CANARY}}})
                )
                path.chmod(0o600)
                vault = FileCredentials(path)
            operator = await _operator(vault, device)
            (operation,) = operator.tools()
            await operation.invoke(
                {"id": operator._resources[0].id, "field": "password"}
            )

    asyncio.run(run())
    assert received == [CANARY]


@pytest.mark.anyio
async def test_secret_requires_focused_editable_input() -> None:
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["isFocused"] = False
    async with fake_device(driver=driver) as device:
        vault = DictCredentials({"login": CANARY})
        (operation,) = (await _operator(vault, device)).tools()
        with pytest.raises(
            ToolInvocationError, match="credential_type_field"
        ) as caught:
            await operation.invoke({"id": "/login", "field": "password"})
        assert caught.value.code == "SecretInputRejected"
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
        driver.ui_tree["phone_state"]["packageName"] = "app.test"
        vault = LocalCredentialStore(path)
        assert await vault.list() == [
            {"package": "app.test", "name": "login", "fields": ["password"]}
        ]
        (operation,) = (await _operator(vault.credentials(), device)).tools()
        await operation.invoke({"id": "app.test/login", "field": "password"})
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
            (operation,) = (
                await _operator(DictCredentials({"login": CANARY}), device)
            ).tools()
            await operation.invoke({"id": "/login", "field": "password"})
    assert calls[-1].action.arguments["secret"] == "***"
    assert CANARY not in repr(calls)


@pytest.mark.anyio
async def test_empty_collection_grants_nothing():
    operator = await _operator(DictCredentials({}))
    assert operator._resources == operator.extensions == operator.tools() == ()


@pytest.mark.anyio
async def test_type_secret_requires_explicit_device():
    operator = await _operator(DictCredentials({"github": "private-canary"}))
    (operation,) = operator.tools()
    with pytest.raises(ToolInvocationError) as caught:
        await operation.invoke({"id": "/github", "field": "password"})
    assert caught.value.code == "ExtensionBindError"
    assert "private-canary" not in repr(caught.value)
    assert "private-canary" not in repr(await operator.context())
    with pytest.raises(AttributeError):
        operator.extensions = ()


@pytest.mark.anyio
async def test_compile_only_selected_credential_without_exposing_values():
    vault = DictCredentials({"gmail": "private-canary", "github": "another-canary"})
    operator = Operator(tools=[await vault.get("/github")])
    (operation,) = operator.tools()
    assert operation.name == "credential_type_field"
    assert operation.input_schema["properties"]["id"]["const"] == "/github"
    assert "gmail" not in repr(await operator.context())
    assert "canary" not in repr(
        (
            operation,
            operation.input_schema,
            operation.output_schema,
            await operator.context(),
        )
    )


@pytest.mark.anyio
async def test_duplicate_names_have_distinct_ids_and_replay():
    entries = {
        "a_b": {"login": {"password": "second"}},
        "a.b": {"login": {"password": "first"}},
        "a_b_login": CANARY,
    }
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        operator = await _operator(DictCredentials(entries), device)
        (operation,) = operator.tools()
        assert operation.input_schema["properties"]["id"]["enum"] == [
            "a_b/login",
            "a.b/login",
            "/a_b_login",
        ]
        player = MacroPlayer(device, extensions=operator.extensions)
        for package in ("a.b", "a_b"):
            driver.ui_tree["phone_state"]["packageName"] = package
            await operation.invoke({"id": f"{package}/login", "field": "password"})
            await player.play_step(
                MacroStep(
                    schema_version=3,
                    i=1,
                    action="extension_call",
                    args={
                        "name": "vault.type_secret",
                        "arguments": {"name": "login", "package": package},
                    },
                )
            )
    assert [args[0] for name, args, _ in driver.calls if name == "input_text"] == [
        "first",
        "first",
        "second",
        "second",
    ]


@pytest.mark.anyio
async def test_flat_credential_is_reachable_when_a_package_reuses_its_name():
    driver = FakeDriver()
    vault = DictCredentials(
        {"login": CANARY, "example.app": {"login": {"password": "scoped-canary"}}}
    )
    async with fake_device(driver=driver) as phone:
        (operation,) = (await _operator(vault, phone)).tools()
        for identifier in ("/login", "example.app/login"):
            await operation.invoke({"id": identifier, "field": "password"})
    assert [args[0] for name, args, _ in driver.calls if name == "input_text"] == [
        CANARY,
        "scoped-canary",
    ]


@pytest.mark.anyio
async def test_lookup_failure_discards_unsafe_exception(monkeypatch):
    async def fail(*args):
        raise RuntimeError(CANARY)

    async with fake_device() as device:
        operator = await _operator(DictCredentials({"github": CANARY}), device)
        monkeypatch.setattr(operator._resources[0], "_read_value", fail)
        (operation,) = operator.tools()
        with pytest.raises(ToolInvocationError) as caught:
            await operation.invoke({"id": "/github", "field": "password"})
        assert caught.value.code == "SecretInputRejected"
        assert CANARY not in str(caught.value)
        assert CANARY not in repr(caught.value)
        assert caught.value.__context__ is None


def test_invalid_private_file_does_not_echo_content(tmp_path):
    path = tmp_path / "private.yaml"
    path.write_text("login: [fixture")
    path.chmod(0o600)
    with pytest.raises(ValueError) as caught:
        LocalCredentialStore(path).credentials()
    assert "fixture" not in repr(caught.value)
    assert caught.value.__context__ is None
