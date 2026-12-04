import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from mobilerun_core import (
    ActionCall,
    ActionEvent,
    AsyncDevice,
    FocusUnknown,
    NoFocusedInput,
    SecretInputRejected,
)

from mobilerun.core.credentials import (
    CloudCredentials,
    CredentialDeviceRequired,
    CredentialPolicy,
    CredentialProvider,
    DictCredentials,
    EnvCredentials,
    FileCredentials,
    cloud,
)
from mobilerun.core.extensions import compile_tools
from mobilerun.core.runs import ActionRecording
from mobilerun.errors import CredentialError, CredentialFieldNotFound
from mobilerun.errors.credentials import CredentialReadError
from mobilerun.macro.errors import MacroSecretError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.player import MacroPlayer
from mobilerun.models.cloud_task import CloudCredentialReference
from mobilerun.utils.credentials.masking import CredentialMasks
from mobilerun.utils.redaction import redact
from tests.support.devices import FakeDriver, fake_device

CANARY = "protected-input-canary"


def test_provider_needs_no_private_hooks_for_an_empty_vault() -> None:
    vault = CredentialProvider()
    assert asyncio.run(vault.list()) == []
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
    with pytest.raises(CredentialDeviceRequired, match="device=") as caught:
        asyncio.run(vault.type_secret("github"))
    assert "private-canary" not in str(caught.value)
    assert "private-canary" not in repr(caught.value)
    assert asyncio.run(vault.list()) == [
        {"package": None, "name": "github", "fields": ["password"]}
    ]


@pytest.mark.anyio
async def test_macro_rejects_vault_without_protected_typing_before_playback() -> None:
    driver = FakeDriver(supported={"tap"})
    async with fake_device(driver=driver) as device:
        vault = DictCredentials({"login": CANARY}, device=device)
        player = MacroPlayer(device, extensions=[vault])
        steps = [
            MacroStep(schema_version=2, i=1, action="tap", args={"x": 1, "y": 2}),
            MacroStep(
                schema_version=2,
                i=2,
                action="extension_call",
                args={"name": "vault.type_secret", "arguments": {"name": "login"}},
            ),
        ]
        with pytest.raises(MacroSecretError, match="type_secret.*step 2"):
            await player.replay_macro(steps)
    assert driver.calls == []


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
                        schema_version=2,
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


@pytest.mark.parametrize("kind", ["dict", "env", "file", "cloud"])
def test_provider_types_via_core_and_keeps_evidence_safe(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = FakeDriver()
    device = fake_device(driver=driver, humanize=True)
    name = "github"
    received: list[bool] = []
    input_text = driver.input_text

    async def input_probe(
        text: str, *, clear: bool = False, humanize: bool = False
    ) -> bool:
        received.append(text == CANARY and not clear and not humanize)
        logging.getLogger("fake-driver.probe").warning("driver received %s", text)
        # The shared fake logs ordinary typing verbatim. Its probe is the
        # plaintext transport boundary for this test; record only a safe value.
        return await input_text(redact(text), clear=clear, humanize=humanize)

    monkeypatch.setattr(driver, "input_text", input_probe)
    vault: DictCredentials
    if kind == "dict":
        vault = DictCredentials({name: CANARY}, device=device)
    elif kind == "env":
        monkeypatch.setenv(f"TEST_VAULT_{name}", CANARY)
        vault = EnvCredentials("TEST_VAULT_", device=device)
    elif kind == "file":
        path = tmp_path / "credentials.json"
        path.write_text(json.dumps({name: CANARY}))
        path.chmod(0o600)
        vault = FileCredentials(path, device=device)
    else:

        async def list_secrets(
            *args: object, **kwargs: object
        ) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    package_name="example-app",
                    credential_name=name,
                    fields=[SimpleNamespace(field_type="password", value=CANARY)],
                )
            ]

        monkeypatch.setattr(cloud.Vault, "list", list_secrets)
        vault = CloudCredentials(api_key="fake-api-key", device=device)

    hooks: list[ActionCall | ActionEvent] = []

    async def before(phone: AsyncDevice, call: ActionCall) -> None:
        assert phone is device
        hooks.append(call)

    async def after(phone: AsyncDevice, event: ActionEvent) -> None:
        assert phone is device
        hooks.append(event)

    async def run() -> None:
        async with device, device.use_action_hooks(before=before, after=after):
            try:
                await vault.list()
                tool = next(
                    t
                    for t in compile_tools([vault])
                    if t.name == "vault.type_secret_github"
                )
                with CredentialMasks.scope() as masks:
                    assert await tool.invoke({}) is None
                    state = {"phone_state": {}, "nodes": [{"text": CANARY}]}
                    assert masks.snapshot(state)["nodes"] == [
                        {"text": "[secret:github]"}
                    ]
                assert await vault.context()
                if kind == "cloud":
                    assert (await vault.cloud_task_inputs()).credential_references == (
                        CloudCredentialReference("example-app", name),
                    )
                assert CANARY not in repr(await vault.cloud_task_inputs())
                assert CANARY not in repr(await vault.context())
            finally:
                await vault.close()

    asyncio.run(run())
    assert received == [True]
    assert [hook.action.name for hook in hooks] == ["type_secret", "type_secret"]
    for hook in hooks:
        secret_arg = hook.action.arguments["secret"]
        if type(secret_arg) is not str or secret_arg != "***":
            pytest.fail(
                "The hook did not receive a plain redaction marker", pytrace=False
            )
        if CANARY in repr(hook.action.arguments):
            pytest.fail("The hook arguments contain the secret value", pytrace=False)
    assert [call[0] for call in driver.calls] == ["get_ui_tree", "input_text"]
    assert CANARY not in repr((hooks, driver.calls, device, vault))
    assert "driver received ***" in caplog.text
    assert CANARY not in caplog.text


def test_recorded_credential_masks_later_rows(tmp_path: Path) -> None:
    async def run() -> Path:
        async with fake_device() as device:
            vault = DictCredentials({"github": CANARY}, device=device)
            async with ActionRecording(device, runs_dir=tmp_path) as recording:
                with CredentialMasks.scope(redactor=recording.redactor):
                    async with recording.extension_call(
                        "vault.type_secret", {"name": "github"}
                    ):
                        await vault.type_secret("github")
                # Simulate a later device action with an argument containing a UI echo.
                await device.type(f"echo: {CANARY}")
                recording.finish("succeeded")
                return recording.run_dir / "steps.jsonl"

    content = asyncio.run(run()).read_text()
    assert CANARY not in content
    rows = [json.loads(line) for line in content.splitlines()]
    assert [row["action"] for row in rows] == ["extension_call", "type"]
    assert rows[0]["args"]["arguments"] == {"name": "github"}


def test_direct_vault_typing_masks_enclosing_recordings_but_not_later_runs(
    tmp_path: Path,
) -> None:
    echo = f"x{CANARY}y"

    async def run() -> tuple[Path, Path, Path]:
        async with fake_device() as device, fake_device() as other_device:
            vault = DictCredentials({"login": CANARY}, device=device)
            async with ActionRecording(other_device, runs_dir=tmp_path) as outer:
                async with ActionRecording(device, runs_dir=tmp_path) as inner:
                    await vault.type_secret("login")
                    await device.type(echo)
                    inner.finish("succeeded")
                await other_device.type(echo)
                outer.finish("succeeded")
            async with ActionRecording(device, runs_dir=tmp_path) as independent:
                await device.type(echo)
                independent.finish("succeeded")
        return inner.run_dir, outer.run_dir, independent.run_dir

    inner, outer, independent = asyncio.run(run())

    def recorded_text(run_dir: Path) -> str:
        lines = (run_dir / "steps.jsonl").read_text().splitlines()
        return json.loads(lines[-1])["args"]["text"]

    if recorded_text(inner) != "***" or recorded_text(outer) != "***":
        pytest.fail("Credential echo leaked into recorded typing", pytrace=False)
    if recorded_text(independent) != echo:
        pytest.fail("An independent recording inherited a credential", pytrace=False)


@pytest.mark.parametrize(
    ("case", "error", "writes"),
    [
        ("unfocused", NoFocusedInput, 0),
        ("unknown", FocusUnknown, 0),
        ("rejected", SecretInputRejected, 1),
    ],
)
def test_core_typing_errors_are_preserved_without_retries(
    case: str, error: type[Exception], writes: int
) -> None:
    driver = FakeDriver()
    if case == "unfocused":
        driver.ui_tree["a11y_tree"][0]["isFocused"] = False
    elif case == "unknown":
        driver.ui_tree["degraded"] = True
    else:
        driver.failures["input_text"] = RuntimeError(CANARY)

    async def run() -> None:
        async with fake_device(driver=driver) as device:
            vault = DictCredentials({"github": CANARY}, device=device)
            with pytest.raises(error) as caught:
                await vault.type_secret("github")
            assert CANARY not in str(caught.value)
            assert CANARY not in repr(caught.value)
            assert caught.value.__context__ is None

    asyncio.run(run())
    assert sum(call[0] == "input_text" for call in driver.calls) == writes


def test_lookup_failure_discards_unsafe_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(package: str | None) -> None:
        raise RuntimeError(CANARY)

    async def run() -> None:
        async with fake_device() as device:
            vault = DictCredentials({"github": CANARY}, device=device)
            monkeypatch.setattr(vault, "_list_credentials", fail)
            with pytest.raises(CredentialReadError) as caught:
                await vault.type_secret("github")
            assert CANARY not in str(caught.value)
            assert CANARY not in repr(caught.value)
            assert caught.value.__context__ is None

    asyncio.run(run())


def test_protected_or_ambiguous_credential_does_not_write() -> None:
    driver = FakeDriver()

    async def run() -> None:
        async with fake_device(driver=driver) as device:
            vault = DictCredentials(
                {p: {"card": {"number": CANARY}} for p in ("a", "b")}, device=device
            )
            vault.policies = (
                CredentialPolicy("card", "number", "a", requires_approval=True),
            )
            with pytest.raises(CredentialFieldNotFound):
                await vault.type_secret("card")
            with pytest.raises(CredentialError, match="host approval"):
                await vault.type_secret("card", package="a", field="number")
            with pytest.raises(CredentialFieldNotFound):
                await vault.type_secret("missing")

    asyncio.run(run())
    assert driver.calls == []
