"""Credential errors are preflighted and never expose values."""

import json
import traceback

import pytest
from mobilerun_core.domains import DictCredentials

from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import (
    MacroMismatch,
    MacroMissingExtension,
    MacroPlayer,
    MacroPreflightError,
    MacroSecretError,
    MacroStep,
)
from mobilerun.models import Fingerprint
from tests.support.devices import FakeDriver, fake_device


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def _operator(device, entries):
    vault = DictCredentials(entries)
    operator = Operator(extensions=[item async for item in vault.list()])
    if device is not None:
        operator.preflight(device)
    return operator


def _secret(
    name: str = "login", *, namespace: str = "vault", **selector: str | bool
) -> MacroStep:
    return MacroStep(
        schema_version=3,
        i=2,
        action="extension_call",
        args={
            "name": f"{namespace}.type_secret",
            "arguments": {"name": name, **selector},
        },
    )


def _tap(*, before: Fingerprint | None = None) -> MacroStep:
    return MacroStep(
        schema_version=3, i=1, action="tap", args={"x": 10, "y": 20}, before=before
    )


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["missing", "ambiguous"])
async def test_credential_preflight_stops_before_guard_or_action(case, caplog):
    canary = "synthetic-private-resolver-error"

    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        entries = {"login": "sample-secret"}
        if case == "ambiguous":
            entries["pkg"] = {"login": {"password": canary}}
        operator = await _operator(device, entries)
        player = MacroPlayer(device, extensions=operator.extensions)
        with pytest.raises(MacroSecretError) as caught:
            await player.replay_macro(
                [
                    _tap(
                        before=Fingerprint(app="something", activity=None, elements=())
                    ),
                    _secret("missing" if case == "missing" else "login"),
                ]
            )
    assert driver.calls == []
    assert canary not in "".join(traceback.format_exception(caught.value))
    assert canary not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["vault.type_secret", "counter.add"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["preflight", "handoff"])
async def test_missing_extension_never_partially_replays_without_handler(name, wrapped):
    driver = FakeDriver()
    row = MacroStep(
        schema_version=3,
        i=3,
        action="extension_call",
        args={"name": name, "arguments": {}},
    )
    handed_off = []

    async def run_step(step, play):
        try:
            await play()
        except MacroMissingExtension as exc:
            handed_off.append((step.i, str(exc)))
            return False
        return True

    steps = [_tap(), _tap().model_copy(update={"i": 2}), row]
    async with fake_device(driver=driver) as device:
        player = MacroPlayer(device, delay_between_actions=0)
        if wrapped:
            assert not await player.replay_macro(steps, run_step=run_step)
            [(index, message)] = handed_off
            assert index == 3 and name in message
            assert player.executed_steps == 2
        else:
            with pytest.raises(
                MacroMissingExtension,
                match=rf"Step 3 used extension .*\({name}\).*not provided",
            ):
                await player.replay_macro(steps)
            assert player.executed_steps == 0
    assert driver.calls == [("tap", (10, 20), {})] * (2 if wrapped else 0)


@pytest.mark.anyio
async def test_replay_records_only_the_credential_reference(tmp_path):
    secret = "synthetic-private-value"
    driver = FakeDriver()
    from mobilerun.core.extensions import tool_dispatch_guard

    seen = []
    step = _secret(field="password")
    async with fake_device(driver=driver) as device:
        operator = await _operator(device, {"login": secret})
        async with ActionRecording(
            device, runs_dir=tmp_path, extensions=operator.extensions
        ) as recorder:
            player = MacroPlayer(device, extensions=operator.extensions)
            with tool_dispatch_guard(seen.append):
                assert await player.replay_macro([step])
            recorder.finish("succeeded")

    assert any(call[0:2] == ("input_text", (secret,)) for call in driver.calls)
    [line] = (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    assert secret not in line
    row = json.loads(line)
    assert row["action"] == "extension_call"
    assert row["args"] == step.action.arguments
    assert [entry.canonical_name for entry in seen] == [
        "extensions.credential_type_field"
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("scope", ["flat", "package"])
@pytest.mark.parametrize("missing", [False, True], ids=["present", "missing"])
async def test_credential_replay_selects_only_the_recorded_scope(scope, missing):
    flat_value = "synthetic-flat-credential"
    package_value = "synthetic-package-credential"
    driver = FakeDriver()
    driver.ui_tree["phone_state"]["packageName"] = "com.example"
    typed = []

    async def input_probe(
        text: str, *, clear: bool = False, humanize: bool = False, wpm: int = 0
    ) -> bool:
        typed.append({flat_value: "flat", package_value: "package"}.get(text))
        return True

    driver.input_text = input_probe
    entries = {}
    if not missing or scope != "flat":
        entries["login"] = flat_value
    if not missing or scope != "package":
        entries["com.example"] = {"login": {"password": package_value}}
    step = _secret(unscoped=True) if scope == "flat" else _secret(package="com.example")
    async with fake_device(driver=driver) as device:
        operator = await _operator(device, entries)
        player = MacroPlayer(
            device, delay_between_actions=0, extensions=operator.extensions
        )
        if missing:
            with pytest.raises(MacroSecretError, match="Could not resolve.*step 2"):
                await player.replay_macro([_tap(), step])
            assert driver.calls == []
            assert typed == []
        else:
            assert await player.replay_macro([step])
            assert typed == [scope]


@pytest.mark.anyio
@pytest.mark.parametrize("target", ["other", "missing", "matching"])
async def test_credential_replay_requires_the_same_device_handle(target):
    other_driver, replay_driver = FakeDriver(), FakeDriver()
    typed_on = []

    async def type_on_other(text, **kwargs):
        typed_on.append("other")
        return True

    async def type_on_replay(text, **kwargs):
        typed_on.append("replay")
        return True

    other_driver.input_text = type_on_other
    replay_driver.input_text = type_on_replay
    async with (
        fake_device(driver=other_driver) as other_device,
        fake_device(driver=replay_driver) as replay_device,
    ):
        assert other_device is not replay_device
        assert other_device.device_id == replay_device.device_id
        device = {"other": other_device, "missing": None, "matching": replay_device}[
            target
        ]
        operator = await _operator(device, {"login": "synthetic-credential"})
        player = MacroPlayer(
            replay_device, delay_between_actions=0, extensions=operator.extensions
        )
        if target == "matching":
            assert await player.replay_macro([_tap(), _secret()])
            assert typed_on == ["replay"]
            assert replay_driver.calls[0] == ("tap", (10, 20), {})
        else:
            with pytest.raises(MacroSecretError, match="same device.*step 2"):
                await player.replay_macro([_tap(), _secret()])
            assert typed_on == []
            assert replay_driver.calls == []
        assert other_driver.calls == []


@pytest.mark.anyio
async def test_credential_preflight_rejects_conflicting_scope_selectors():
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        operator = await _operator(
            device,
            {"com.example": {"login": {"password": "synthetic-package-credential"}}},
        )
        player = MacroPlayer(
            device, delay_between_actions=0, extensions=operator.extensions
        )
        with pytest.raises(MacroSecretError, match="Invalid credential reference"):
            await player.replay_macro(
                [_tap(), _secret(package="com.example", unscoped=True)]
            )
    assert driver.calls == []


@pytest.mark.anyio
async def test_stepwise_replay_hands_off_mismatch_after_a_vault_row():
    async with fake_device() as device:
        operator = await _operator(device, {"login": "sample-secret"})
        player = MacroPlayer(device, state_timeout=0, extensions=operator.extensions)
        await player.play_step(_secret())
        with pytest.raises(MacroMismatch) as caught:
            await player.play_step(
                _tap(before=Fingerprint(app="wrong", activity=None, elements=()))
            )
        assert caught.value.phase == "before"


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ["action", "after"])
async def test_credential_step_mismatch_uses_normal_handoff(phase):
    driver = FakeDriver()

    async def input_probe(text: str, **kwargs: object) -> bool:
        return phase != "action"

    driver.input_text = input_probe
    async with fake_device(driver=driver) as device:
        operator = await _operator(device, {"login": "synthetic-value"})
        player = MacroPlayer(device, state_timeout=0, extensions=operator.extensions)
        step = _secret().model_copy(
            update={"after": Fingerprint(app="wrong", activity=None, elements=())}
        )
        with pytest.raises(MacroMismatch) as caught:
            await player.play_step(step)
        assert caught.value.phase == phase
        assert caught.value.step == step


class Counter(Extension):
    def __init__(self) -> None:
        super().__init__(name="counter")
        self.count = 0

    @tool(to_atomic=lambda _: pytest.fail("Replay must not expand atomics"))
    async def add(self, amount: int) -> None:
        """Add to the count."""
        self.count += amount


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name, amount", [("counter.add", 2), ("counter.add", "2"), ("counter.missing", 2)]
)
async def test_canonical_extension_arguments_preflight(name, amount):
    driver = FakeDriver()
    counter = Counter()
    row = MacroStep(
        schema_version=3,
        i=2,
        action="extension_call",
        args={"name": name, "arguments": {"amount": amount}},
    )
    async with fake_device(driver=driver) as device:
        player = MacroPlayer(device, delay_between_actions=0, extensions=[counter])
        if name == "counter.add" and amount == 2:
            assert await player.replay_macro([_tap(), row])
            assert counter.count == 2
            assert driver.calls == [("tap", (10, 20), {})]
        else:
            with pytest.raises(MacroPreflightError):
                await player.replay_macro([_tap(), row])
            assert driver.calls == []
            assert counter.count == 0


@pytest.mark.anyio
async def test_replay_records_extension_only_step(tmp_path):
    counter = Counter()
    step = MacroStep(
        schema_version=3,
        i=1,
        action="extension_call",
        args={"name": "counter.add", "arguments": {"amount": 3}},
    )
    async with fake_device() as device:
        async with ActionRecording(
            device, runs_dir=tmp_path, extensions=[counter]
        ) as recorder:
            player = MacroPlayer(device, extensions=[counter])
            assert await player.replay_macro([step])
            recorder.finish("succeeded")

    assert counter.count == 3
    [line] = (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    row = json.loads(line)
    assert row["action"] == "extension_call"
    assert row["args"] == step.action.arguments
    assert row["ok"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("failure_phase", ["action", "after"])
async def test_extension_input_mismatch_is_handed_off(failure_phase):
    async with fake_device() as device:

        class SecretInput(Extension):
            @tool
            async def enter(self) -> bool:
                await device.type("synthetic-input")
                return failure_phase != "action"

        step = MacroStep(
            schema_version=3,
            i=7,
            action="extension_call",
            args={"name": "input.enter", "arguments": {}},
            after=Fingerprint(app="wrong", activity=None, elements=()),
        )
        player = MacroPlayer(
            device, extensions=[SecretInput(name="input")], state_timeout=0
        )
        with pytest.raises(MacroMismatch) as caught:
            await player.play_step(step)
        assert caught.value.phase == failure_phase
        assert caught.value.step == step


@pytest.mark.anyio
@pytest.mark.parametrize("blocked_by", ["preflight", "screen"])
async def test_replay_does_not_record_an_extension_blocked_before_dispatch(
    tmp_path, blocked_by
):
    counter = Counter()
    step = MacroStep(
        schema_version=3,
        i=1,
        action="extension_call",
        args={
            "name": "counter.add",
            "arguments": {"amount": "invalid" if blocked_by == "preflight" else 3},
        },
        before=Fingerprint(app="wrong", activity=None, elements=()),
    )
    async with fake_device() as device:
        async with ActionRecording(
            device, runs_dir=tmp_path, extensions=[counter]
        ) as recorder:
            player = MacroPlayer(device, extensions=[counter], state_timeout=0)
            expected = (
                MacroPreflightError if blocked_by == "preflight" else MacroMismatch
            )
            with pytest.raises(expected):
                await player.play_step(step)
            assert recorder.step_index == 0
    assert counter.count == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        {"id": "/login", "field": "unknown"},
        {"id": "/unknown", "field": "password"},
    ],
)
async def test_resource_replay_rejects_unavailable_field_before_first_action(arguments):
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = await _operator(phone, {"login": "fixture-password"})
        player = MacroPlayer(phone, extensions=operator.extensions)
        step = MacroStep(
            schema_version=3,
            i=2,
            action="extension_call",
            args={"name": "extensions.credential_type_field", "arguments": arguments},
        )
        with pytest.raises(MacroSecretError, match="step 2"):
            await player.replay_macro([_tap(), step])
    assert not driver.calls


@pytest.mark.anyio
async def test_legacy_replay_cannot_override_a_vault_extension_or_smuggle_values():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = await _operator(phone, {"login": "fixture-password"})
        with pytest.raises(MacroSecretError, match="Invalid credential reference"):
            await MacroPlayer(phone, extensions=operator.extensions).play_step(
                _secret(value="canary")
            )
        with pytest.raises(MacroSecretError, match="unavailable"):
            await MacroPlayer(
                phone, extensions=[Extension(name="vault"), *operator.extensions]
            ).play_step(_secret())
    assert not driver.calls


@pytest.mark.anyio
async def test_custom_credential_namespace_is_explicit_and_preserved(tmp_path):
    from mobilerun.macro import MacroOperator
    from tests.support.macro import write_macro

    args = {"name": "bank.type_secret", "arguments": {"name": "login"}}
    path = write_macro(
        tmp_path, rows=[{"i": 1, "action": "extension_call", "args": args}]
    )
    login = await DictCredentials({"login": "fixture-password"}).get("/login")
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = MacroOperator(
            path, extensions=[login], legacy_credential_namespace="bank"
        )
        async with ActionRecording(
            phone, runs_dir=tmp_path, extensions=operator.extensions
        ) as rec:
            result = await operator.do(phone, "replay")
    assert result.success and result.steps == 1
    assert [args for name, args, _ in driver.calls if name == "input_text"] == [
        ("fixture-password",)
    ]
    assert json.loads((rec.run_dir / "steps.jsonl").read_text())["args"] == args


@pytest.mark.anyio
@pytest.mark.parametrize(
    "selected,recorded", [("vault", "bank"), ("bank", "other"), ("bank", "vault")]
)
async def test_unknown_provider_never_selects_credentials(selected, recorded):
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = await _operator(phone, {"login": "fixture-password"})
        player = MacroPlayer(
            phone, extensions=operator.extensions, legacy_credential_namespace=selected
        )
        with pytest.raises(MacroMissingExtension):
            await player.replay_macro([_tap(), _secret(namespace=recorded)])
    assert driver.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["collision", "ambiguous"])
async def test_custom_credential_namespace_fails_closed_before_actions(case):
    class Bank(Extension):
        @tool
        async def type_secret(self, name: str) -> None:
            pytest.fail("A colliding extension must not run")

    entries = {"login": "fixture-password"}
    if case == "ambiguous":
        entries["pkg"] = {"login": {"password": "another-fixture"}}
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = await _operator(phone, entries)
        extensions = list(operator.extensions)
        if case == "collision":
            extensions.append(Bank(name="bank"))
        player = MacroPlayer(
            phone, extensions=extensions, legacy_credential_namespace="bank"
        )
        with pytest.raises(
            MacroSecretError,
            match="unavailable" if case == "collision" else "Could not resolve",
        ):
            await player.replay_macro([_tap(), _secret(namespace="bank")])
    assert driver.calls == []


@pytest.mark.anyio
async def test_credential_read_failure_is_private_and_only_occurs_at_dispatch(
    monkeypatch, caplog
):
    from unittest.mock import AsyncMock

    caplog.set_level("DEBUG")
    canary = "synthetic-private-source-failure"
    read = AsyncMock(side_effect=ValueError(canary))
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        operator = await _operator(phone, {"login": "fixture-password"})
        monkeypatch.setattr(operator._resources[0], "_read_value", read)
        player = MacroPlayer(phone, extensions=operator.extensions)
        assert await player.replay_macro([_secret()], max_steps=0)
        read.assert_not_called()
        with pytest.raises(MacroMismatch) as caught:
            await player.replay_macro([_secret()])
    read.assert_awaited_once()
    assert caught.value.phase == "action"
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert canary not in "".join(traceback.format_exception(caught.value))
    assert canary not in caplog.text
    assert all(name != "input_text" for name, *_ in driver.calls)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case", ["missing", "other_device", "unbound", "closed", "ambiguous"]
)
async def test_provider_preflight_before_tap(case):
    from mobilerun.core.credentials import DictCredentials as Vault

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone, fake_device() as other:
        target = {"unbound": None, "other_device": other}.get(case, phone)
        entries = {"login": "fixture"}
        if case == "ambiguous":
            entries["example.app"] = {"login": {"password": "fixture"}}
        vault = Vault(entries, device=target, name="bank")
        if case == "closed":
            await vault.close()
        player = MacroPlayer(phone, extensions=[vault])
        with pytest.raises(MacroSecretError):
            await player.replay_macro(
                [
                    _tap(),
                    _secret(
                        "missing" if case == "missing" else "login", namespace="bank"
                    ),
                ]
            )
    assert not driver.calls


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["other_device", "closed"])
@pytest.mark.parametrize("source", ["extensions", "resources"])
async def test_invalid_provider_blocks_replay_without_vault_steps(case, source):
    from mobilerun.core.credentials import DictCredentials as Vault

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone, fake_device() as other:
        target = other if case == "other_device" else phone
        vault = Vault({"login": "private-fixture"}, device=target)
        player = MacroPlayer(phone, **{source: [vault]})
        if case == "closed":
            await vault.close()
        guard = Fingerprint(app="example.app", activity=None, elements=())
        with pytest.raises(MacroSecretError) as caught:
            await player.replay_macro([_tap(), _tap(before=guard)])
    assert not driver.calls
    assert caught.value.__context__ is None
    assert "private-fixture" not in repr(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments, error",
    [({}, MacroPreflightError), ({"name": " "}, MacroSecretError)],
)
async def test_provider_selector_errors_before_tap(arguments, error):
    from mobilerun.core.credentials import DictCredentials as Vault

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = Vault({" ": "fixture"}, device=phone)
        step = MacroStep(
            schema_version=3,
            i=2,
            action="extension_call",
            args={"name": "vault.type_secret", "arguments": arguments},
        )
        with pytest.raises(error) as caught:
            await MacroPlayer(phone, extensions=[vault]).replay_macro([_tap(), step])
        assert type(caught.value) is error
    assert not driver.calls


@pytest.mark.anyio
async def test_provider_override_cannot_relax_recorded_selector():
    from mobilerun.core.credentials import DictCredentials as Vault

    class LenientVault(Vault):
        @tool
        async def type_secret(self, name: str, unscoped: str = "") -> None:
            pass

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = LenientVault({"login": "fixture"}, device=phone)
        with pytest.raises(MacroSecretError):
            await MacroPlayer(phone, extensions=[vault]).replay_macro(
                [_tap(), _secret(unscoped="yes")]
            )
    assert not driver.calls
