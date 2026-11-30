"""Credential errors are preflighted and never expose values."""

import json
import traceback

import pytest
from mobilerun_core import Secret

from mobilerun.core.credentials import CredentialPolicy, DictCredentials
from mobilerun.core.extensions import Extension, function
from mobilerun.core.runs import ActionRecording
from mobilerun.errors.base import is_value_safe
from mobilerun.macro import (
    MacroError,
    MacroHandoffRefused,
    MacroMismatch,
    MacroPlayer,
    MacroPreflightError,
    MacroSecretError,
    MacroStep,
)
from mobilerun.models import Fingerprint
from mobilerun.utils.credentials.masking import CredentialMasks
from tests.support.devices import FakeDriver, fake_device


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _secret(name: str = "login", **selector: str | bool) -> MacroStep:
    return MacroStep(
        schema_version=2,
        i=2,
        action="extension_call",
        args={"name": "vault.type_secret", "arguments": {"name": name, **selector}},
    )


def _tap(*, before: Fingerprint | None = None) -> MacroStep:
    return MacroStep(
        schema_version=2, i=1, action="tap", args={"x": 10, "y": 20}, before=before
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case", ["no_vault", "missing", "protected", "pre_mask", "lookup_error"]
)
async def test_credential_preflight_stops_before_guard_or_action(case, caplog):
    canary = "synthetic-private-resolver-error"

    class Vault(DictCredentials):
        async def _list_credentials(self, package=None):
            if case == "lookup_error":
                raise ValueError(canary)
            return await super()._list_credentials(package)

    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        vault = Vault({"login": "sample-secret"}, device=device)
        if case == "protected":
            vault.policies = (CredentialPolicy("login", requires_approval=True),)
        elif case == "pre_mask":
            vault.policies = (CredentialPolicy("absent", mask_from_start=True),)
        player = MacroPlayer(device, extensions=[] if case == "no_vault" else [vault])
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
@pytest.mark.parametrize("scope", ["flat", "package"])
@pytest.mark.parametrize("missing", [False, True], ids=["present", "missing"])
async def test_credential_replay_selects_only_the_recorded_scope(scope, missing):
    flat_value = "synthetic-flat-credential"
    package_value = "synthetic-package-credential"
    driver = FakeDriver()
    typed = []

    async def input_probe(text: str, *, clear: bool, humanize: bool) -> bool:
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
        vault = DictCredentials(entries, device=device)
        player = MacroPlayer(device, delay_between_actions=0, extensions=[vault])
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
        vault = DictCredentials({"login": "synthetic-credential"}, device=device)
        player = MacroPlayer(replay_device, delay_between_actions=0, extensions=[vault])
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
        vault = DictCredentials(
            {"com.example": {"login": {"password": "synthetic-package-credential"}}},
            device=device,
        )
        player = MacroPlayer(device, delay_between_actions=0, extensions=[vault])
        with pytest.raises(MacroSecretError, match="Invalid credential reference"):
            await player.replay_macro(
                [_tap(), _secret(package="com.example", unscoped=True)]
            )
    assert driver.calls == []


@pytest.mark.anyio
async def test_stepwise_replay_refuses_handoff_after_a_vault_row():
    async with fake_device() as device:
        vault = DictCredentials({"login": "sample-secret"}, device=device)
        player = MacroPlayer(device, state_timeout=0, extensions=[vault])
        with player.replay_scope():
            await player.play_step(_secret())
            assert player.tainted
            assert CredentialMasks.current.get().active
            with pytest.raises(MacroError, match="handoff refused"):
                await player.play_step(
                    _tap(before=Fingerprint(app="wrong", activity=None, elements=()))
                )
        assert CredentialMasks.current.get() is None
        assert player.tainted


class Counter(Extension):
    def __init__(self) -> None:
        super().__init__(name="counter")
        self.count = 0

    @function(to_atomic=lambda _: pytest.fail("Replay must not expand atomics"))
    async def add(self, amount: int) -> None:
        """Add to the count."""
        self.count += amount


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name, amount", [("counter.add", 2), ("counter.add", "2"), ("missing.add", 2)]
)
async def test_canonical_extension_arguments_preflight(name, amount):
    driver = FakeDriver()
    counter = Counter()
    row = MacroStep(
        schema_version=2,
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
        schema_version=2,
        i=1,
        action="extension_call",
        args={"name": "counter.add", "arguments": {"amount": 3}},
    )
    async with fake_device() as device:
        async with ActionRecording(device, runs_dir=tmp_path) as recorder:
            player = MacroPlayer(device, extensions=[counter], recorder=recorder)
            assert await player.replay_macro([step])
            recorder.finish("succeeded")

    assert counter.count == 3
    [line] = (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    row = json.loads(line)
    assert row["action"] == "extension_call"
    assert row["args"] == step.action.arguments
    assert row["ok"] is True


@pytest.mark.anyio
async def test_replay_records_only_the_vault_reference(tmp_path):
    canary = "synthetic-replay-audit-credential"
    async with fake_device() as device:
        vault = DictCredentials({"login": canary}, device=device)
        async with ActionRecording(device, runs_dir=tmp_path) as recorder:
            player = MacroPlayer(device, extensions=[vault], recorder=recorder)
            await player.play_step(_secret())
            assert player.tainted
            assert recorder.redactor.sensitive_ui
            if canary in recorder.redactor.redact(f"echo: {canary}"):
                pytest.fail("The recorder did not learn the replay mask", pytrace=False)
            recorder.finish("succeeded")

    for path in recorder.run_dir.rglob("*"):
        if path.is_file() and canary.encode() in path.read_bytes():
            pytest.fail("The run contains a plaintext credential", pytrace=False)
    [line] = (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    row = json.loads(line)
    assert row["action"] == "extension_call"
    assert row["args"] == _secret().action.arguments
    assert row["ok"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("failure_phase", ["action", "after"])
async def test_replay_refuses_handoff_after_a_non_vault_extension_types_secret(
    tmp_path, failure_phase
):
    async with fake_device() as device:

        class SecretInput(Extension):
            @function
            async def enter(self) -> bool:
                await device.type_secret(Secret("synthetic-extension-secret"))
                return failure_phase != "action"

        step = MacroStep(
            schema_version=2,
            i=7,
            action="extension_call",
            args={"name": "input.enter", "arguments": {}},
            after=Fingerprint(app="wrong", activity=None, elements=()),
        )
        async with ActionRecording(device, runs_dir=tmp_path) as recorder:
            player = MacroPlayer(
                device,
                extensions=[SecretInput(name="input")],
                recorder=recorder,
                state_timeout=0,
            )
            with pytest.raises(
                MacroHandoffRefused, match=rf"\({failure_phase}\).*handoff refused"
            ) as caught:
                await player.play_step(step)
            assert is_value_safe(caught.value)
            assert vars(caught.value) == {"step_index": 7, "phase": failure_phase}
            assert not isinstance(caught.value, MacroMismatch)
            assert recorder.redactor.sensitive_ui
            assert player.tainted


@pytest.mark.anyio
@pytest.mark.parametrize("already_tainted", [False, True])
async def test_replay_checks_recorder_taint_before_a_guard_mismatch(
    tmp_path, already_tainted
):
    async with fake_device() as device:
        async with ActionRecording(device, runs_dir=tmp_path) as recorder:
            if already_tainted:
                recorder.redactor.mark_sensitive()
            player = MacroPlayer(device, recorder=recorder, state_timeout=0)
            step = _tap(before=Fingerprint(app="wrong", activity=None, elements=()))
            if already_tainted:
                with pytest.raises(
                    MacroHandoffRefused, match=r"\(before\).*handoff refused"
                ) as caught:
                    await player.play_step(step)
                assert is_value_safe(caught.value)
                assert vars(caught.value) == {"step_index": 1, "phase": "before"}
                assert not isinstance(caught.value, MacroMismatch)
            else:
                with pytest.raises(MacroMismatch):
                    await player.play_step(step)
            assert player.tainted is already_tainted
            assert recorder.step_index == 0


@pytest.mark.anyio
@pytest.mark.parametrize("blocked_by", ["preflight", "screen"])
async def test_replay_does_not_record_an_extension_blocked_before_dispatch(
    tmp_path, blocked_by
):
    counter = Counter()
    step = MacroStep(
        schema_version=2,
        i=1,
        action="extension_call",
        args={
            "name": "counter.add",
            "arguments": {"amount": "invalid" if blocked_by == "preflight" else 3},
        },
        before=Fingerprint(app="wrong", activity=None, elements=()),
    )
    async with fake_device() as device:
        async with ActionRecording(device, runs_dir=tmp_path) as recorder:
            player = MacroPlayer(
                device, extensions=[counter], recorder=recorder, state_timeout=0
            )
            expected = (
                MacroPreflightError if blocked_by == "preflight" else MacroMismatch
            )
            with pytest.raises(expected):
                await player.play_step(step)
            assert recorder.step_index == 0
    assert counter.count == 0


@pytest.mark.anyio
async def test_replay_rejects_a_recorder_bound_to_a_different_device(tmp_path):
    async with fake_device() as device, fake_device() as other_device:
        recorder = ActionRecording(other_device, runs_dir=tmp_path)
        with pytest.raises(ValueError, match="recorder belongs to a different device"):
            MacroPlayer(device, recorder=recorder)
