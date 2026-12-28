import json

import pytest
from mobilerun_core import Secret

from mobilerun.core.extensions import Extension, tool
from mobilerun.core.runs import ActionRecording
from mobilerun.core.runs import recording as recording_module
from mobilerun.macro import build_macro
from mobilerun.macro.builder import load_macro
from tests.support.devices import fake_device


@pytest.mark.anyio
async def test_faulted_recorder_error_propagates_from_extension(tmp_path):
    class Example(Extension):
        @tool
        async def submit(self) -> None:
            pass

    extension = Example(name="example")
    async with ActionRecording(
        fake_device(), runs_dir=tmp_path, extensions=[extension]
    ) as rec:
        rec._faulted = True
        with pytest.raises(RuntimeError, match="Recording sink failed"):
            await extension.submit()


@pytest.mark.anyio
async def test_secret_argument_is_not_recorded_or_replayed(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(
        recording_module.logger,
        "handlers",
        [*recording_module.logger.handlers, caplog.handler],
    )
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    canary = "secret-argument-canary-219"

    class Example(Extension):
        @tool
        async def submit(self, value: Secret, label: str) -> None:
            assert value.reveal() == canary

    phone = fake_device()
    extension = Example(name="example")
    async with ActionRecording(phone, runs_dir=tmp_path, extensions=[extension]) as rec:
        await extension.submit(Secret(canary), "label-canary")
        await phone.tap(1, 2)

    path = rec.run_dir / "steps.jsonl"
    text = path.read_text()
    row, tap = map(json.loads, text.splitlines())
    assert canary not in text
    assert row["unserializable_args"] == ["value"]
    assert row["args"]["arguments"] is None
    assert "value" in caplog.text and "extension_call" in caplog.text
    assert canary not in caplog.text and "label-canary" not in caplog.text
    macro = build_macro(path, "secret-argument")
    assert [step.i for step in load_macro(macro)] == [tap["i"]]
    assert canary not in macro.read_text()


@pytest.mark.anyio
async def test_file_vault_screen_record_and_replay(tmp_path, monkeypatch):
    from io import BytesIO

    from PIL import Image

    from mobilerun.core.credentials.store import LocalCredentialStore
    from mobilerun.core.operator import Operator
    from mobilerun.core.runs import ScreenRecording
    from mobilerun.core.screen import ScreenProvider
    from mobilerun.macro import MacroPlayer
    from tests.support.devices import FakeDriver

    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0]["text"] = "held-canary"
    path = tmp_path / "private.yaml"
    path.write_text("login: held-canary")
    path.chmod(0o600)
    async with fake_device(driver=driver) as phone:
        handle = await LocalCredentialStore(path).credentials().get("/login")
        operator = Operator(tools=[handle])
        operator.preflight(phone)
        path.unlink()
        view = ScreenProvider(phone, resources=operator.resources, mask=True)
        snapshot = await view.observe(screenshot=True)
        assert "***" in snapshot.ui.formatted_text
        assert "held-canary" not in snapshot.ui.formatted_text
        async with ScreenRecording(
            phone,
            extensions=operator.extensions,
            resources=operator.resources,
            runs_dir=tmp_path,
            mask=True,
        ) as rec:
            await operator.tools()[0].invoke({"id": "/login", "field": "password"})
        steps = rec.run_dir / "steps.jsonl"
        assert (
            json.loads(steps.read_text())["args"]["name"]
            == "extensions.credential_type_field"
        )
        assert "***" in (rec.run_dir / "screens/1.before.json").read_text()
        for file in rec.run_dir.rglob("*.json*"):
            assert "held-canary" not in file.read_text()
        with Image.open(rec.run_dir / "screens/1.before.png") as pixels:
            assert pixels.getpixel((15, 25)) == (0, 0, 0)
        artifact = build_macro(steps, "vault-test")
        assert "held-canary" not in artifact.read_text()
        macro = load_macro(artifact)
        await MacroPlayer(
            phone, extensions=operator.extensions, resources=operator.resources
        ).replay_macro(macro)
    typed = [args[0] for verb, args, *_ in driver.calls if verb == "input_text"]
    assert typed == ["held-canary", "held-canary"]
