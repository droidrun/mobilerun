"""Isolation and offline safety contracts for the pytest harness."""

import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import platformdirs
import pytest
from mobilerun_core import ConnectProxyRef, DeviceInfo

from mobilerun.config.settings import get_settings
from tests.support import smoke_phone
from tests.support.paths import REPO_ROOT

TESTS = REPO_ROOT / "tests"
ROOT_CONFTEST = TESTS / "conftest.py"
NAME = "smoke run-123"


def test_user_paths_are_isolated(tmp_path):
    from mobilerun.clients.local.login_store import LoginStore
    from mobilerun.config.loader import ConfigLoader

    settings = get_settings()
    assert settings.MOBILERUN_CONFIG is None
    for path in (
        settings.MOBILERUN_USER_CONFIG_DIR,
        ConfigLoader.get_user_config_path(),
        LoginStore.from_settings().path,
    ):
        assert path.is_relative_to(tmp_path)


def test_real_env_snapshot_repr_and_failure_hide_values(request):
    conftest = request.config.pluginmanager.get_plugin(str(ROOT_CONFTEST))
    snapshot = conftest.RealEnv({"SAMPLE_API_KEY": "fake-credential-xyz"})
    assert "SAMPLE_API_KEY" in repr(snapshot)
    assert "fake-credential-xyz" not in repr(snapshot)
    assert "fake-credential-xyz" not in str(snapshot)
    with pytest.raises(AssertionError) as error:
        assert snapshot == {}
    assert "fake-credential-xyz" not in str(error.value)


def test_real_env_requires_smoke_marker_and_option(monkeypatch, tmp_path, request):
    conftest = request.config.pluginmanager.get_plugin(str(ROOT_CONFTEST))
    monkeypatch.setattr(
        conftest, "_real_secrets", conftest.RealEnv({"FAKE_API_KEY": "fake"})
    )
    for marked, enabled in [(False, False), (True, False), (False, True)]:
        request = NS(
            node=NS(
                get_closest_marker=lambda _, marked=marked: marked,
                path=tmp_path / "test_unit.py",
            ),
            config=NS(getoption=lambda _, enabled=enabled: enabled),
        )
        with pytest.raises((RuntimeError, pytest.skip.Exception)):
            conftest.real_env._fixture_function(monkeypatch, None, request)
        assert "FAKE_API_KEY" not in os.environ

    request.node.get_closest_marker = lambda _: True
    conftest.real_env._fixture_function(monkeypatch, None, request)
    assert os.environ["FAKE_API_KEY"] == "fake"
    monkeypatch.delenv("FAKE_API_KEY")
    request.node.get_closest_marker = lambda _: None
    request.node.path = Path(conftest.__file__).parent / "unit/smoke/test_example.py"
    conftest.real_env._fixture_function(monkeypatch, None, request)
    assert os.environ["FAKE_API_KEY"] == "fake"


def test_collection_and_fixture_remove_environment_overrides(tmp_path):
    names = [
        "ANDROID_SERIAL",
        "CODEX_HOME",
        "MOBILERUN_CONFIG",
        "MOBILERUN_SECRET_PASSWORD",
        "MOBILERUN_DEFAULT_DEVICE",
        "MOBILERUN_CLOUD_DEVICE_TYPE",
        "MOBILERUN_ANDROID_DEVICE_TYPE",
        "OPENAI_OAUTH_CREDENTIAL_PATH",
        "ANTHROPIC_OAUTH_CREDENTIAL_PATH",
        "GEMINI_OAUTH_CREDENTIAL_PATH",
        "GROK_OAUTH_CREDENTIAL_PATH",
        "SAMPLE_API_KEY",
        "SAMPLE_TOKEN",
        "SAMPLE_SECRET_KEY",
    ]
    env = os.environ.copy()
    env.update(dict.fromkeys(names, "fake"))
    script = """
import importlib.util, os, sys
from pathlib import Path
from types import SimpleNamespace
import pytest
spec = importlib.util.spec_from_file_location("isolator", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
names = sys.argv[3:]
assert all(name not in os.environ for name in names)
os.environ.update(dict.fromkeys(names, "fake"))
with pytest.MonkeyPatch.context() as patch:
    request = SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda _: None))
    module.isolate_user_configuration._fixture_function(Path(sys.argv[2]), patch, request)
    assert all(name not in os.environ for name in names)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(ROOT_CONFTEST),
            str(tmp_path),
            *names,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_mixed_collection_keeps_offline_environment_isolated(tmp_path):
    """Collect real nodes together, but never set up or run the smoke node."""
    ambient = tmp_path / "ambient"
    config = ambient / "config"
    config.mkdir(parents=True)
    script = """
import os, sys
from pathlib import Path
import pytest

ambient = Path(os.environ['HOME'])
reads = []

def record_reads(event, args):
    if event in {'open', 'os.listdir', 'os.scandir'} and isinstance(args[0], str):
        if Path(args[0]).absolute().is_relative_to(ambient):
            reads.append(args[0])

class Probe:
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items):
        offline, smoke = items
        assert offline.nodeid == sys.argv[1]
        assert smoke.nodeid == sys.argv[2]
        assert offline.get_closest_marker('smoke') is None
        assert {m.name for m in smoke.iter_markers() if m.name.startswith('smoke')} == {
            'smoke', 'smoke_cloud'
        }
        assert 'SAMPLE_API_KEY' not in os.environ
        assert not Path.home().is_relative_to(ambient)
        assert not Path(os.environ['MOBILERUN_USER_CONFIG_DIR']).is_relative_to(ambient)
        items[:] = [offline]

    def pytest_runtest_call(self, item):
        assert item.nodeid == sys.argv[1]
        with pytest.raises(RuntimeError, match='requires a smoke test'):
            item._request.getfixturevalue('real_env')
        assert 'SAMPLE_API_KEY' not in os.environ

sys.addaudithook(record_reads)
result = pytest.main(['-q', '-p', 'no:cacheprovider', *sys.argv[1:]], plugins=[Probe()])
assert not reads, reads
sys.exit(result)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "tests/unit/harness/test_isolation.py::test_user_paths_are_isolated",
            "tests/unit/smoke/test_webhook_cli.py::test_webhook_cli_lifecycle",
        ],
        cwd=REPO_ROOT,
        env={
            "HOME": str(ambient),
            "USERPROFILE": str(ambient),
            "MOBILERUN_USER_CONFIG_DIR": str(config),
            "SAMPLE_API_KEY": "fake-sentinel",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_smoke_restores_original_android_sdk_path(tmp_path):
    env = os.environ.copy()
    env["HOME"] = str(tmp_path / "real-home")
    env.pop("ANDROID_HOME", None)
    env.pop("ANDROID_SDK_ROOT", None)
    script = """
import importlib.util, os, sys
from pathlib import Path
import pytest

def load(path):
    spec = importlib.util.spec_from_file_location("isolator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
root = load(sys.argv[1])
smoke = load(sys.argv[2])
assert Path.home() != Path(sys.argv[3])
with pytest.MonkeyPatch.context() as patch:
    smoke.android_sdk_for_smoke._fixture_function(patch, root._real_android_sdk, None)
    assert os.environ["ANDROID_HOME"] == str(Path(sys.argv[3]) / "Library/Android/sdk")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(ROOT_CONFTEST),
            str(TESTS / "unit/smoke/conftest.py"),
            env["HOME"],
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_smoke_apk_defaults_to_user_cache_and_respects_override(monkeypatch, tmp_path):
    monkeypatch.delenv("MOBILERUN_SMOKE_APK", raising=False)
    expected = Path(platformdirs.user_cache_dir("droidrun")) / "smoke" / "counter.apk"
    assert expected.is_relative_to(tmp_path), "Expected the isolated pytest cache"
    assert get_settings().MOBILERUN_SMOKE_APK == str(expected)

    override = str(tmp_path / "custom.apk")
    monkeypatch.setenv("MOBILERUN_SMOKE_APK", override)
    assert get_settings().MOBILERUN_SMOKE_APK == override


PROXY = ConnectProxyRef(id="existing-proxy")


@pytest.fixture
def phone_run(monkeypatch):
    from unittest.mock import Mock

    from mobilerun_sdk.types.device_create_response import DeviceCreateResponse

    from tests.support.devices import inventory_rows

    inventory = {"borrowed": DeviceInfo("borrowed", "cloud", name=NAME, state="ready")}

    @asynccontextmanager
    async def lease(id):
        yield inventory[id]

    async def create(**kwargs):
        inventory["owned"] = DeviceInfo("owned", "cloud", name=NAME, state="ready")
        return DeviceCreateResponse.model_construct(id="owned")

    async def terminate(id):
        del inventory[id]

    async def listing():
        return list(inventory.values())

    run = NS(
        get=AsyncMock(side_effect=lambda id: lease(id)),
        inventory=AsyncMock(side_effect=listing),
        devices=NS(
            create=AsyncMock(side_effect=create),
            wait_ready=AsyncMock(
                return_value=DeviceInfo("owned", "cloud", state="ready")
            ),
            terminate=AsyncMock(side_effect=terminate),
        ),
    )
    run.with_options = Mock(return_value=run)
    monkeypatch.setattr(smoke_phone.CloudDevices, "list", inventory_rows(run.inventory))
    monkeypatch.setattr(smoke_phone.CloudDevices, "get", run.get)
    return run


@pytest.mark.anyio
async def test_smoke_phone_borrows_id_without_creating_or_cleaning_up(phone_run):
    async with smoke_phone.open_smoke_phone(phone_run, device_id="borrowed") as phone:
        assert phone.id == "borrowed"
    phone_run.get.assert_awaited_once_with("borrowed")
    phone_run.devices.terminate.assert_not_awaited()
    phone_run.devices.create.assert_not_awaited()
    phone_run.inventory.assert_not_awaited()


@pytest.mark.anyio
async def test_smoke_phone_checks_owned_id_after_body_failure(phone_run, monkeypatch):
    failure = RuntimeError("smoke body failed")
    with pytest.raises(RuntimeError) as caught:
        async with smoke_phone.open_smoke_phone(
            phone_run, name=NAME, proxy=PROXY
        ) as phone:
            assert phone.id == "owned"
            raise failure
    assert caught.value is failure
    phone_run.devices.create.assert_awaited_once()
    arguments = phone_run.devices.create.await_args.kwargs
    assert arguments["name"] == NAME
    assert arguments["proxy"] == {"connect": {"id": PROXY.id}}
    assert arguments["billing"] == "minute"
    phone_run.get.assert_awaited_once_with("owned")
    phone_run.devices.terminate.assert_awaited_once_with("owned")
    phone_run.inventory.assert_awaited_once()
    assert [item.id for item in await phone_run.inventory()] == ["borrowed"]


@pytest.mark.anyio
async def test_smoke_phone_reports_owned_id_still_in_inventory(phone_run, monkeypatch):
    monkeypatch.setattr(smoke_phone, "_VERIFY_TIMEOUT_S", 0.01)
    phone_run.inventory.side_effect = None
    phone_run.inventory.return_value = [DeviceInfo("owned", "cloud", state="ready")]
    with pytest.raises(AssertionError, match="owned"):
        async with smoke_phone.open_smoke_phone(phone_run, name=NAME, proxy=PROXY):
            pass


@pytest.mark.anyio
async def test_smoke_phone_reports_lease_cleanup_failure(phone_run):
    failure = RuntimeError("lease cleanup failed")

    phone_run.devices.terminate.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        async with smoke_phone.open_smoke_phone(phone_run, name=NAME, proxy=PROXY):
            pass
    assert caught.value is failure
    assert any("owned" in note for note in failure.__notes__)


@pytest.mark.anyio
async def test_smoke_phone_preserves_unknown_create_failure_without_scanning(phone_run):
    failure = TimeoutError("create response lost")
    failure.add_note("Cloud create outcome unknown; request key test-request")
    phone_run.devices.create.side_effect = failure
    with pytest.raises(TimeoutError) as caught:
        async with smoke_phone.open_smoke_phone(phone_run, name=NAME, proxy=PROXY):
            pytest.fail("must not yield without a confirmed lease")
    assert caught.value is failure
    assert failure.__notes__ == [
        "Cloud create outcome unknown; request key test-request"
    ]
    phone_run.devices.create.assert_awaited_once()
    phone_run.inventory.assert_not_awaited()


@pytest.mark.anyio
async def test_failed_readiness_terminates_only_new_phone(phone_run):
    phone_run.devices.wait_ready.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        async with smoke_phone.open_smoke_phone(phone_run, name=NAME, proxy=PROXY):
            pytest.fail("unready phone yielded")
    phone_run.get.assert_not_awaited()
    phone_run.devices.terminate.assert_awaited_once_with("owned")


def test_unit_network_guard_blocks_connections_and_dns(request):
    import socket

    if request.config.getoption("--smoke"):
        pytest.skip("network guard is disabled for smoke tests")
    with pytest.raises(RuntimeError, match="network"):
        with socket.socket() as sock:
            sock.connect(("127.0.0.1", 9))
    with pytest.raises(RuntimeError, match="network"):
        socket.getaddrinfo("example.invalid", 80)
    with pytest.raises(RuntimeError, match="network"):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"test", ("127.0.0.1", 9))
