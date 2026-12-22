"""Config migration, asset resolution, and environment-backed storage paths."""

import json
import os
import runpy
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner
from filelock import FileLock, Timeout
from pydantic import BaseModel

from mobilerun.cli.app import cli
from mobilerun.config.file import ConfigFile
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.migrations import CURRENT_VERSION
from mobilerun.config.settings import Settings, get_settings
from mobilerun.config.user_config import MobileConfig
from mobilerun.errors.config import OutdatedConfigError
from mobilerun.storage import path_resolver
from mobilerun.storage.path_resolver import PathResolver


def test_resolve_still_finds_bundled_assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    asset = PathResolver.resolve(
        "assets/prompts/state/normalized_state_note.md", must_exist=True
    )
    assert asset.is_file()


@pytest.mark.parametrize("version", range(1, 9))
def test_legacy_sections_survive_base_load_migration_and_save(
    tmp_path, monkeypatch, version
):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "config.yaml"
    unknown = {
        "agent": {
            "codeact": {"vision": True},
            "manager": {"system_prompt": "config/prompts/manager/system.jinja2"},
            "scripter": {"system_prompt": "config/prompts/scripter/system.jinja2"},
        },
        "llm_profiles": {"codeact": {"provider": "example", "model": "x"}},
        "tools": {"disabled_tools": None},
        "external_agents": {"mai_ui": {"enabled": False}, "autoglm": None},
        "telemetry": {"enabled": False, "future_setting": [0, False, "0"]},
        "tracing": {"enabled": True, "provider": "example"},
        "mcp": ["not interpreted"],
        "future_extension": {"payload": [None, False, "value"]},
    }
    unknown_logging = {
        "save_trajectory": "all",
        "trajectory_path": "old-runs",
        "rich_text": True,
        "trajectory_gifs": False,
        "future_format": {"options": []},
    }
    credentials = {"enabled": True, "file_path": "credentials.yaml"}
    path.write_text(
        yaml.safe_dump(
            {
                "_version": version,
                "device": {"serial": "original"},
                "credentials": credentials,
                "logging": {"debug": True, "level": "verbose", **unknown_logging},
                **unknown,
            }
        )
    )

    config = ConfigLoader.load(str(path))
    assert config.device.serial == "original"
    assert config.device.auto_setup is True
    assert config.credentials == credentials
    assert (config.logging.debug, config.logging.level) == (True, "verbose")
    assert not any(hasattr(config, key) for key in unknown)
    assert not any(hasattr(config.logging, key) for key in unknown_logging)
    assert "future_setting" not in repr(config)
    migrated = yaml.safe_load(path.read_text())
    assert migrated["_version"] == 8
    if version < 3:
        assert migrated["device"]["auto_setup"] is True
    else:
        assert "auto_setup" not in migrated["device"]
    for key, value in unknown.items():
        assert migrated[key] == value
    for key, value in unknown_logging.items():
        assert migrated["logging"][key] == value

    config.device.serial = "updated"
    config.logging.level = "debug"
    assert ConfigLoader.save(config) == path
    saved = yaml.safe_load(path.read_text())
    assert saved["_version"] == 8
    assert saved["device"]["serial"] == "updated"
    assert saved["credentials"] == credentials
    assert saved["logging"] == {"debug": True, "level": "debug", **unknown_logging}
    for key, value in unknown.items():
        assert saved[key] == value


def test_save_fresh_config_preserves_unknown_values_already_on_disk(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text(
        "_version: 8\nfuture: null\nlogging:\n  level: quiet\n  future: false\n"
    )

    ConfigLoader.save(MobileConfig())

    saved = yaml.safe_load(path.read_text())
    assert saved["future"] is None
    assert saved["logging"] == {"debug": False, "level": "normal", "future": False}


def test_save_stale_model_preserves_newer_unmodeled_values_on_disk(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("_version: 8\nfuture: old\nlogging: {future: old}\n")
    config = ConfigLoader.load(str(path))
    path.write_text("_version: 8\nfuture: new\nlogging: {future: new}\n")
    config.logging.level = "quiet"

    ConfigLoader.save(config)

    saved = yaml.safe_load(path.read_text())
    assert saved["future"] == "new"
    assert saved["logging"] == {"debug": False, "level": "quiet", "future": "new"}


def test_save_to_new_path_preserves_values_even_when_aliased_to_base_sections(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    source = tmp_path / "old.yaml"
    source.write_text(
        "_version: 2\n"
        "device: &device {serial: original}\n"
        "logging: &logging {debug: true, future: false}\n"
        "credentials: &credentials {enabled: true}\n"
        "other: {device: *device, logging: *logging, credentials: *credentials}\n"
    )

    config = ConfigLoader.load(str(source))
    config.logging.debug = False
    config.device.serial = "new"
    config.credentials["enabled"] = False
    saved_path = ConfigLoader.save(config)

    original_other = {
        "device": {"serial": "original"},
        "logging": {"debug": True, "future": False},
        "credentials": {"enabled": True},
    }
    assert yaml.safe_load(source.read_text())["other"] == original_other
    saved = yaml.safe_load(saved_path.read_text())
    assert saved["other"] == original_other
    assert saved["logging"] == {"debug": False, "level": "normal", "future": False}
    assert saved["device"]["serial"] == "new"
    assert saved["device"]["auto_setup"] is True
    assert saved["credentials"] == {"enabled": False}


def test_default_config_is_written_on_first_load(tmp_path, monkeypatch):
    directory = tmp_path / "settings"
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(directory))
    monkeypatch.setenv("MOBILERUN_CONFIG", " ")

    assert ConfigLoader.load() == MobileConfig()
    path = directory / "config.yaml"
    assert list(directory.iterdir()) == [path]
    assert yaml.safe_load(path.read_text())["_version"] == CURRENT_VERSION


def test_config_env_path_and_explicit_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    override = tmp_path / "override.yaml"
    explicit = tmp_path / "explicit.yaml"
    monkeypatch.setenv("MOBILERUN_CONFIG", str(override))
    for path, serial in [(override, "override"), (explicit, "explicit")]:
        path.write_text(f"_version: {CURRENT_VERSION}\ndevice:\n  serial: {serial}\n")

    assert ConfigLoader.load().device.serial == "override"
    assert ConfigLoader.load(str(explicit)).device.serial == "explicit"
    assert not (tmp_path / "config.yaml").exists()
    override.unlink()
    with pytest.raises(OutdatedConfigError):
        ConfigLoader.load()


class ExampleConfig(BaseModel):
    mode: str = "auto"


@pytest.fixture
def addon_config_file(tmp_path, monkeypatch):
    class AddonConfigFile(ConfigFile[ExampleConfig]):
        CONFIG_FILE = "agents.yaml"
        config_type = ExampleConfig

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> ExampleConfig:
            return ExampleConfig.model_validate(data)

        @classmethod
        def to_dict(cls, config: ExampleConfig) -> dict[str, Any]:
            data = config.model_dump(mode="json", exclude_defaults=True)
            ExampleConfig.model_validate(data)
            return data

    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("MOBILERUN_CONFIG", str(tmp_path / "missing.yaml"))
    return AddonConfigFile


def test_addon_config_file_loads_defaults_without_first_run_write(addon_config_file):
    path = addon_config_file.get_user_config_path()
    assert path.name == "agents.yaml"
    assert addon_config_file.load() == ExampleConfig()
    assert not path.parent.exists()


def test_addon_config_file_round_trips_in_default_user_directory(
    addon_config_file, tmp_path, monkeypatch
):
    monkeypatch.delenv("MOBILERUN_USER_CONFIG_DIR")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    assert addon_config_file.load().mode == "auto"
    path = addon_config_file.save(ExampleConfig(mode="manual"))

    assert path.is_relative_to(tmp_path)
    assert yaml.safe_load(path.read_text()) == {"mode": "manual"}
    assert addon_config_file.load().mode == "manual"


def test_addon_config_file_can_customize_yaml_and_saves_without_migration(
    addon_config_file,
):
    class StringLoader(yaml.SafeLoader):
        yaml_implicit_resolvers = {}

    class CustomFile(addon_config_file):
        @classmethod
        def parse_yaml(cls, text):
            return yaml.load(text, Loader=StringLoader)

    path = CustomFile.get_user_config_path()
    path.parent.mkdir()
    original = "# keep me\nmode: on\n"
    path.write_text(original)

    assert CustomFile.load() == ExampleConfig(mode="on")
    assert path.read_text() == original
    assert CustomFile.save(ExampleConfig(mode="off")) == path
    assert yaml.safe_load(path.read_text()) == {"mode": "off"}
    assert not list(path.parent.glob("agents.yaml.v*.bak"))


def test_config_update_locks_read_edit_and_write(addon_config_file, monkeypatch):
    path = addon_config_file.save(ExampleConfig(mode="on"))
    contender = FileLock(str(path) + ".lock", timeout=0)
    read_bytes = Path.read_bytes
    replace = os.replace

    def assert_locked():
        with pytest.raises(Timeout), contender:
            pytest.fail("update did not hold the file lock")

    def checked_read(file):
        if file == path.resolve():
            assert_locked()
        return read_bytes(file)

    def checked_replace(source, destination):
        if destination == path.resolve():
            assert_locked()
        return replace(source, destination)

    def edit(config):
        assert_locked()
        assert config.mode == "on"
        config.mode = "off"

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    monkeypatch.setattr(os, "replace", checked_replace)
    with addon_config_file.override(ExampleConfig(mode="override")):
        assert addon_config_file.update(edit) == path

    with contender:
        assert yaml.safe_load(path.read_text()) == {"mode": "off"}


def test_config_update_does_not_write_or_back_up_when_edit_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "config.yaml"
    original = "# keep me\ndevice:\n  serial: old\n"
    path.write_text(original)

    def reject(config):
        assert config.device.serial == "old"
        config.device.serial = "new"
        raise RuntimeError("cancel edit")

    with pytest.raises(RuntimeError, match="cancel edit"):
        ConfigLoader.update(reject)

    assert path.read_text() == original
    assert not list(tmp_path.glob("config.yaml.v*.bak"))

    assert (
        ConfigLoader.update(lambda config: setattr(config.device, "serial", "new"))
        == path
    )
    assert yaml.safe_load(path.read_text())["device"]["serial"] == "new"
    assert (tmp_path / "config.yaml.v1.bak").read_text() == original


def test_config_update_edits_env_file_preserving_unmodeled_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "defaults"))
    path = tmp_path / "custom.yaml"
    original = "device:\n  serial: old\nagent:\n  name: custom\n"
    path.write_text(original)
    monkeypatch.setenv("MOBILERUN_CONFIG", str(path))

    assert (
        ConfigLoader.update(lambda config: setattr(config.device, "serial", "new"))
        == path
    )
    assert (tmp_path / "custom.yaml.v1.bak").read_text() == original
    assert not (tmp_path / "defaults").exists()
    assert yaml.safe_load(path.read_text())["agent"] == {"name": "custom"}
    assert ConfigLoader.load().device.serial == "new"


def test_config_overrides_are_scoped_per_subclass(
    addon_config_file, tmp_path, monkeypatch
):
    monkeypatch.delenv("MOBILERUN_CONFIG")
    path = tmp_path / "explicit.yaml"
    path.write_text("mode: explicit\n")
    base = MobileConfig()
    addon = ExampleConfig(mode="outer")

    class ChildFile(addon_config_file):
        pass

    with ConfigLoader.override(base), addon_config_file.override(addon):
        assert ConfigLoader.load() is base
        assert addon_config_file.load() is addon
        assert ChildFile.load().mode == "auto"
        assert addon_config_file.load(str(path)).mode == "explicit"
        with addon_config_file.override(ExampleConfig(mode="inner")):
            assert addon_config_file.load().mode == "inner"
        assert addon_config_file.load() is addon

    assert addon_config_file.load().mode == "auto"
    assert ConfigLoader.load() is not base


def test_unversioned_config_migrates_and_preserves_original(tmp_path):
    path = tmp_path / "config.yaml"
    original = "# old config\ndevice:\n  serial: my-device\nagent:\n  codeact:\n    vision: true\n"
    path.write_text(original)

    config = ConfigLoader.load(str(path))

    assert config.device.serial == "my-device"
    data = yaml.safe_load(path.read_text())
    assert data["_version"] == CURRENT_VERSION
    assert data["agent"] == {"codeact": {"vision": True}}
    assert data["device"]["auto_setup"] is True
    backup = tmp_path / "config.yaml.v1.bak"
    assert backup.read_text() == original
    if os.name != "nt":
        assert backup.stat().st_mode & 0o777 == 0o600


def test_current_config_is_not_rewritten_or_backed_up(tmp_path):
    path = tmp_path / "config.yaml"
    original = (
        f"# keep formatting\n_version: {CURRENT_VERSION}\ndevice:\n  serial: current\n"
    )
    path.write_text(original)
    assert ConfigLoader.load(str(path)).device.serial == "current"
    assert path.read_text() == original
    assert not list(tmp_path.glob("config.yaml.v*.bak"))


def test_existing_backup_is_not_overwritten(tmp_path):
    path = tmp_path / "config.yaml"
    original = "device:\n  serial: new\n"
    path.write_text(original)
    backup = tmp_path / "config.yaml.v1.bak"
    backup.write_text("previous backup")

    with pytest.raises(FileExistsError):
        ConfigLoader.load(str(path))

    assert path.read_text() == original
    assert backup.read_text() == "previous backup"


@pytest.mark.parametrize(
    "content", ["", "[broken", "- not a mapping", "_version: nope"]
)
def test_invalid_config_raises_outdated_error_without_rewriting(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content)
    with pytest.raises(OutdatedConfigError):
        ConfigLoader.load(str(path))
    assert path.read_text() == content


def test_backup_symlink_stops_migration(tmp_path):
    path = tmp_path / "config.yaml"
    original = "_version: 7\ndevice:\n  serial: keep-me\n"
    path.write_text(original)
    backup = tmp_path / "config.yaml.v7.bak"
    backup.symlink_to(path)
    with pytest.raises(FileExistsError, match="regular file"):
        ConfigLoader.load(str(path))
    assert backup.is_symlink()
    assert path.read_text() == original


def test_partial_dump_preserves_config_and_retry(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    original = "_version: 7\ndevice:\n  serial: keep-me\n"
    path.write_text(original)
    initial_entries = set(tmp_path.iterdir())

    def fail_after_header(data, stream, **kwargs):
        stream.write("_version: 8\n")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(yaml, "dump", fail_after_header)
        with pytest.raises(OSError, match="disk full"):
            ConfigLoader.load(str(path))

    backup = path.with_suffix(".yaml.v7.bak")
    assert path.read_text() == backup.read_text() == original
    assert set(tmp_path.iterdir()) == initial_entries | {backup}
    assert ConfigLoader.load(str(path)).device.serial == "keep-me"
    assert yaml.safe_load(path.read_text())["_version"] == 8
    assert backup.read_text() == original
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("content", ["_version: 8\n", "_version: 8\ndevice:\n"])
def test_minimal_current_config_loads_defaults(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content)
    assert ConfigLoader.load(str(path)).device.device_id == "auto"
    assert path.read_text() == content


def test_migrate_and_save_symlinked_config(tmp_path, monkeypatch):
    target = tmp_path / "dotfiles" / "mobile.yaml"
    target.parent.mkdir()
    original = "_version: 7\ndevice:\n  serial: keep-me\n"
    target.write_text(original)
    link = tmp_path / "config.yaml"
    link.symlink_to(target)
    config = ConfigLoader.load(str(link))
    assert link.is_symlink()
    assert yaml.safe_load(target.read_text())["_version"] == 8
    assert target.with_suffix(".yaml.v7.bak").read_text() == original
    monkeypatch.setattr(ConfigLoader, "get_user_config_path", lambda: link)
    config.device.serial = "changed"
    ConfigLoader.save(config)
    assert link.is_symlink()
    assert yaml.safe_load(target.read_text())["device"]["serial"] == "changed"


def test_standalone_resolver_reads_package_asset(tmp_path, monkeypatch):
    # Load the resolver alone, with no registration from config.migrations.
    resolver = runpy.run_path(path_resolver.__file__)["PathResolver"]
    monkeypatch.setattr(resolver, "get_project_root", lambda: tmp_path)
    bundled = tmp_path / "assets/prompts/test.jinja2"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("bundled")
    assert resolver.resolve("assets/prompts/test.jinja2", must_exist=True) == bundled


@pytest.mark.parametrize(
    "group,variable,name",
    [
        ("credentials", "MOBILERUN_CREDENTIALS_FILE", "credentials.yaml"),
    ],
)
def test_empty_override_uses_default(monkeypatch, tmp_path, group, variable, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv(variable, "")
    result = CliRunner().invoke(cli, [group, "path", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "path": str(tmp_path / "config" / name),
        "exists": False,
        "source": "default",
    }


def test_credentials_path_existing_directory_and_symlink(monkeypatch, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("MOBILERUN_CREDENTIALS_FILE", str(link))
    result = CliRunner().invoke(cli, ["credentials", "path", "--json"])
    assert json.loads(result.output) == {
        "path": str(link),
        "exists": True,
        "source": "env",
    }


@pytest.mark.parametrize(
    "group,variable",
    [
        ("credentials", "MOBILERUN_CREDENTIALS_FILE"),
    ],
)
def test_path_source_from_dotenv(monkeypatch, tmp_path, group, variable):

    monkeypatch.delenv(variable, raising=False)
    env_file = tmp_path / "settings.env"
    env_file.write_text(f"{variable}={tmp_path / 'custom'}\n")
    model = Settings
    monkeypatch.setitem(model.model_config, "env_file", str(env_file))
    result = CliRunner().invoke(cli, [group, "path", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["source"] == "env"


def test_local_path_overrides_and_existence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOBILERUN_CREDENTIALS_FILE", "creds.yaml")
    (tmp_path / "creds.yaml").touch()
    runner = CliRunner()
    for group, path in [
        ("credentials", tmp_path / "creds.yaml"),
    ]:
        result = runner.invoke(cli, [group, "path", "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == {
            "path": str(path),
            "exists": True,
            "source": "env",
        }
        assert runner.invoke(cli, [group, "path"]).output.strip() == f"{path} (exists)"


def test_credentials_default_json(monkeypatch, tmp_path):
    monkeypatch.delenv("MOBILERUN_CREDENTIALS_FILE", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    result = CliRunner().invoke(cli, ["credentials", "path", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "path": str(tmp_path / "credentials.yaml"),
        "exists": False,
        "source": "default",
    }


def test_local_credentials_path_defaults_to_user_config_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("MOBILERUN_CREDENTIALS_FILE", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    assert get_settings().local_credentials_path == tmp_path / "credentials.yaml"


def test_local_credentials_path_expands_home_override(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CREDENTIALS_FILE", "~/custom-credentials.yaml")
    assert (
        get_settings().local_credentials_path == Path.home() / "custom-credentials.yaml"
    )


def test_local_credentials_path_expands_default_directory(monkeypatch):
    monkeypatch.delenv("MOBILERUN_CREDENTIALS_FILE", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", "~/custom-config")
    assert (
        get_settings().local_credentials_path
        == Path.home() / "custom-config/credentials.yaml"
    )
