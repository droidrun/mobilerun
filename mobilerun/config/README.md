# config/

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/config/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/config/README.md)

Runtime settings, user configuration loading, migrations, and secrets access.

**What belongs here / what doesn't:** Put shared configuration and migrations here, not feature implementations or CLI logic.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `file.py` | Generic typed YAML persistence and migration lifecycle |
| `loader.py` | Shared `config.yaml` loading and migrations |
| [migrations/](migrations/README.md) | Versioned configuration migrations |
| `settings.py` | Runtime settings |
| `user_config.py` | Shared user configuration models |

## Quick example

```python
from mobilerun.config.settings import get_settings

timeout = get_settings().MOBILERUN_CLOUD_API_TIMEOUT
print(timeout)
```

Set `MOBILERUN_CLOUD_API_TIMEOUT` in the environment before the call to
override the default. Each `get_settings()` call reads a fresh snapshot.
`ConfigLoader.load()` resolves an explicit path, a scoped override, a nonblank
`MOBILERUN_CONFIG` path, the user config, then defaults. A configured but missing
explicit or environment path is an error. With no user `config.yaml`, the loader
writes defaults. It can also migrate an existing file and write a backup. See
[migrations](migrations/README.md).

`config.yaml` models `device`, `logging.debug`, `logging.level`, and
`credentials`, with `_version` tracking the file schema. The base neither
interprets nor validates other top-level keys or other `logging` entries. It
carries their parsed YAML values through migrations, updates, and saves;
formatting and comments are not preserved on rewrite. An explicit save keeps
unmodeled values from both the loaded snapshot and the destination, preferring
the destination's values for those keys. Use `update()` to lock edits.
The `mobilerun-agents` add-on owns its own settings file and legacy import.

### Saved CLI device

`device.serial` stores the default target: an Android serial, a cloud phone ID,
or a URL. An explicit CLI target takes precedence. For a saved URL, `device.platform`
helps select Android or iOS Portal; `device.control_backend: visual-remote`
selects the visual backend and `device.device_id` supplies its ID (default `auto`).

For Android ADB, `device.use_tcp` defaults to `false`, `device.portal_mode`
defaults to `auto` (`required` and `disabled` are also accepted), and
`device.auto_setup` defaults to `true`. Auto-setup only runs for commands that
allow it and when Portal is not disabled. For Portal HTTP, the CLI passes
`MOBILERUN_DEVICE_TOKEN` or the saved `device.auth_token` for the matching platform
to core, in that order. Android Portal HTTP requires a token.
Save a default with `mobilerun device set-default DEVICE`.

**Depends on / used by:** Uses configuration libraries and shared utilities; used across the framework.

## Subclass for your own file

Use `ConfigFile[Model]` for a separate YAML file under
`get_settings().MOBILERUN_USER_CONFIG_DIR`. Specify `CONFIG_FILE` and a no-argument
`config_type`, then implement the two class methods `from_dict(data)` and
`to_dict(config)`. The loader does not depend on a particular model library.

```python
from typing import Any

from pydantic import BaseModel

from mobilerun.config.file import ConfigFile


class AgentSettings(BaseModel):
    mode: str = "auto"


class AgentConfigFile(ConfigFile[AgentSettings]):
    CONFIG_FILE = "agents.yaml"
    config_type = AgentSettings

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentSettings:
        return AgentSettings.model_validate(data)

    @classmethod
    def to_dict(cls, config: AgentSettings) -> dict[str, Any]:
        data = config.model_dump(mode="json", exclude_defaults=True)
        AgentSettings.model_validate(data)
        return data
```

By default, `load()` returns an in-memory default model if the file is missing,
ignores `MOBILERUN_CONFIG`, and neither validates nor adds a `_version` field.
Set `WRITE_DEFAULTS = True` to write on first load or `USE_ENV_PATH = True` to
honour `MOBILERUN_CONFIG` during loads. For migrations, set `CONFIG_VERSION` and
implement `migrate_dict(data)` to return the upgraded mapping with its new
`_version`. Unversioned files start at version 1. A successful upgrade backs
up the original as `<file>.v<old_version>.bak` before replacing it. Override
`parse_yaml(text)` only if the file needs custom YAML parsing.

| Class method | Purpose |
| --- | --- |
| `get_user_config_dir() -> Path` / `get_user_config_path() -> Path` | Locate the user directory or the subclass's file. |
| `load(config_path: str \| None = None) -> Model` | Load and validate the selected YAML file or return defaults. |
| `save(config: Model) -> Path` | Atomically replace the user file. Generic files use `<file>.lock`; `ConfigLoader.save()` keeps its existing unlocked behavior. |
| `update(edit: Callable[[Model], None]) -> Path` | Hold `<file>.lock` across reading, editing in place, and saving. Uses the user path regardless of overrides. A raised edit leaves the YAML untouched. Use this for concurrent read-modify-write callers. |
| `override(config: Model)` | Context manager: within this context, `load()` returns the supplied model for this subclass only. Explicit paths bypass it; it does not change disk writes. |

## Settings overview

`MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS` is the number-activation wait
budget (600 seconds by default; must be positive). Number readiness is
`numbers.retrieve(...).data.state == "active"`, not device readiness or SMS
arrival. Debug logging on `mobilerun.core.phone_number.cloud` shows progress.

All shared settings are read afresh by `get_settings()`. Field names equal their
case-sensitive environment names.
`MOBILERUN_LOG_LEVEL` accepts `quiet`, `normal`, `verbose`, or `debug`; the
default is `normal` unless saved configuration or a CLI option changes it.

For cloud API URLs, an explicit `base_url` (or `--base-url` on commands that
offer it) takes precedence over `MOBILERUN_CLOUD_BASE_URL`. When that setting is
unset or empty, the default is `https://api.mobilerun.ai/v1`. The old
`MOBILERUN_BASE_URL` and `MOBILERUN_API_BASE_URL` names were CLI option aliases;
they do not configure shared authenticated clients.

| Section | Environment variables |
| --- | --- |
| Paths | `MOBILERUN_USER_CONFIG_DIR`, `MOBILERUN_CONFIG`, `MOBILERUN_CREDENTIALS_FILE`, `MOBILERUN_MACRO_DIRECTORY` (macro list; defaults to `<MOBILERUN_USER_CONFIG_DIR>/macros`), `MOBILERUN_LOG_LEVEL` |
| Telemetry | `DO_NOT_TRACK` (default `false`; set to `1` to disable [telemetry](../telemetry/README.md)). |
| Telemetry destination | `MOBILERUN_POSTHOG_HOST` (default `https://eu.i.posthog.com`), `MOBILERUN_POSTHOG_PROJECT_API_KEY` (public project key). |
| Telemetry timing | `MOBILERUN_TELEMETRY_EXIT_TIMEOUT` and `MOBILERUN_TELEMETRY_REQUEST_TIMEOUT` (default `2.0` seconds), `MOBILERUN_TELEMETRY_FLUSH_INTERVAL` (default `0.5` seconds). |
| Run recording | `MOBILERUN_RUNS_DIR` (unset or empty: `<MOBILERUN_USER_CONFIG_DIR>/runs`, resolved by `get_settings().runs_dir`), `MOBILERUN_RUN_SETTLE_SECONDS` (default `0.25`, full capture only) |
| Cloud | `MOBILERUN_CLOUD_PROXY_COUNTRY` (default `us`), `MOBILERUN_CLOUD_PROXY_SMART_IP`, `MOBILERUN_CLOUD_BASE_URL`, `MOBILERUN_CLOUD_API_TIMEOUT`, `MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS`, `MOBILERUN_CLOUD_TASK_TIMEOUT_SECONDS` (default `1800`), `MOBILERUN_CLOUD_TASK_POLL_INTERVAL_SECONDS` |
| Cloud webhooks | `MOBILERUN_WEBHOOK_PAGE_SIZE` (default `100`, from `1` to `100`), `MOBILERUN_WEBHOOK_PING_TIMEOUT` (default `15` seconds, greater than `0` and at most `60`) |
| Account login (OAuth device flow) | `MOBILERUN_AUTH_URL`, `MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT`, `MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL`, `MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP` |
| Screen presentation | `MOBILERUN_MODEL_SCREENSHOT_MAX_SIDE`, `MOBILERUN_SCREEN_CONCISE_MIN_ELEMENT_SIZE`, `MOBILERUN_SCREEN_DETAILED_MIN_VISIBILITY` |

Macro replay defaults to a one-second delay between actions; set
`MOBILERUN_MACRO_DELAY` to change it. See [macro settings](../macro/README.md).
The framework emits no telemetry events on its own; callers and the optional
agent add-on can emit events. See [telemetry](../telemetry/README.md).

Choose `ActionRecording` for actions only or `ScreenRecording` for actions with
UI state and screenshots, raw by default. Set `mask=True` and pass
`extensions=[vault]` to replace password and held credential values in UI tree
text, descriptions and hints with `***` and black out those regions in screenshots.
See [masking limits](../core/credentials/README.md#limits).

`MOBILERUN_AGENTS` overrides the agent registry as a JSON object. Each agent has `skills` and `mcp` user/project path pairs and can supply an `mcp_format` override. Hints can use `{server_name}`. Set an unsupported integration to `null`. MCP-specific environment settings are documented in [mcp/](../mcp/README.md).

Additional non-prefixed settings: `ANDROID_HOME` and `ANDROID_SDK_ROOT` select
Android SDK installations. `MOBILERUN_SMOKE_APK` selects the demo APK.
Phoenix tracing settings are owned by the optional `mobilerun-agents` package.

## Secrets

These case-sensitive environment variables are read on demand:

- `MOBILERUN_API_KEY` — Cloud API credential, read as Pydantic `SecretStr` in settings. Takes precedence over a saved login.
- `MOBILERUN_DEVICE_TOKEN` — Portal HTTP authentication token override.

Provider and tracing credentials live in `AgentSecrets` under
the `mobilerun-agents` package, not in the base configuration package.

`get_settings().local_credentials_path` resolves `MOBILERUN_CREDENTIALS_FILE`
or `<MOBILERUN_USER_CONFIG_DIR>/credentials.yaml`, expanding `~` in either path.
