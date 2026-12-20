# Coding agent guide

Mobilerun is a Python framework for controlling local and cloud mobile devices.
It provides a CLI, deterministic macros and coding-agent skills. LLM agent
execution is provided by the separate `mobilerun-agents` add-on.

## Agent skills

For the framework design and usage guide, see
[`skills/mobilerun-framework/SKILL.md`](skills/mobilerun-framework/SKILL.md).
Agent skills live in the `skills/` submodule (`droidrun/skills`).

## Repository map

See [mobilerun/README.md](mobilerun/README.md) for the detailed package map,
examples, and dependency diagram.

- `mobilerun/core/`: operators, extensions, screen views, recording and account resources.
- `mobilerun-core` (separate package): native device actions, observation, lifecycle and action hooks.
- `mobilerun/core/webhooks/`: organization webhook endpoints; commands in `mobilerun/cli/webhook.py`.
- LLM-backed agent execution is in the separate `mobilerun-agents` package (not yet publicly published).
- `mobilerun/clients/`: account service adapters and shared client helpers.
- `mobilerun/models/`, `config/`, `errors/`, `logs/`, `utils/`: shared types and support.
- `mobilerun/cli/`: command groups and shared CLI helpers.
- `mobilerun/macro/`, `mcp/`, `skills/`: independent framework features.
- `mobilerun-agents` (separate package): agent execution, integrations and agent commands.
- `tests/unit/`: unit tests and opt-in real-world smoke tests.
- `skills/`: git submodule; `hatch_build.py` bundles its files in the wheel.

Shared core must not import agents or feature packages. The
[architecture tests](tests/unit/architecture/test_layers.py) enforce the public
`mobilerun_core` import boundary in production code and tests. They reject
imports from the retired framework device and state packages. See those tests
for the CLI entry point and fake-driver exceptions.

## Where code goes

**Could someone delete this folder and still use the rest of Mobilerun?**
If yes, it belongs in an optional feature (`mcp/`, `macro/`, `skills/`);
if not, put it in `core/` or a shared package.
For example, `macro/` is removable; `core/webhooks/` is not, because the
webhook CLI uses it. In `mobilerun/`, `core/` holds domain
contracts that use a device, plus account resources. A service's contract lives
in its own core package's `base.py`, not in a separate interfaces package.
Native phone behavior lives in `mobilerun-core`. Account resources live in their
own core folders or on `Workspace`. See the [topic map](mobilerun/core/README.md#topic-map).

Features keep their own CLI, errors, models, settings, and utilities in their
folders. Shared packages (including `cli/`) do not import features. Features do
not import each other or the agent add-on. Core can use clients; clients do not
import core or the root package. Register feature CLI groups via
`mobilerun.cli` entry points in `pyproject.toml`.

Core subpackages (`core/credentials/`, `core/screen/`, `core/webhooks/`, …)
are part of core, not features: they never get their own `settings.py`,
`utils.py`, `errors.py` or `models.py`. Their tunables go in
`config/settings.py`, helpers in `utils/<topic>/`, errors in `errors/`, models in
`models/`. Domain constants that callers need (e.g. a default event type) are
exported from the subpackage's `__init__.py`; backend limits stay private in
the module that uses them. Feature packages (`macro/`, `mcp/`, `skills/`,
`addons/`) may own a `settings.py`.

| New code | Location |
| --- | --- |
| Native device operation | `mobilerun-core` repository |
| Operator or prompt screen view | `mobilerun/core/operator/` or `mobilerun/core/screen/` |
| Action or screen recording | `mobilerun/core/runs/` |
| Macro error | `mobilerun/macro/errors.py` |
| Core tunable (e.g. webhook page size) | `mobilerun/config/settings.py` |
| Framework core helper (e.g. verification-code extraction) | `mobilerun/utils/` |
| Framework cloud account adapter | `mobilerun/clients/cloud/resources/` |
| Proxy CLI command | `mobilerun/cli/proxy.py` |
| Webhook CLI command | `mobilerun/cli/webhook.py` |
| Skills CLI | `mobilerun/skills/cli/` |

## Setup

Use Python 3.11–3.13. From the repository root:

```bash
git submodule update --init
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

The equivalent uv-based setup is `uv venv` followed by
`uv pip install -e '.[dev]'`. Activate the environment before using the commands
below, or invoke tools directly from `.venv/bin/`.

## Tests and checks

```bash
# Fast unit suite; smoke tests are skipped unless explicitly opted in.
pytest tests/unit

# One test file or one test.
pytest tests/unit/addons/test_plugins.py
pytest tests/unit/architecture/test_layers.py::test_shared_packages_do_not_import_features

# Ruff lint; Black formatting and the CI formatting check.
ruff check .
black .
black --check --diff --verbose .

# Type checking; mypy is configured in pyproject.toml.
mypy mobilerun
```

Black 26.10.1 and `mypy mobilerun` run in CI. Modules listed under
`[[tool.mypy.overrides]]` in `pyproject.toml` are exempt until fixed; remove a
module from that list when it is clean and never add one. Ruff is a separate
local check. Pyright is not configured or installed by the project's development
dependencies; if available, `pyright mobilerun` is an additional check, not the
documented CI gate.

Smoke tests are opt-in and can use real devices, cloud resources and LLM tokens.
**Ask the user before running any paid smoke test, cloud operation or LLM call.**
Review [smoke setup, costs and cleanup](tests/unit/smoke/README.md) first.
Webhook smoke tests use `webhook.site` and delete the webhook endpoints they create.

```bash
# After approval: read-only checks can list cloud devices when a key is present.
pytest --smoke tests/unit/smoke/test_00_requirements.py -s

# Only after approval and reviewing prerequisites and cleanup:
pytest --smoke tests/unit/smoke
```

Before submitting, follow [CONTRIBUTING.md](CONTRIBUTING.md): docstrings,
security checks (`bandit -r mobilerun`, `safety scan`) and external docs updates.

## Code rules

- Each folder contains one kind of file. Split distinct roles into subfolders
  such as `cli/`, `clients/`, or `helpers/`. Put shared utilities in `utils/<topic>/`.
  Feature packages stay self-contained.
- Keep one behavior class per file. Related value types may share a file.
  Do not put module-level functions beside classes except private helpers used
  only by that file's base class. Use a classmethod for an instance builder.
- Use one interface per concept. Call it directly: no pass-through wrappers or
  one-caller hops. Keep config/settings modules declarative.
- Give Mobilerun-owned packages a compatible range: a lower bound at the tested
  version and an upper bound below the next major (or next minor for 0.x).
  Exact versions live in `uv.lock` and CI. Give third-party dependencies a lower
  bound only, without an exact pin or upper bound.
- Put framework core tunables in `mobilerun/config/settings.py` and feature
  tunables in the feature's `settings.py`.
- Ship each feature or fix with unit tests using fakes, without devices or cost.
- Do not add speculative functions: add code used by a caller or public API.
- Import `Devices`, `Mailboxes`, `PhoneNumbers`, `Proxies`, `Tasks`, `Credentials`
  and their singular handle types from `mobilerun_core`. Use `async with` for
  owned collections. Pass `client=` to borrow an existing client. Import client,
  request, response and error types from `mobilerun_core.domains.cloud`.
  Only Core imports the SDK in production. Tests may use SDK wire fixtures.
- Use type hints and explicit contracts. For device access, import only public
  `mobilerun_core` APIs, not its driver packages or `adbutils`. Open handles with
  `LocalDevices.get` or `Devices.get`. Use `DriverDevice.from_driver()` for caller-owned drivers or
  fakes. Check `device.supports(verb)` where needed. Use native errors from
  `mobilerun_core.errors`, or `UnsupportedOperation` from `mobilerun_core`.
- Pass devices to operators per call and extensions to the operator constructor.
  Do not attach an operator or an extension registry to a device.
- In device action flows, use `await device.wait(seconds)` rather than
  `asyncio.sleep`: recording captures device waits for macro replay. The screen
  recorder's settle timer is host-only; an action hook must not call another
  action on the same device.
- Use `async with` for core handles or `aclose()` when managing them manually.
  Close framework resources through their own APIs. Release resources created
  in this run, not resources supplied by ID; preserve ownership on reuse.
- Omit secrets from diagnostic output. Pass credentials to screen providers and
  recordings for masking; see the credential README for its limits. Cloud tasks
  use vault references from `CloudCredentials`, not local credential values.
- CLI commands should prompt for missing values when interactive, confirm paid
  or destructive actions, and support `--yes` and non-interactive operation.
  Use the decorators in `mobilerun.cli.devices.base.device` so device commands
  use core's approval gate. Do not approve unrelated operations.
  Proxy replacement requires `--force` or interactive confirmation.
- No compatibility layer: use the current public API and CLI command paths; agent code comes from the `mobilerun-agents` add-on.

## Documentation

- Give each package folder a `README.md`: purpose, quick example, files table and
  links to related documentation.
- Update the package README when changing a public API. Mark examples that can
  create paid resources or consume LLM tokens.

## Safety

- Never run paid operations, create cloud resources or make LLM calls without
  the user's approval. Check cleanup before running approved smoke tests.
- Never commit secrets. Cloud authentication can use `MOBILERUN_API_KEY` in the
  environment; never print its value.
