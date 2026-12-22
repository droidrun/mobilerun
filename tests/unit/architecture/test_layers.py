"""Package layout, import boundaries and optional-feature isolation contracts."""

import ast
import re
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

from tests.feature_packages import FEATURES
from tests.support.paths import REPO_ROOT

ROOT = REPO_ROOT / "mobilerun"
LOCAL = ROOT / "clients" / "local"


SHARED = (
    "errors",
    "models",
    "utils",
    "cli",
    "config",
    "logs",
    "telemetry",
    "core",
    "clients",
)

RETIRED_PATHS = (
    "cli/common",
    "cli/comms",
    "cli/operator",
    "core/credentials/base",
    "core/credentials/cloud",
    "core/devices",
    "core/extensions",
    "core/mailbox",
    "core/operator",
    "core/phone_number",
    "core/proxy",
    "core/resources",
    "core/runs",
    "core/state",
    "core/webhooks",
    "core/workspace",
    "clients/cloud/transport/presigned_transfer",
    "errors/operator_plugins",
    "errors/operators",
    "logs/actions",
    "macro",
    "interfaces",
    "models/proxy",
    "models/recording",
    "models/results",
    "models/tool_call",
    "utils/recording",
    *(
        f"clients/cloud/resources/{name}"
        for name in ("identity", "mailboxes", "numbers", "proxies", "secrets", "tasks")
    ),
)


def test_removed_paths_are_absent():
    # Ignore stale __pycache__ files and documentation-only directories.
    violations = []
    for name in RETIRED_PATHS:
        for suffix in (".py", ".pyi"):
            module = (ROOT / name).with_suffix(suffix)
            violations.extend(
                path.relative_to(ROOT)
                for path in (module, *(ROOT / name).rglob("*" + suffix))
                if path.is_file()
            )
    assert not violations, "Retired modules: " + ", ".join(map(str, violations))


def test_no_retired_api_references():
    retired = re.compile(
        r"(?<![\w.])(?:mobilerun\.macro|(?:mobilerun\.)?core\.runs|mobilerun\.core\.proxy)(?!\w)"
        r"|(?<![\w.])mobilerun[.](?:cli[.]operator|core[.](?:operator|resources)|operators|interfaces)(?!\w)"
        r"|\bLocalHttpProxy\b"
    )
    violations = []
    for path in (*ROOT.rglob("*.py"), *(ROOT.parent / "tests").rglob("*.py")):
        if path == Path(__file__):
            continue  # This guard's fixtures name the retired paths on purpose.
        tree = ast.parse(path.read_text(), filename=str(path))
        aliases = _import_aliases(tree)
        references = [
            (line, f"{module}.{member}" if member else module)
            for line, module, member in _import_references(path, tree)
        ]
        for node in ast.walk(tree):
            if isinstance(node, (ast.Attribute, ast.Name)):
                references.append((node.lineno, _qualified_name(node, aliases)))
            elif isinstance(node, ast.ClassDef):
                references.append((node.lineno, node.name))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                references.append((node.lineno, node.value))
        label = path.relative_to(ROOT.parent)
        violations.extend(
            f"{label}:{line}: {target}"
            for line, target in sorted(set(references))
            if retired.search(target)
        )
    config = ROOT.parent / "pyproject.toml"
    if config.is_file():
        violations.extend(
            f"pyproject.toml:{line}: {text.strip()}"
            for line, text in enumerate(config.read_text().splitlines(), 1)
            if retired.search(text)
        )
    assert not violations, "Retired API references:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "snippet",
    [
        "import mobilerun.macro as macro",
        "from ..core import runs",
        "import mobilerun as framework; framework.core.runs",
        'entry_point = "mobilerun.macro.cli:group"',
        "import mobilerun.core.proxy",
        "class LocalHttpProxy: pass",
    ],
)
def test_retired_reference_guard_rejects_snippets(tmp_path, monkeypatch, snippet):
    monkeypatch.setitem(globals(), "ROOT", tmp_path / "mobilerun")
    path = tmp_path / "mobilerun" / "cli" / "example.py"
    path.parent.mkdir(parents=True)
    path.write_text(snippet)
    with pytest.raises(AssertionError, match=r"cli/example\.py:1"):
        test_no_retired_api_references()


def test_cloud_handles_are_opened_through_namespaces():
    handles = {
        "AsyncCloudDevice",
        "AsyncDevice",
        "CloudConnectProxy",
        "CloudCredentials",
        "CloudDeviceHandle",
        "CloudMailbox",
        "CloudPhoneNumber",
        "CloudSocks5Proxy",
    }
    violations = []
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        aliases = _import_aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = _qualified_name(node.func, aliases)
            parts = target.split(".")
            if parts[0] != "mobilerun_core" and parts[0] not in handles:
                continue
            if parts[-2:] == ["AsyncDevice", "from_driver"]:
                continue
            if handles.intersection(parts[-2:]):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {target}")
    assert not violations, "Use run.* to open core handles:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "snippet",
    [
        "from mobilerun_core.resources.mailbox import CloudMailbox; CloudMailbox()",
        "from mobilerun_core.resources.phone_number import CloudPhoneNumber as Number; Number.create()",
        "import mobilerun_core as core; core.AsyncCloudDevice._from_driver()",
        "from mobilerun_core.resources import proxy; proxy.CloudConnectProxy()",
        "from mobilerun_core.resources.credentials import CloudCredentials; CloudCredentials()",
    ],
)
def test_cloud_handle_guard_rejects_direct_calls(tmp_path, monkeypatch, snippet):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    (tmp_path / "example.py").write_text(snippet)
    with pytest.raises(AssertionError, match=r"example\.py:1"):
        test_cloud_handles_are_opened_through_namespaces()


def test_cloud_handle_guard_allows_namespaces_local_resources_and_values(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    (tmp_path / "example.py").write_text("""
from mobilerun_core import AsyncDevice as Device, HttpProxy
from mobilerun.core import DictCredentials
from mobilerun_core.resources.mailbox import CloudMailbox
device = Device.from_driver(driver)
setting = HttpProxy('localhost', 8080)
credentials = DictCredentials({})
mailbox: CloudMailbox = run.mailboxes.connect('example')
mailbox.release()
""")
    test_cloud_handles_are_opened_through_namespaces()


def _import_aliases(tree: ast.Module) -> dict[str, str]:
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _qualified_name(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{_qualified_name(node.value, aliases)}.{node.attr}"
    return ""


@pytest.mark.parametrize(
    "snippet",
    [
        "from mobilerun_agents import AgentOperator",
        'import_module("mobilerun_agents.cli")',
    ],
)
def test_shared_agent_guard_rejects_imports(tmp_path, monkeypatch, snippet):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    path = tmp_path / "core" / "example.py"
    path.parent.mkdir()
    path.write_text(snippet)
    with pytest.raises(AssertionError, match=r"core/example\.py:1"):
        test_base_contains_no_agent_module_references()


def test_base_contains_no_agent_module_references():
    violations = []
    for path in ROOT.rglob("*.py"):
        source = path.read_text()
        if any(
            name in source
            for name in ("mobilerun.agents", "mobilerun_agents", "mobilerun-agents[")
        ):
            violations.append(path.relative_to(ROOT).as_posix())
        for line, target in _references(path):
            if target.startswith(("mobilerun.agents", "mobilerun_agents")):
                violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


def test_shared_layers_do_not_contain_or_import_features():
    violations = []
    for folder in SHARED:
        for path in (ROOT / folder).rglob("*.py"):
            if set(path.relative_to(ROOT / folder).with_suffix("").parts) & set(
                FEATURES
            ):
                violations.append(str(path))
            for line, target in _references(path):
                if target.startswith("mobilerun.") and target.split(".")[1] in FEATURES:
                    violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


def test_framework_imports_use_only_public_core_apis():
    from importlib import import_module

    forbidden = {
        "adbutils",
        "mobilerun_core_local",
        "mobilerun.core.devices",
        "mobilerun.core.state",
    }
    public = {
        module: set(import_module(module).__all__)
        for module in (
            "mobilerun_core",
            "mobilerun_core.errors",
            "mobilerun_core.local",
            "mobilerun_core.resources",
            "mobilerun_core.resources.credentials",
            "mobilerun_core.resources.mailbox",
            "mobilerun_core.resources.phone_number",
            "mobilerun_core.resources.proxy",
            "mobilerun_core.workspace",
        )
    }
    public.update(
        {
            "mobilerun_core.config": {
                "DEFAULT_CLOUD_READY_TIMEOUT_S",
                "DEFAULT_WEBHOOK_EVENT",
            },
            "mobilerun_core.config.settings": {"Settings", "get_settings"},
            "mobilerun_core.errors.resources": {"ResourceBindError", "ResourceClosed"},
            "mobilerun_core.models.apps": {"UploadedApp"},
            "mobilerun_core.models.credentials": {"CredentialEntry"},
            "mobilerun_core.models.files": {"WorkspaceFile"},
            "mobilerun_core.models.mailbox": {"MailboxMessage", "MailboxProduct"},
            "mobilerun_core.models.phone_number": {"NumberBillingPreference"},
            "mobilerun_core.models.proxy": {"ProxyProductType"},
            "mobilerun_core.models.sms": {"SmsMessage"},
            "mobilerun_core.models.webhooks": {
                "WebhookEndpoint",
                "WebhookRegistration",
            },
            "mobilerun_core.models.workspace_info": {"WorkspaceInfo"},
        }
    )
    for module in public:
        package, _, name = module.rpartition(".")
        if package in public:
            public[package].add(name)
    violations = []
    for folder in (ROOT, REPO_ROOT / "tests"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for line, module, member in _import_references(path, tree):
                target = f"{module}.{member}" if member else module
                if any(target == p or target.startswith(p + ".") for p in forbidden):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{line}: {target}")
                elif target.startswith("mobilerun_core.") and not (
                    (module in public and (member is None or member in public[module]))
                ):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{line}: {target}")
    assert not violations, "Non-public core imports:\n" + "\n".join(violations)


def test_sdk_imports_stay_at_cloud_boundaries():
    checkout = {"mobilerun_sdk.APIError", "mobilerun_sdk.APIConnectionError"}
    violations = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        restricted = relative in {
            "clients/cloud/billing/checkout.py",
            "clients/cloud/transport/device_flow.py",
        }
        if not restricted and (
            path.is_relative_to(ROOT / "clients" / "cloud")
            or path
            in {
                ROOT / "cli" / "base" / "errors.py",
                ROOT / "cli" / "auth" / "login.py",
                ROOT / "cli" / "utils" / "connection" / "discovery.py",
                ROOT / "cli" / "phone_number.py",
                ROOT / "cli" / "webhook.py",
            }
        ):
            continue
        for line, module, member in _import_references(
            path, ast.parse(path.read_text())
        ):
            target = f"{module}.{member}" if member else module
            if target == "mobilerun_sdk" or target.startswith("mobilerun_sdk."):
                if (
                    relative == "clients/cloud/billing/checkout.py"
                    and target in checkout
                ):
                    continue
                if (
                    relative == "cli/devices/cloud/create.py"
                    and target == "mobilerun_sdk.types.DeviceCreateParams"
                ):
                    continue
                violations.append(f"{relative}:{line}: {target}")
    assert not violations, violations


def test_sdk_boundary_rejects_type_only_imports_in_local_provider(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    path = tmp_path / "core" / "credentials" / "env.py"
    path.parent.mkdir(parents=True)
    declaration = "from mobilerun_sdk.types.numbers import MessageSendResponse"
    path.write_text(
        f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    {declaration}\n"
    )
    with pytest.raises(AssertionError, match=r"core/credentials/env\.py"):
        test_sdk_imports_stay_at_cloud_boundaries()


def test_local_resources_do_not_import_or_accept_billing():
    violations = []
    for path in (ROOT / "core").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for line, module, member in _import_references(path, tree):
            target = f"{module}.{member}" if member else module
            if target == "mobilerun.checkout" or target.startswith(
                ("mobilerun.clients.cloud.billing", "mobilerun.models.checkout")
            ):
                violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.arg == "billing":
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: billing parameter"
                )
    assert not violations, violations


@pytest.mark.parametrize(
    ("folders", "forbidden", "bare_root"),
    [
        pytest.param(("clients", "utils"), ("mobilerun.core",), False, id="no-core"),
        pytest.param(("clients",), (), True, id="clients-no-root"),
        pytest.param(
            ("clients", "core", "config", "utils"),
            ("click", "mobilerun.cli"),
            False,
            id="no-cli",
        ),
    ],
)
def test_shared_import_direction(folders, forbidden, bare_root):
    violations = []
    for folder in folders:
        for path in (ROOT / folder).rglob("*.py"):
            references = _actual_imports(path) if bare_root else _references(path)
            for line, target in references:
                if (bare_root and target == "mobilerun") or any(
                    target == prefix or target.startswith(prefix + ".")
                    for prefix in forbidden
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


def test_utils_import_only_utils_from_mobilerun():
    """Standalone utilities must not depend on domain packages."""
    typed_boundaries = {
        "utils/validation/resources.py": ("mobilerun.errors.base", "InvalidParameter"),
        "utils/validation/allocation.py": ("mobilerun.errors.base", "InvalidParameter"),
        "utils/checkout/presentation.py": ("mobilerun.errors.base", "InvalidParameter"),
    }
    violations = []
    for path in (ROOT / "utils").rglob("*.py"):
        boundary = typed_boundaries.get(path.relative_to(ROOT).as_posix())
        for line, target in _references(path):
            if target == "mobilerun.models" or target.startswith("mobilerun.models."):
                continue  # Shared value types live in models, including for utils.
            if boundary and target in {
                *boundary,
                *(f"{boundary[0]}.{name}" for name in boundary[1:]),
            }:
                continue  # Keep one shared type or error at the typed boundary.
            if target.startswith("mobilerun.") and not (
                target == "mobilerun.utils" or target.startswith("mobilerun.utils.")
            ):
                violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


def test_image_sizing_accepts_an_explicit_limit():
    from mobilerun.utils.images import fit_dimensions_to_max_side

    assert fit_dimensions_to_max_side(3000, 1500, 1000) == (1000, 500)


def _references(path):
    tree = ast.parse(path.read_text())
    yield from _actual_imports(path, tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Covers import_module/__import__ and configured entry-point targets.
            yield node.lineno, node.value


def _import_references(
    path: Path, tree: ast.Module
) -> Iterator[tuple[int, str, str | None]]:
    package = (
        ".".join(path.relative_to(REPO_ROOT).parent.parts)
        if path.is_relative_to(REPO_ROOT)
        else (
            ".".join(("mobilerun", *path.relative_to(ROOT).parent.parts))
            if path.is_relative_to(ROOT)
            else "mobilerun"
        )
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            for alias in node.names:
                yield node.lineno, module, alias.name
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            arg = node.args[0]
            if (
                name in {"import_module", "find_spec", "__import__"}
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
            ):
                yield node.lineno, arg.value, None


def _actual_imports(path, tree=None):
    if tree is None:
        tree = ast.parse(path.read_text(), filename=str(path))
    from_modules = set()
    for line, module, member in _import_references(path, tree):
        if not member:
            yield line, module
        else:
            if (line, module) not in from_modules:
                from_modules.add((line, module))
                yield line, module
            yield line, f"{module}.{member}"


def test_independent_features_do_not_import_each_other_or_agents():
    violations = []
    for feature in FEATURES:
        forbidden = (set(FEATURES) | {"agents"}) - {feature}
        for path in (ROOT / feature).rglob("*.py"):
            for line, target in _references(path):
                if "mobilerun_agents" in target or any(
                    "mobilerun." + other in target for other in forbidden
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


_SHARED_CLI_MODULES = (
    "mobilerun.cli.base",
    "mobilerun.cli.devices.base",
    "mobilerun.cli.utils.approval",
    "mobilerun.cli.utils.connection.default",
    "mobilerun.cli.utils.connection.device",
    "mobilerun.cli.utils.connection.discovery",
    "mobilerun.cli.utils.targets",
)


def _is_shared_cli_import(target: str) -> bool:
    return any(
        target == module or target.startswith(module + ".")
        for module in _SHARED_CLI_MODULES
    )


def test_features_only_import_shared_cli_base():
    for feature in FEATURES:
        for path in (ROOT / feature).rglob("*.py"):
            for line, target in _references(path):
                if target == "mobilerun.cli" or target.startswith("mobilerun.cli."):
                    assert _is_shared_cli_import(target), f"{path}:{line}: {target}"


def test_models_import_only_standard_library_third_party_and_errors():
    for path in (ROOT / "models").rglob("*.py"):
        for line, target in _references(path):
            if target.startswith("mobilerun."):
                assert target.startswith(
                    ("mobilerun.models", "mobilerun.errors")
                ), f"{path}:{line}: {target}"


def test_resource_folder_contracts():
    assert not (ROOT / "testing").exists(), "Test support must not ship in mobilerun"
    support = REPO_ROOT / "tests" / "support"
    for name in ("__init__", "devices"):
        assert (support / f"{name}.py").is_file()
    for name in (
        "credentials/dict.py",
        "credentials/env.py",
        "credentials/file.py",
        "screen/masker.py",
    ):
        assert (ROOT / "core" / name).is_file(), name
    assert not any((ROOT / "core" / "comms").glob("*.py"))


def test_local_client_layout_and_import_boundaries():
    assert (LOCAL / "login_store.py").is_file()
    for path in LOCAL.glob("*.py"):
        tree = ast.parse(path.read_text())
        assert sum(isinstance(node, ast.ClassDef) for node in tree.body) <= 1, path
        for line, target in _actual_imports(path, tree):
            assert not target.startswith("mobilerun.clients.cloud"), f"{path}:{line}"


# Selected initializers expose lazy public names without importing optional dependencies.
INITIALIZER_EXCEPTIONS = {
    "__init__.py": {"__all__", "_EAGER_EXPORTS"},
    "core/__init__.py": {"__all__", "_EXPORTS"},
}


def test_initializers_only_export_names():
    violations = []
    for path in sorted(ROOT.rglob("__init__.py")):
        # CLI subgroup packages intentionally define their Click group at the
        # package entry point; command implementations live in sibling modules.
        if path.parent.relative_to(ROOT).as_posix() in {
            f"cli/devices/{name}"
            for name in (
                "app",
                "file",
                "input",
                "screen",
                "settings",
                "action",
                "cloud",
                "settings/location",
                "settings/language",
                "settings/timezone",
                "input/clipboard",
            )
        }:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        relative = path.relative_to(ROOT).as_posix()
        for index, node in enumerate(tree.body):
            if (
                relative in INITIALIZER_EXCEPTIONS
                and isinstance(node, ast.FunctionDef)
                and node.name in {"__getattr__", "__dir__"}
            ):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
                and not node.orelse
                and all(
                    isinstance(item, (ast.Import, ast.ImportFrom)) for item in node.body
                )
            ):
                # Type-only exports keep optional dependencies lazy at runtime.
                continue
            if (
                index == 0
                and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                target = node.targets[0].id
                if target in INITIALIZER_EXCEPTIONS.get(relative, ()):
                    continue
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    value = None
                if (
                    target == "__all__"
                    and isinstance(value, (list, tuple))
                    and all(isinstance(name, str) for name in value)
                ):
                    continue
                if (
                    target.startswith("_")
                    and target != "__all__"
                    and isinstance(value, dict)
                    and all(
                        isinstance(name, str)
                        and isinstance(entry, tuple)
                        and len(entry) == 2
                        and all(isinstance(part, str) for part in entry)
                        for name, entry in value.items()
                    )
                ):
                    continue
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                allowed_calls = {"getattr", "import_module", "AttributeError"}
                statements = (
                    ast.FunctionDef,
                    ast.If,
                    ast.Assign,
                    ast.Return,
                    ast.Raise,
                    ast.ImportFrom,
                )
                if (
                    all(
                        isinstance(stmt, statements)
                        for stmt in ast.walk(node)
                        if isinstance(stmt, ast.stmt)
                    )
                    and all(
                        isinstance(assignment.value, ast.Subscript)
                        for assignment in ast.walk(node)
                        if isinstance(assignment, ast.Assign)
                    )
                    and all(
                        isinstance(call.func, ast.Name)
                        and call.func.id in allowed_calls
                        for call in ast.walk(node)
                        if isinstance(call, ast.Call)
                    )
                ):
                    continue
            violations.append(
                f"{path.relative_to(ROOT.parent)}:{node.lineno}: {type(node).__name__}"
            )
    assert not violations, "Non-export code in package initializers:\n" + "\n".join(
        violations
    )


def test_every_package_has_readme():
    missing = [
        str(path.parent.relative_to(ROOT))
        for path in ROOT.rglob("__init__.py")
        if "assets" not in path.parts and not (path.parent / "README.md").is_file()
    ]
    assert not missing, missing
