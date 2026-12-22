"""Package layout, import boundaries and optional-feature isolation contracts."""

import ast
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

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

LEGACY_CLASSES = {
    "credentials": {
        "base": "CredentialProvider",
        "cloud": "CloudCredentials",
        "dict": "DictCredentials",
        "env": "EnvCredentials",
        "file": "FileCredentials",
    },
    "mailbox": {"base": "Mailbox", "cloud": "CloudMailbox"},
    "phone_number": {"base": "PhoneNumber", "cloud": "CloudPhoneNumber"},
    "proxy": {
        "base": "Proxy",
        "cloud_fixed": "CloudFixedProxy",
        "cloud_rotating": "CloudRotatingProxy",
        "cloud_socks5": "CloudSocks5Proxy",
    },
}

CONTRACT_PACKAGES = (*LEGACY_CLASSES, "operator", "webhooks")


def test_no_interfaces_package():
    assert not (ROOT / "interfaces").exists()
    assert not (ROOT / "interfaces.py").exists()
    violations = []
    for folder in (ROOT, REPO_ROOT / "tests"):
        for path in folder.rglob("*.py"):
            tree = ast.parse(path.read_text(), filename=str(path))
            for line, module, member in _import_references(path, tree):
                target = f"{module}.{member}" if member else module
                if target == "mobilerun.interfaces" or target.startswith(
                    "mobilerun.interfaces."
                ):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{line}: {target}")
    assert not violations, violations


def test_base_contains_no_agent_module_references():
    allowed = {Path("utils/paths.py"), Path("core/operator/base.py")}
    violations = []
    for path in ROOT.rglob("*.py"):
        source = path.read_text()
        if "mobilerun.agents" in source or (
            path.relative_to(ROOT) not in allowed and "mobilerun_agents" in source
        ):
            violations.append(str(path))
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                package = ".".join(("mobilerun", *path.relative_to(ROOT).parent.parts))
                module = node.module or ""
                if node.level:
                    module = resolve_name("." * node.level + module, package)
                if module == "mobilerun" and any(
                    a.name == "agents" for a in node.names
                ):
                    violations.append(f"{path}:{node.lineno}")
    assert not violations, violations


@pytest.mark.parametrize("feature", FEATURES)
def test_feature_is_removable(feature):
    script = """
import importlib.abc, sys
from importlib import metadata
feature = sys.argv[1]
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mobilerun." + feature or fullname.startswith("mobilerun." + feature + "."):
            raise ImportError("blocked feature " + fullname)
sys.meta_path.insert(0, Block())
original = metadata.entry_points
def filtered(*args, **kwargs):
    return [entry for entry in original(*args, **kwargs) if not (entry.group == "mobilerun.cli" and entry.module.split(".")[0:2] == ["mobilerun", feature]) ]
metadata.entry_points = filtered
import mobilerun
import mobilerun.core
from mobilerun.cli.app import cli
from click.testing import CliRunner
result = CliRunner().invoke(cli, ["--help"])
assert result.exit_code == 0, (result.output, result.exception)
assert feature not in [line.strip().split()[0] for line in result.output.splitlines() if line.startswith("  ") and line.strip()]
"""
    result = subprocess.run(
        [sys.executable, "-c", script, feature], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_shared_layers_do_not_contain_or_import_features():
    violations = []
    for folder in SHARED:
        for path in (ROOT / folder).rglob("*.py"):
            if any(
                part in FEATURES
                for part in path.relative_to(ROOT / folder).with_suffix("").parts
            ):
                violations.append(str(path))
            package = ".".join(("mobilerun", *path.relative_to(ROOT).parent.parts))
            for node in ast.walk(ast.parse(path.read_text())):
                targets = []
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        module = resolve_name("." * node.level + module, package)
                    targets = [
                        module,
                        *(module + "." + alias.name for alias in node.names),
                    ]
                elif (
                    isinstance(node, ast.Call)
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    func = node.func
                    if (
                        isinstance(func, ast.Name)
                        and func.id in {"import_module", "__import__", "find_spec"}
                    ) or (
                        isinstance(func, ast.Attribute)
                        and func.attr in {"import_module", "find_spec"}
                    ):
                        targets = [node.args[0].value]
                for target in targets:
                    if any(
                        target == "mobilerun." + feature
                        or target.startswith("mobilerun." + feature + ".")
                        for feature in FEATURES
                    ):
                        violations.append(f"{path}:{node.lineno}: {target}")
    assert not violations, violations


def test_device_imports_use_only_public_core_apis():
    import mobilerun_core
    import mobilerun_core.domains.cloud
    import mobilerun_core.errors
    import mobilerun_core.testing

    forbidden = {
        "adbutils",
        "mobilerun_core_local",
        "mobilerun.core.devices",
        "mobilerun.core.state",
    }
    public = {
        "mobilerun_core": {*mobilerun_core.__all__, "config", "errors"},
        "mobilerun_core.domains": set(mobilerun_core.domains.__all__),
        "mobilerun_core.domains.cloud": set(mobilerun_core.domains.cloud.__all__),
        "mobilerun_core.testing": set(mobilerun_core.testing.__all__),
        "mobilerun_core.errors": set(mobilerun_core.errors.__all__),
    }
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
    assert not violations, "Non-public device imports:\n" + "\n".join(violations)


def test_demo_imports_reject_retired_core_collections(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), "ROOT", tmp_path / "mobilerun")
    demo = tmp_path / "tests" / "demos" / "mailbox_demo.py"
    demo.parent.mkdir(parents=True)
    demo.write_text("from mobilerun_core.domains import CloudMailboxes")
    with pytest.raises(AssertionError, match="mobilerun_core.domains.CloudMailboxes"):
        test_device_imports_use_only_public_core_apis()


def test_framework_uses_core_collections():
    violations = []
    demos = REPO_ROOT / "tests" / "demos"
    for path in sorted([*ROOT.rglob("*.py"), *demos.glob("*_demo.py")]):
        tree = ast.parse(path.read_text(), filename=str(path))
        for line, module, member in _import_references(path, tree):
            target = f"{module}.{member}" if member else module
            bypasses_collection = target in {
                "mobilerun_core.domains.CloudDevices",
                "mobilerun_core.domains.get_credential",
                "mobilerun_core.domains.list_credentials",
            }
            if module.partition(".")[0] == "mobilerun_sdk" or bypasses_collection:
                violations.append(f"{path.relative_to(REPO_ROOT)}:{line}: {target}")
    assert not violations, violations


def test_framework_has_no_direct_sdk_dependency():
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    project = metadata["project"]
    groups = [
        project["dependencies"],
        *project.get("optional-dependencies", {}).values(),
        *metadata.get("dependency-groups", {}).values(),
        metadata.get("build-system", {}).get("requires", []),
        metadata.get("tool", {}).get("uv", {}).get("dev-dependencies", []),
    ]
    for group in groups:
        for entry in group:
            if isinstance(entry, str):
                assert (
                    canonicalize_name(Requirement(entry).name) != "mobilerun-sdk"
                ), entry


def test_framework_never_imports_mobilerun_functions():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        for line, target in _references(path):
            if target == "mobilerun_functions" or target.startswith(
                "mobilerun_functions."
            ):
                violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


def test_functions_is_a_separate_device_extra() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = pyproject["project"]["dependencies"]
    extras = pyproject["project"]["optional-dependencies"]
    dev = pyproject["dependency-groups"]["dev"]
    for requirement in [*dependencies, *extras["dev"], *dev]:
        assert not requirement.startswith("mobilerun-functions")
    assert extras["functions"] == ["mobilerun-functions[device]>=0.3.0,<0.4"]
    assert "mobilerun-core[local]>=3.0.0,<4" in dependencies


@pytest.mark.parametrize(
    "source",
    [
        "from mobilerun_core.domains import CloudDevices",
        "from mobilerun_core.domains import list_credentials",
        "from mobilerun_core.domains import get_credential",
        "import mobilerun_sdk",
        "from mobilerun_sdk.types import TaskRunParams",
        "if TYPE_CHECKING:\n    from mobilerun_sdk import APIError",
        'importlib.import_module("mobilerun_sdk.sdk")',
        '__import__("mobilerun_sdk")',
    ],
)
@pytest.mark.parametrize(
    "target", ["mobilerun/consumer.py", "tests/demos/intro_demo.py"]
)
def test_sdk_boundary_rejects_imports(tmp_path, monkeypatch, source, target):
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), "ROOT", tmp_path / "mobilerun")
    path = tmp_path / target
    path.parent.mkdir(parents=True)
    path.write_text(source)
    with pytest.raises(AssertionError, match=target):
        test_framework_uses_core_collections()


def test_contract_bases_do_not_import_or_accept_billing():
    violations = []
    paths = [ROOT / "core" / name / "base.py" for name in CONTRACT_PACKAGES]
    paths.extend(ROOT / "core" / name / "legacy" / "base.py" for name in LEGACY_CLASSES)
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for line, module, member in _import_references(path, tree):
            if module == "mobilerun.models" and member in {"Billing", "billing"}:
                violations.append(f"{path.relative_to(ROOT)}:{line}: {module}")
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.arg == "billing":
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: billing parameter"
                )
    assert not violations, violations


def test_clients_and_utils_do_not_import_core():
    for folder in ("clients", "utils"):
        for path in (ROOT / folder).rglob("*.py"):
            for line, target in _references(path):
                assert not target.startswith("mobilerun.core"), f"{path}:{line}"


def test_clients_do_not_import_root_package():
    for path in (ROOT / "clients").rglob("*.py"):
        for line, target in _agent_import_references(path):
            assert target != "mobilerun", f"{path}:{line}"


def test_root_import_scanner_detects_both_import_forms(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text("import mobilerun\nfrom mobilerun import __version__\n")
    assert [target for _, target in _agent_import_references(path)].count(
        "mobilerun"
    ) == 2


def test_utils_import_only_utils_from_mobilerun():
    """Standalone utilities must not depend on domain packages."""
    typed_boundaries = {
        "utils/recording/policy.py": ("mobilerun.models.recording", "Actor"),
        "utils/screen/fingerprint.py": ("mobilerun.models.recording", "Fingerprint"),
        "utils/tools/dispatch.py": (
            "mobilerun.models.tool_call",
            "ToolCall",
            "ToolCallInfo",
            "ToolEvent",
        ),
        "utils/webhooks/urls.py": ("mobilerun.errors.base", "InvalidParameter"),
        "utils/validation/resources.py": ("mobilerun.errors.base", "InvalidParameter"),
        "utils/checkout/presentation.py": (
            "mobilerun.models.checkout",
            "Checkout",
            "CheckoutCallback",
        ),
    }
    violations = []
    for path in (ROOT / "utils").rglob("*.py"):
        boundary = typed_boundaries.get(path.relative_to(ROOT).as_posix())
        for line, target in _references(path):
            if path == ROOT / "utils" / "cloud" / "errors.py" and target in {
                "mobilerun.errors.cloud",
                "mobilerun.errors.cloud.CloudAPIError",
                "mobilerun.errors.cloud.PaymentRequired",
            }:
                continue  # Preserve public cloud error types at this boundary.
            if path == ROOT / "utils" / "cloud" / "products.py" and target in {
                "mobilerun.models.proxy",
                "mobilerun.models.proxy.ProxyProduct",
                "mobilerun.models.proxy.ProxyProductType",
            }:
                continue  # Product mapping emits public, credential-free rows.
            if path.relative_to(ROOT).as_posix() in {
                "utils/checkout/presentation.py",
                "utils/validation/allocation.py",
            } and target in {
                "mobilerun.errors.base",
                "mobilerun.errors.base.InvalidParameter",
            }:
                continue  # Validation exposes the shared input error.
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
    package = ".".join(("mobilerun", *path.relative_to(ROOT).parent.parts))
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            yield node.lineno, module
            for alias in node.names:
                yield node.lineno, module + "." + alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Covers import_module/__import__ and configured entry-point targets.
            yield node.lineno, node.value


def _import_references(
    path: Path, tree: ast.Module, *, attributes: bool = False
) -> Iterator[tuple[int, str, str | None]]:
    package = (
        ".".join(path.relative_to(REPO_ROOT).parent.parts)
        if path.is_relative_to(REPO_ROOT)
        else "mobilerun"
    )
    bindings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if attributes:
                    root = alias.name.split(".")[0]
                    bindings[alias.asname or root] = (
                        alias.name if alias.asname else root
                    )
                yield node.lineno, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            for alias in node.names:
                if attributes:
                    bindings[alias.asname or alias.name] = f"{module}.{alias.name}"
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
                target = arg.value
                if attributes and target.startswith("."):
                    target = resolve_name(target, package)
                yield node.lineno, target, None
    if attributes:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                root, _, suffix = ast.unparse(node).partition(".")
                if root in bindings:
                    yield node.lineno, bindings[root], suffix


def _agent_import_references(path):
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
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "update"
                and isinstance(func.value, ast.Name)
                and func.value.id in {"LEGACY_MODULES", "_LEGACY_EXPORTS"}
            ):
                for value in ast.walk(node.args[0]):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        yield value.lineno, value.value
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in {"LEGACY_MODULES", "_LEGACY_EXPORTS"}
            for target in node.targets
        ):
            for value in ast.walk(node.value):
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    yield value.lineno, value.value


def test_agent_boundary_scanner_distinguishes_imports_from_strings(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text("""
message = "mobilerun_agents"
import mobilerun_agents.agent.operator
from mobilerun_agents import MobilerunAgent
import_module("mobilerun_agents.cli")
find_spec("mobilerun_agents")
__import__("mobilerun_agents.agent.tools")
LEGACY_MODULES = {"old": "mobilerun_agents.config"}
LEGACY_MODULES.update({"other": "mobilerun_agents.macro_agent"})
""")
    targets = [target for _, target in _agent_import_references(path)]
    assert targets.count("mobilerun_agents") == 2
    assert "mobilerun_agents.agent.operator" in targets
    assert "mobilerun_agents.cli" in targets
    assert "mobilerun_agents.agent.tools" in targets
    assert "mobilerun_agents.config" in targets
    assert "mobilerun_agents.macro_agent" in targets


def test_base_does_not_import_agents():
    violations = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        for line, target in _agent_import_references(path):
            if (
                relative == Path("utils/paths.py")
                and target == "mobilerun_agents"
                and path.read_text().splitlines()[line - 1].strip()
                == 'spec = find_spec("mobilerun_agents")'
            ):
                continue  # Read-only legacy asset lookup, not an import.
            if target.startswith(("mobilerun.agents", "mobilerun_agents")):
                violations.append(f"{relative}:{line}")
    assert not violations, violations


def test_shared_packages_do_not_import_features():
    violations = []
    for folder in (
        "core",
        "clients",
        "config",
        "utils",
        "errors",
        "logs",
        "telemetry",
        "models",
        "cli",
    ):
        for path in (ROOT / folder).rglob("*.py"):
            for line, target in _agent_import_references(path):
                if any(
                    target == f"mobilerun.{name}"
                    or target.startswith(f"mobilerun.{name}.")
                    for name in FEATURES
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{line}: {target}")
    assert not violations, violations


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
    "mobilerun.cli.devices.utils.approval",
    "mobilerun.cli.devices.utils.connection.default",
    "mobilerun.cli.devices.utils.connection.device",
    "mobilerun.cli.devices.utils.connection.discovery",
    "mobilerun.cli.devices.utils.targets",
)


def _is_shared_cli_import(target: str) -> bool:
    return any(
        target == module or target.startswith(module + ".")
        for module in _SHARED_CLI_MODULES
    )


def test_macro_dependencies_are_shared_or_internal():
    allowed = {
        "models",
        "macro",
        "core",
        "clients",
        "config",
        "utils",
        "logs",
        "errors",
        "version",
    }
    for path in (ROOT / "macro").rglob("*.py"):
        for line, target in _references(path):
            if target.startswith("mobilerun."):
                assert target.split(".")[1] in allowed or _is_shared_cli_import(
                    target
                ), f"{path}:{line}: {target}"


def test_features_only_import_shared_cli_base():
    for feature in FEATURES:
        for path in (ROOT / feature).rglob("*.py"):
            for line, target in _references(path):
                if target == "mobilerun.cli" or target.startswith("mobilerun.cli."):
                    assert _is_shared_cli_import(target), f"{path}:{line}: {target}"


@pytest.mark.parametrize("module", ["mobilerun", "mobilerun.macro"])
def test_import_is_agent_free(module):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, sys; importlib.import_module(sys.argv[1]); "
            "assert not any(m.startswith(('mobilerun.agents', 'mobilerun_agents')) for m in sys.modules)",
            module,
        ],
        check=True,
    )


def test_shared_packages_do_not_import_cli_or_click():
    for folder in ("clients", "core", "config", "utils"):
        for path in (ROOT / folder).rglob("*.py"):
            for _line, target in _references(path):
                assert not (
                    target == "click"
                    or target.startswith("click.")
                    or target == "mobilerun.cli"
                    or target.startswith("mobilerun.cli.")
                ), path


def test_root_cli_help_does_not_load_agents():
    script = """
from click.testing import CliRunner
from mobilerun.addons.plugins import discover
from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP
from mobilerun.cli.app import cli
import sys
result = CliRunner().invoke(cli, ["--help"])
assert result.exit_code == 0, result.output
names = {"account", "device", "doctor", "macro", "skills"}
if ("agent" in discover(CLI_ENTRY_POINT_GROUP)):
    names.add("agent")
rows = [line.strip().split(maxsplit=1) for line in result.output.splitlines()
        if line.startswith("  ") and line.strip().split()[0] in names | {"agent"}]
assert {row[0] for row in rows} == names, rows
assert all(len(row) == 2 and row[1] for row in rows), rows
assert not any(m.startswith(("mobilerun.agents", "mobilerun_agents")) for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_macro_help_and_agent_dry_run_do_not_load_agents(tmp_path):
    from tests.support.macro import write_macro

    macro = write_macro(tmp_path)
    script = """
import sys
from click.testing import CliRunner
from mobilerun.cli.app import cli
runner = CliRunner()
for args in (["macro", "--help"], ["macro", "replay", "--help"],
             ["macro", "replay", sys.argv[1], "--on-mismatch", "agent", "--dry-run"]):
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert not any(name.startswith(("mobilerun.agents", "mobilerun_agents")) for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(macro)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["devices", "state"])
def test_legacy_device_and_state_packages_are_absent(name):
    assert not list((ROOT / "core" / name).rglob("*.py"))
    assert not (ROOT / "core" / f"{name}.py").exists()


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
    for name in ("__init__", "devices", "extensions"):
        assert (support / f"{name}.py").is_file()
    for name in CONTRACT_PACKAGES:
        folder = ROOT / "core" / name
        assert (folder / "README.md").is_file()
        assert (folder / "base.py").is_file()
    for name in ("credentials", "mailbox", "phone_number", "operator", "webhooks"):
        assert (ROOT / "core" / name / "cloud.py").is_file()
    for name, modules in LEGACY_CLASSES.items():
        folder = ROOT / "core" / name
        assert (folder / "legacy" / "__init__.py").is_file()
        for module in modules:
            assert (folder / f"{module}.py").is_file()
            assert (folder / "legacy" / f"{module}.py").is_file()
    assert not any((ROOT / "core" / "comms").glob("*.py"))


def test_local_client_layout_and_import_boundaries():
    assert (LOCAL / "login_store.py").is_file()
    assert (ROOT / "core" / "credentials" / "file.py").is_file()
    assert (ROOT / "core" / "credentials" / "store.py").is_file()
    for path in LOCAL.glob("*.py"):
        tree = ast.parse(path.read_text())
        assert sum(isinstance(node, ast.ClassDef) for node in tree.body) <= 1, path
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                modules += [f"{node.module}.{alias.name}" for alias in node.names]
            assert not any(
                module == prefix or module.startswith(prefix + ".")
                for module in modules
                for prefix in ("mobilerun.core", "mobilerun.clients.cloud")
            ), path


def test_cli_packages_have_readmes_and_no_common_package():
    cli = ROOT / "cli"
    assert not (cli / "common").exists()
    assert (cli / "README.md").is_file()
    for domain in ("auth", "base", "devices"):
        assert (cli / domain / "README.md").is_file(), domain
    assert not (cli / "comms.py").exists()


# Selected initializers expose lazy public names without importing optional dependencies.
INITIALIZER_EXCEPTIONS = {
    "__init__.py": "Lazy public exports",
    "core/__init__.py": "Lazy public core exports",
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
            if relative in INITIALIZER_EXCEPTIONS and (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id
                in {
                    "__init__.py": {
                        "__all__",
                        "_EAGER_EXPORTS",
                        "_CORE_EXPORTS",
                    },
                    "core/__init__.py": {"_EXPORT_MODULES"},
                }[relative]
                or isinstance(node, ast.FunctionDef)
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
            if isinstance(node, ast.Assign) and all(
                isinstance(target, ast.Name)
                and (target.id == "__all__" or target.id.startswith("_"))
                for target in node.targets
            ):
                try:
                    value = ast.literal_eval(node.value)
                    target = node.targets[0].id
                    if (
                        target == "__all__"
                        and isinstance(value, (list, tuple))
                        and all(isinstance(item, str) for item in value)
                    ):
                        continue
                    if (
                        target != "__all__"
                        and isinstance(value, dict)
                        and all(
                            isinstance(key, str)
                            and isinstance(item, tuple)
                            and len(item) == 2
                            and all(isinstance(part, str) for part in item)
                            for key, item in value.items()
                        )
                    ):
                        continue
                except (ValueError, TypeError):
                    pass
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


def test_package_readmes_do_not_use_template_filler():
    phrases = (
        "purpose: provides ",
        "surrounding mobilerun packages",
        "contents: package modules",
    )
    violations = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("README.md")
        if any(phrase in path.read_text().lower() for phrase in phrases)
    ]
    assert not violations, violations


def test_macro_utilities_expose_state_matching_and_logging():
    from mobilerun.macro.utils import (
        compare_states,
        configure_macro_logging,
    )

    assert callable(compare_states)
    assert callable(configure_macro_logging)


def test_skills_utils_parse_frontmatter_description():
    from mobilerun.skills.utils import _description

    assert _description("---\ndescription: Example\n---\n") == "Example"


def test_macro_runtime_defaults_read_environment(monkeypatch):
    from mobilerun.macro import MacroPlayer
    from tests.support.devices import fake_device

    monkeypatch.setenv("MOBILERUN_MACRO_STATE_TIMEOUT", "12")
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_THRESHOLD", "0.4")
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "2")
    monkeypatch.setenv("MOBILERUN_MACRO_POLL_INTERVAL", "0.3")
    device = fake_device()
    player = MacroPlayer(device)
    assert (player.delay_between_actions, player.state_timeout) == (2, 12)
    assert (player.state_threshold, player.state_poll_interval) == (0.4, 0.3)
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_TIMEOUT", "13")
    assert MacroPlayer(device).state_timeout == 13
    assert MacroPlayer(device, state_timeout=7).state_timeout == 7


def test_macro_matcher_threshold_reads_environment(monkeypatch):
    from mobilerun.macro.utils import compare_states
    from mobilerun.models import Fingerprint

    saved = Fingerprint(app="a", activity=None, elements=("id:x", "id:y"))
    current = Fingerprint(app="a", activity=None, elements=("id:x",))
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_THRESHOLD", "0.51")
    assert not compare_states(saved, current)
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_THRESHOLD", "0.5")
    assert compare_states(saved, current)


def test_macro_list_default_directory_reads_environment(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from mobilerun.macro.cli import macro

    path = tmp_path / "not-a-directory"
    path.write_text("file")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(path))
    result = CliRunner().invoke(macro, ["list", "--json"])
    assert result.exit_code != 0
    assert "Not a directory" in result.output


def test_macro_replay_cli_defaults_read_environment(monkeypatch):
    import click

    from mobilerun.macro.cli.replay import replay

    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "3")
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_TIMEOUT", "9")
    monkeypatch.setenv("MOBILERUN_MACRO_STATE_THRESHOLD", "0.7")
    options = {param.name: param for param in replay.params}
    with click.Context(replay) as context:
        assert options["delay"].get_default(context) == 3
        assert options["state_timeout"].get_default(context) == 9
        assert options["state_threshold"].get_default(context) == 0.7


def test_mcp_format_is_owned_by_mcp_and_registry_override(monkeypatch):
    from mobilerun.mcp.installer import _agent_format
    from mobilerun.mcp.settings import MCPFormat

    monkeypatch.setenv(
        "MOBILERUN_AGENTS",
        '{"custom":{"skills":null,"mcp":["x","y"],'
        '"mcp_format":{"servers_key":"custom_servers"}}}',
    )
    assert isinstance(_agent_format("custom"), MCPFormat)
    assert _agent_format("custom").servers_key == "custom_servers"


def _legacy_violations(path: Path, source: str) -> Iterator[str]:
    """Check static imports, literal module names and simple qualified references.

    Computed imports, getattr and runtime rebinding require a physical removal test.
    """
    relative = path.relative_to(ROOT)
    owner = ".".join(("mobilerun", *relative.with_suffix("").parts))
    tree = ast.parse(source, filename=str(path))
    for line, module, member in _import_references(path, tree, attributes=True):
        target = f"{module}.{member}" if member else module
        if not target.startswith("mobilerun."):
            continue
        if _forbidden_legacy_edge(owner, target):
            yield f"{relative}:{line}: {target}"


# The old implementation modules also exported the immediate superclass.
LEGACY_BASES = {
    "credentials": {"dict": "base", "cloud": "dict", "env": "dict", "file": "dict"},
    "mailbox": {"cloud": "base"},
    "phone_number": {"cloud": "base"},
    "proxy": {
        "cloud_fixed": "base",
        "cloud_rotating": "cloud_fixed",
        "cloud_socks5": "base",
    },
}


def _legacy_reexports() -> Iterator[tuple[str, str]]:
    for domain, exports in LEGACY_CLASSES.items():
        package = f"mobilerun.core.{domain}"
        for module, name in exports.items():
            facade = f"{package}.{module}"
            yield f"{package}.__init__", f"{facade}.{name}"
            yield facade, f"{package}.legacy.{module}.{name}"
            base = LEGACY_BASES[domain].get(module)
            if base:
                yield facade, f"{package}.legacy.{base}.{exports[base]}"
            if domain == "proxy" and module != "base":
                yield "mobilerun.core.__init__", f"{package}.{name}"
                yield "mobilerun.__init__", f"mobilerun.core.{name}"


LEGACY_REEXPORTS = set(_legacy_reexports())


def _forbidden_legacy_edge(owner: str, target: str) -> bool:
    if (owner, target) in LEGACY_REEXPORTS:
        return False
    if target in {"mobilerun.*", "mobilerun.core.*"}:
        return True
    parent, _, name = target.rpartition(".")
    if parent in {"mobilerun", "mobilerun.core"}:
        return name in set(LEGACY_CLASSES["proxy"].values()) - {"Proxy"}
    for domain, exports in LEGACY_CLASSES.items():
        package = f"mobilerun.core.{domain}"
        if not target.startswith(package + "."):
            continue
        suffix = target.removeprefix(package + ".")
        if suffix in {"*", "legacy", *exports.values()}:
            return True
        module = suffix.partition(".")[0]
        if module == "legacy":
            return not owner.startswith(package + ".legacy.")
        return module in exports
    return False


def test_modern_modules_do_not_depend_on_legacy_extensions():
    violations = [
        violation
        for path in ROOT.rglob("*.py")
        for violation in _legacy_violations(path, path.read_text())
    ]
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    "source",
    [
        "from .legacy.base import CredentialProvider",
        "from .file import LocalCredentialStore",
        "from ..phone_number import cloud as phone\ncls = phone.CloudPhoneNumber",
        "from ..phone_number import cloud as phone",
        "from ..phone_number.cloud import send",
        "from ..proxy.legacy import base",
        "import_module('.legacy.cloud', __package__)",
        "if TYPE_CHECKING:\n    from ..mailbox import Mailbox as Inbox",
        "from mobilerun.core import CloudFixedProxy",
        "from mobilerun import CloudRotatingProxy",
        "from .. import phone_number as numbers\ncls = numbers.CloudPhoneNumber",
        "import_module('mobilerun.core.proxy.legacy.cloud_fixed')",
    ],
)
def test_legacy_boundary_rejects_modern_dependencies(source):
    path = ROOT / "core" / "credentials" / "masking.py"
    assert list(_legacy_violations(path, source))


def test_legacy_implementations_can_only_import_their_own_legacy_domain():
    path = ROOT / "core" / "credentials" / "legacy" / "cloud.py"
    assert not list(_legacy_violations(path, "from .dict import DictCredentials"))
    assert list(
        _legacy_violations(path, "from ...mailbox.legacy.cloud import CloudMailbox")
    )


def test_legacy_boundary_allows_only_matching_reexports():
    path = ROOT / "core" / "credentials" / "file.py"
    assert not list(
        _legacy_violations(path, "from .legacy.file import FileCredentials")
    )
    assert list(_legacy_violations(path, "from .legacy.env import EnvCredentials"))


@pytest.mark.parametrize("name", ["attach", "detach", "send", "wait_ready"])
def test_phone_cloud_reexports_telephony_functions(name):
    from mobilerun.core.phone_number import cloud, telephony

    assert name in cloud.__all__
    assert getattr(cloud, name) is getattr(telephony, name)


@pytest.mark.parametrize("domain", LEGACY_CLASSES)
def test_legacy_class_identity(domain):
    package = import_module(f"mobilerun.core.{domain}")
    for module, name in LEGACY_CLASSES[domain].items():
        original = import_module(f"{package.__name__}.{module}")
        implementation = import_module(f"{package.__name__}.legacy.{module}")
        cls = getattr(implementation, name)
        assert cls.__module__ == implementation.__name__
        assert getattr(original, name) is cls
        assert getattr(package, name) is cls
        base = LEGACY_BASES[domain].get(module)
        if base:
            base_name = LEGACY_CLASSES[domain][base]
            assert getattr(original, base_name) is getattr(package, base_name)
