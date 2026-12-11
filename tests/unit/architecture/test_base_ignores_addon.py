"""Guard the base configuration boundary against add-on dependencies."""

from tests.support.paths import REPO_ROOT


def test_base_config_and_helpers_do_not_reference_addon_internals():
    base = REPO_ROOT / "mobilerun"
    paths = [
        *(base / "config").rglob("*.py"),
        base / "utils" / "paths.py",
        base / "cli" / "base" / "errors.py",
    ]
    for path in paths:
        source = path.read_text()
        for forbidden in ("mobilerun_agents", "mobilerun-agents["):
            assert forbidden not in source, f"{path}: {forbidden}"
