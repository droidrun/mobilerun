"""CLI helpers live in the shared CLI utility tree."""

from pathlib import Path


def test_cli_utils_are_centralized() -> None:
    cli = Path(__file__).resolve().parents[3] / "mobilerun" / "cli"
    assert not [path for path in cli.rglob("utils") if path != cli / "utils"]
