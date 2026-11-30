"""Read-only core device and credential checks without reporting secret values."""


def test_all_requirements(requirements: dict[str, bool]) -> None:
    table = "\n".join(
        f"{name:28} {'ok' if ok else 'missing'}" for name, ok in requirements.items()
    )
    print("\n" + table)
    assert all(requirements.values()), "Smoke requirements:\n" + table
