"""Include the extracted deployment components in shared fake injection."""

import pytest

from mobilerun.sandbox.deployments import executor, initial, planner, recovery
from mobilerun.sandbox.helpers import deployment
from tests.support import sandbox_fixtures


@pytest.fixture(autouse=True)
def patch_deployment_components(monkeypatch):
    monkeypatch.setattr(
        sandbox_fixtures,
        "_SANDBOX_MODULES",
        (
            *sandbox_fixtures._SANDBOX_MODULES,
            executor,
            initial,
            planner,
            recovery,
            deployment,
        ),
    )
