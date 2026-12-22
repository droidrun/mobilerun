"""Cloud entry points live on the core run, not on resource classes."""

import pytest
from mobilerun_core import AsyncMobilerun, ResourceNamespace
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_core.resources.mailbox import CloudMailbox
from mobilerun_core.resources.phone_number import CloudPhoneNumber
from mobilerun_core.resources.proxy import CloudConnectProxy


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("family", "handle"),
    [
        ("credentials", CloudCredentials),
        ("mailboxes", CloudMailbox),
        ("phone_numbers", CloudPhoneNumber),
        ("proxies", CloudConnectProxy),
    ],
)
async def test_resource_account_operations_live_on_run(family, handle):
    async with AsyncMobilerun() as run:
        namespace = getattr(run, family)
        assert isinstance(namespace, ResourceNamespace)
        for verb in ("create", "connect", "list"):
            assert callable(getattr(namespace, verb))
            assert not hasattr(handle, verb)
