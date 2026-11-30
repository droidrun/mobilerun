"""Synchronous deployment entry point."""

from pathlib import Path

from mobilerun.models.billing import Billing
from mobilerun.utils.billing.retry import with_billing_retry

from . import deployment as _deployment
from .billing import check_deploy_billing, resolve_billing
from .helpers.declaration_values import validate_device
from .helpers.sync import run_sync
from .models import DeploymentReceipt
from .packaging import package


def deploy(
    path: str | Path,
    *,
    device: str | None = None,
    device_free: bool = False,
    billing: Billing | str | None = None,
    yes: bool = False,
) -> DeploymentReceipt:
    """Explicitly deploy a script; paid billing implies confirmation."""

    async def deploy_inspected() -> DeploymentReceipt:
        mode = resolve_billing(billing)
        validate_device(device)
        _, mode = await with_billing_retry(check_deploy_billing, mode, yes=yes)
        source = Path(path)
        artifact = package(source)
        return await _deployment.deploy_file(
            source,
            device=device,
            device_free=device_free,
            billing=mode,
            artifact=artifact,
        )

    return run_sync(deploy_inspected)
