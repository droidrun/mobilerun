"""Billing checks shared by sandbox deploy, run and activation."""

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.config.settings import get_settings
from mobilerun.models.billing import Billing


def require_paid(*, billing: Billing) -> None:
    """Check commerce authorization before creating local or remote resources."""
    BillingPolicy(billing).require(
        Billing.PAID, "Sandbox deployment, endpoint run, or activation"
    )


async def check_deploy_billing(billing: Billing) -> None:
    """Let interactive callers retry authorization without retrying inspection or deploy."""
    require_paid(billing=billing)


def resolve_billing(billing: Billing | str | None) -> Billing:
    """Resolve explicit billing before the shared environment default."""
    return Billing(billing) if billing is not None else get_settings().MOBILERUN_BILLING
