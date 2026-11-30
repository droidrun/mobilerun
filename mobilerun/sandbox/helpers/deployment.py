"""Readiness verification and receipt projection shared by deployment paths."""

import asyncio
import time
from typing import Literal

from mobilerun.models.billing import Billing

from .. import clients
from ..errors import SandboxDeploymentError
from ..flows import valid_id
from ..models import Artifact, DeploymentReceipt, Endpoint, OwnershipReceipt
from ..settings import get_sandbox_settings


async def wait_ready(
    function_id: str, version: int, billing: Billing, receipt: OwnershipReceipt
) -> None:
    deadline = time.monotonic() + 120.0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxDeploymentError(
                "Sandbox version inspection timed out", receipt=receipt
            )
        try:
            result = await asyncio.wait_for(
                clients.get_version(function_id, version, billing=billing), remaining
            )
        except TimeoutError:
            raise SandboxDeploymentError(
                "Sandbox version inspection timed out", receipt=receipt
            ) from None
        if time.monotonic() >= deadline:
            raise SandboxDeploymentError(
                "Sandbox version inspection timed out", receipt=receipt
            )
        if result.get("version") != version:
            raise SandboxDeploymentError(
                "Invalid sandbox version response", receipt=receipt
            )
        status = result.get("status")
        if status == "ready":
            return
        if status == "rejected":
            raise SandboxDeploymentError("Sandbox version rejected", receipt=receipt)
        if status not in {"pending", "pending_inspection", "inspecting", "processing"}:
            raise SandboxDeploymentError(
                "Invalid sandbox version status", receipt=receipt
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxDeploymentError(
                "Sandbox version inspection timed out", receipt=receipt
            )
        await asyncio.sleep(
            min(get_sandbox_settings().MOBILERUN_SANDBOX_POLL_INTERVAL, remaining)
        )


def deployment_receipt(
    receipt: OwnershipReceipt,
    artifact: Artifact,
    version: int,
    status: Literal["created", "pushed", "unchanged"],
    warnings: tuple[str, ...] = (),
) -> DeploymentReceipt:
    endpoint = None
    if artifact.declaration.has_endpoint:
        trigger_id = valid_id(receipt.trigger_id)
        endpoint = Endpoint(
            receipt.origin.rstrip("/") + "/triggers/" + trigger_id + "/fire",
            trigger_id,
        )
    return DeploymentReceipt(
        receipt.name,
        valid_id(receipt.function_id),
        version,
        status,
        receipt.flow_id,
        receipt.trigger_id,
        receipt.action_ids,
        artifact.digest,
        endpoint,
        warnings,
    )
