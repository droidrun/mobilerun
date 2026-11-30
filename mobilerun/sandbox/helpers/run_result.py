"""Project execution records to safe snapshots and validate their result steps."""

import copy
from typing import Any

from ..documents import action_type
from ..errors import SandboxDeploymentError, SandboxRunError
from ..flows import valid_id
from ..models import JSON


def safe_snapshot(record: JSON) -> JSON:
    """Keep the execution contract, not raw server errors or signed artifacts."""
    result: JSON = {
        "id": run_identifier(record.get("id")),
        "status": record.get("status"),
    }
    for key in ("flowId", "invocationId", "startedAt", "finishedAt"):
        if isinstance(record.get(key), str):
            result[key] = record[key]
    # Use this execution's own progress, not the current (possibly redeployed) flow.
    for source in ("progress", "result"):
        metadata = record.get(source)
        if not isinstance(metadata, dict) or not isinstance(
            metadata.get("steps"), list
        ):
            continue
        if source == "result":
            result["result"] = {"steps": []}
        for step in metadata["steps"]:
            if not isinstance(step, dict):
                continue
            uses = action_type(step)
            status = step.get("status")
            body = step.get("body")
            if source == "result" and uses == "functions.run":
                function: JSON = {"uses": uses}
                if status is not None:
                    function["status"] = status if status == "success" else "failed"
                if isinstance(body, dict):
                    function["body"] = {
                        k: copy.deepcopy(body[k])
                        for k in (
                            "result",
                            "outcome",
                            "ok",
                            "partialReason",
                            "state",
                            "notes",
                        )
                        if k in body
                    }
                    if body.get("error") is not None:
                        function["status"] = "failed"
                result["result"]["steps"].append(function)
            if uses != "webhooks.send":
                continue
            if isinstance(body, dict) and body.get("error") is not None:
                status = "failed"
            elif status is None and isinstance(body, dict) and body.get("eventId"):
                status = "succeeded"
            if status == "success":
                status = "succeeded"
            if status in ("succeeded", "failed", "skipped", "cancelled"):
                result["webhookStatus"] = status
            elif status in ("pending", "running") and result.get("webhookStatus") in (
                None,
                "pending",
            ):
                result["webhookStatus"] = status
            if source == "result":
                safe_step: JSON = {"uses": "webhooks.send"}
                if "webhookStatus" in result:
                    safe_step["status"] = result["webhookStatus"]
                if isinstance(body, dict) and isinstance(body.get("eventId"), str):
                    safe_step["body"] = {"eventId": body["eventId"]}
                result["result"]["steps"].append(safe_step)
    return result


def run_identifier(value: Any) -> str:
    try:
        return valid_id(value)
    except SandboxDeploymentError:
        raise SandboxRunError("Invalid sandbox run identifier") from None


def function_steps(snapshot: JSON) -> list[JSON]:
    result = snapshot.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("steps"), list):
        return []
    return [
        s
        for s in result["steps"]
        if isinstance(s, dict) and action_type(s) == "functions.run"
    ]


def check_success(snapshot: JSON, invocation_id: str | None) -> None:
    steps = function_steps(snapshot)
    execution_id = snapshot["id"]
    if not steps:
        raise SandboxRunError(
            "Sandbox execution has no function result",
            invocation_id=invocation_id,
            execution_id=execution_id,
        )
    for step in steps:
        body = step.get("body")
        if (
            step.get("status") not in (None, "success")
            or not isinstance(body, dict)
            or body.get("ok") is False
            or body.get("error") is not None
            or body.get("outcome") not in (None, "complete", "succeeded", "partial")
            or "result" not in body
        ):
            raise SandboxRunError(
                "Sandbox function body failed or is invalid",
                invocation_id=invocation_id,
                execution_id=execution_id,
            )
