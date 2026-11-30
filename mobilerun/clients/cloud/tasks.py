"""Bound SDK operations for cloud tasks."""

from collections.abc import AsyncGenerator, Iterable
from typing import Literal, Required, TypedDict, Unpack

import httpx
from mobilerun_sdk import APIStatusError
from mobilerun_sdk._types import Body, Headers, NotGiven, Query, SequenceNotStr
from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskGetTrajectoryResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types.task_run_params import Credential as Credential
from mobilerun_sdk.types.tasks import ScreenshotListResponse

from mobilerun.clients.cloud.errors import CloudErrorMapper
from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.models.billing import Billing

TaskRunOptions = TypedDict(
    "TaskRunOptions",
    {
        "device_id": Required[str],
        "task": Required[str],
        "accessibility": bool,
        "apps": SequenceNotStr[str],
        "continue_on_failure": bool,
        "credentials": Iterable[Credential],
        "display_id": int,
        "execution_timeout": int,
        "files": SequenceNotStr[str],
        "humanize": bool,
        "internal": bool,
        "llm_model": str,
        "max_steps": int,
        "output_schema": dict[str, object] | None,
        "reasoning": bool,
        "recording_enabled": bool,
        "stealth": bool,
        "subagent_model": str,
        "system_prompt": str | None,
        "temperature": float,
        "vision": bool,
        "vpn_country": Literal["US", "BR", "FR", "DE", "IN", "JP", "KR", "ZA"] | None,
        "extra_headers": Headers | None,
        "extra_query": Query | None,
        "extra_body": Body | None,
        "timeout": float | httpx.Timeout | None | NotGiven,
        "idempotency_key": str | None,
    },
    total=False,
)
RequestOptions = TypedDict(
    "RequestOptions",
    {
        "extra_headers": Headers | None,
        "extra_query": Query | None,
        "extra_body": Body | None,
        "timeout": float | httpx.Timeout | None | NotGiven,
    },
    total=False,
)


class Tasks(CloudResource):
    """Operate on the cloud tasks of one account."""

    async def run(self, **params: Unpack[TaskRunOptions]) -> TaskRunResponse:
        """Run a task on an existing phone."""
        operation = "Run cloud task"
        async with self._request(operation, Billing.INCLUDED) as sdk:
            try:
                return await sdk.tasks.run(**params)
            except APIStatusError as exc:
                body = exc.body
                detail = body.get("detail") if isinstance(body, dict) else None
                if (
                    exc.status_code == 404
                    and isinstance(detail, str)
                    and "device" in detail.lower()
                    and "not found" in detail.lower()
                ):
                    failure = CloudErrorMapper.from_exception(
                        exc, operation, device=True
                    )
                else:
                    raise
            raise failure from None

    async def progress(self, task_id: str) -> AsyncGenerator[str, None]:
        """Yield SSE lines with transport failures mapped."""
        operation = "Stream cloud task progress"
        async with self._request(operation, Billing.NO_COMMERCE) as sdk:
            # SDK attach() parses to None; its streaming response exposes SSE lines.
            async with sdk.tasks.with_streaming_response.attach(
                task_id, timeout=None
            ) as stream:
                async for line in stream.iter_lines():
                    yield line

    async def status(self, task_id: str) -> TaskGetStatusResponse:
        """Poll a cloud task's status."""
        async with self._request("Poll cloud task", Billing.NO_COMMERCE) as sdk:
            return await sdk.tasks.get_status(task_id)

    async def stop(self, task_id: str) -> TaskStopResponse:
        """Cancel a running cloud task."""
        async with self._request("Stop cloud task", Billing.NO_COMMERCE) as sdk:
            return await sdk.tasks.stop(task_id)

    async def trajectory(self, task_id: str) -> TaskGetTrajectoryResponse:
        """Retrieve a task trajectory."""
        async with self._request(
            "Retrieve cloud task trajectory", Billing.NO_COMMERCE
        ) as sdk:
            return await sdk.tasks.get_trajectory(task_id)

    async def screenshots(
        self, task_id: str, **params: Unpack[RequestOptions]
    ) -> ScreenshotListResponse:
        """Retrieve task screenshots."""
        async with self._request(
            "Retrieve cloud task screenshots", Billing.NO_COMMERCE
        ) as sdk:
            return await sdk.tasks.screenshots.list(task_id, **params)
