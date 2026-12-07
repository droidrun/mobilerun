"""Bound SDK operations for cloud tasks."""

from collections.abc import AsyncGenerator, Mapping
from typing import Unpack

import httpx
from mobilerun_sdk import NotGiven, Omit, not_given
from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskGetTrajectoryResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types import TaskRunParams as TaskRunParams
from mobilerun_sdk.types.task_run_params import Credential as Credential
from mobilerun_sdk.types.tasks import ScreenshotListResponse

from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.clients.cloud.types import RequestOptions
from mobilerun.models.billing import Billing


class Tasks(CloudResource):
    """Operate on the cloud tasks of one account."""

    async def run(
        self,
        *,
        billing: Billing | str | None = None,
        extra_headers: Mapping[str, str | Omit] | None = None,
        extra_query: Mapping[str, object] | None = None,
        extra_body: object = None,
        timeout: float | httpx.Timeout | None | NotGiven = not_given,
        idempotency_key: str | None = None,
        **params: Unpack[TaskRunParams],
    ) -> TaskRunResponse:
        """Run a task on an existing phone."""
        mode = self._billing_policy(billing).require_task_run()
        options: RequestOptions = {}
        if extra_headers is not None:
            options["extra_headers"] = extra_headers
        if extra_query is not None:
            options["extra_query"] = extra_query
        if extra_body is not None:
            options["extra_body"] = extra_body
        if timeout is not not_given:
            options["timeout"] = timeout
        async with self._client(mode) as sdk:
            with self._errors("Run cloud task"):
                if idempotency_key is not None:
                    return await sdk.tasks.run(
                        **params, **options, idempotency_key=idempotency_key
                    )
                return await sdk.tasks.run(**params, **options)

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
