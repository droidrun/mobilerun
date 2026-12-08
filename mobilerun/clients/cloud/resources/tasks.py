"""Bound SDK operations for cloud tasks."""

from collections.abc import AsyncGenerator
from typing import Unpack

from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskGetTrajectoryResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types import TaskRunParams as TaskRunParams
from mobilerun_sdk.types.task_run_params import Credential as Credential
from mobilerun_sdk.types.tasks import ScreenshotListResponse

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.models.billing import Billing


class Tasks(CloudResource):
    """Operate on the cloud tasks of one account."""

    async def run(
        self,
        *,
        billing: Billing | str | None = None,
        **params: Unpack[TaskRunParams],
    ) -> TaskRunResponse:
        """Run a task on an existing phone."""
        mode = self._authorize("Tasks.run", billing)
        async with self._request("Tasks.run", mode) as sdk:
            return await sdk.tasks.run(**params)

    async def progress(
        self, task_id: str, *, billing: Billing | str | None = None
    ) -> AsyncGenerator[str, None]:
        """Yield SSE lines with transport failures mapped."""
        mode = self._authorize("Tasks.progress", billing)
        async with self._request("Tasks.progress", mode) as sdk:
            # SDK attach() parses to None; its streaming response exposes SSE lines.
            async with sdk.tasks.with_streaming_response.attach(
                task_id, timeout=None
            ) as stream:
                async for line in stream.iter_lines():
                    yield line

    async def status(
        self, task_id: str, *, billing: Billing | str | None = None
    ) -> TaskGetStatusResponse:
        """Poll a cloud task's status."""
        mode = self._authorize("Tasks.status", billing)
        async with self._request("Tasks.status", mode) as sdk:
            return await sdk.tasks.get_status(task_id)

    async def stop(
        self, task_id: str, *, billing: Billing | str | None = None
    ) -> TaskStopResponse:
        """Cancel a running cloud task."""
        mode = self._authorize("Tasks.stop", billing)
        async with self._request("Tasks.stop", mode) as sdk:
            return await sdk.tasks.stop(task_id)

    async def trajectory(
        self, task_id: str, *, billing: Billing | str | None = None
    ) -> TaskGetTrajectoryResponse:
        """Retrieve a task trajectory."""
        mode = self._authorize("Tasks.trajectory", billing)
        async with self._request("Tasks.trajectory", mode) as sdk:
            return await sdk.tasks.get_trajectory(task_id)

    async def screenshots(
        self,
        task_id: str,
        *,
        billing: Billing | str | None = None,
        **params: Unpack[RequestOptions],
    ) -> ScreenshotListResponse:
        """Retrieve task screenshots."""
        mode = self._authorize("Tasks.screenshots", billing)
        async with self._request("Tasks.screenshots", mode) as sdk:
            return await sdk.tasks.screenshots.list(task_id, **params)
