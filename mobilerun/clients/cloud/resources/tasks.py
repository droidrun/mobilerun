"""Bound SDK operations for cloud tasks."""

from collections.abc import AsyncGenerator, Iterable, Sequence
from typing import Any, Unpack, cast, get_args, get_type_hints

from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskGetTrajectoryResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types import TaskRunParams as TaskRunParams
from mobilerun_sdk.types.task_list_params import TaskListParams
from mobilerun_sdk.types.task_list_response import Item as TaskItem
from mobilerun_sdk.types.task_run_params import Credential as Credential
from mobilerun_sdk.types.tasks import ScreenshotListResponse

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.transport.request_options import RequestOptions
from mobilerun.errors.base import InvalidParameter
from mobilerun.utils.validation import validate_id

TASK_STATUSES = get_args(get_args(get_type_hints(TaskListParams)["status"])[0])


class Tasks(CloudResource):
    """Operate on the cloud tasks of one account."""

    async def list(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[TaskItem]:
        """List up to limit tasks across API pages."""
        if type(limit) is not int or limit < 1:
            raise InvalidParameter("limit", "use a positive integer")
        items: list[TaskItem] = []
        page = 1
        async with self._request("Tasks.list") as sdk:
            while len(items) < limit:
                result = await sdk.tasks.list(
                    page=page, page_size=min(limit, 100), status=cast(Any, status)
                )
                items.extend(result.items)
                if not result.pagination.has_next or not result.items:
                    break
                page += 1
        return items[:limit]

    async def run(
        self,
        **params: Unpack[TaskRunParams],
    ) -> TaskRunResponse:
        """Run a task on an existing phone."""
        options: dict[str, object] = dict(params)
        if options.keys() - (
            TaskRunParams.__annotations__.keys()
            | RequestOptions.__annotations__.keys()
            | {"idempotency_key"}
        ):
            raise InvalidParameter("options", "use supported task options")
        for key in (
            "accessibility",
            "continue_on_failure",
            "humanize",
            "internal",
            "reasoning",
            "recording_enabled",
            "stealth",
            "vision",
        ):
            if key in options and not isinstance(options[key], bool):
                raise InvalidParameter(key, "use a boolean")
        for key in ("display_id", "max_steps"):
            if key in options and type(options[key]) is not int:
                raise InvalidParameter(key, "use an integer")
        for key in ("apps", "files"):
            if key in options:
                value = options[key]
                if (
                    not isinstance(value, Sequence)
                    or isinstance(value, (str, bytes))
                    or any(not isinstance(item, str) for item in value)
                ):
                    raise InvalidParameter(key, "use a sequence of strings")
        for key in ("llm_model", "subagent_model"):
            if key in options and not isinstance(options[key], str):
                raise InvalidParameter(key, "use a string")
        for key, expected_type in (
            ("system_prompt", str),
            ("output_schema", dict),
            ("idempotency_key", str),
        ):
            if (
                key in options
                and options[key] is not None
                and not isinstance(options[key], expected_type)
            ):
                raise InvalidParameter(key, "use a supported value or null")
        if "temperature" in options and (
            isinstance(options["temperature"], bool)
            or not isinstance(options["temperature"], (int, float))
        ):
            raise InvalidParameter("temperature", "use a number")
        validate_id(params.get("device_id"), "device_id")
        if not isinstance(params.get("task"), str):
            raise InvalidParameter("task", "use a string")
        country = params.get("vpn_country")
        if country is not None and not isinstance(country, str):
            raise InvalidParameter("vpn_country", "use a string")
        timeout = params.get("execution_timeout")
        if "execution_timeout" in params and (type(timeout) is not int):
            raise InvalidParameter("execution_timeout", "use an integer")
        if "credentials" in params and (
            not isinstance(params["credentials"], Iterable)
            or isinstance(params["credentials"], (str, bytes, dict))
        ):
            raise InvalidParameter(
                "credentials", "use an iterable of credential references"
            )
        credentials = params.get("credentials")
        if isinstance(credentials, (list, tuple)):
            for entry in credentials:
                if not isinstance(entry, dict):
                    raise InvalidParameter("credentials", "use credential references")
                package = entry.get("package_name")
                names = entry.get("credential_names")
                if (
                    not isinstance(package, str)
                    or not package.strip()
                    or not isinstance(names, Sequence)
                    or isinstance(names, (str, bytes))
                    or any(
                        not isinstance(name, str) or not name.strip() for name in names
                    )
                ):
                    raise InvalidParameter(
                        "credentials",
                        "use credential references with package and names",
                    )
        async with self._request("Tasks.run") as sdk:
            return await sdk.tasks.run(**params)

    async def progress(self, task_id: str) -> AsyncGenerator[str, None]:
        """Yield SSE lines with transport failures mapped."""
        validate_id(task_id, "task_id")
        async with self._request("Tasks.progress") as sdk:
            # SDK attach() parses to None; its streaming response exposes SSE lines.
            async with sdk.tasks.with_streaming_response.attach(
                task_id, timeout=None
            ) as stream:
                async for line in stream.iter_lines():
                    yield line

    async def status(self, task_id: str) -> TaskGetStatusResponse:
        """Poll a cloud task's status."""
        validate_id(task_id, "task_id")
        async with self._request("Tasks.status") as sdk:
            return await sdk.tasks.get_status(task_id)

    async def stop(self, task_id: str) -> TaskStopResponse:
        """Cancel a running cloud task."""
        validate_id(task_id, "task_id")
        async with self._request("Tasks.stop") as sdk:
            return await sdk.tasks.stop(task_id)

    async def trajectory(self, task_id: str) -> TaskGetTrajectoryResponse:
        """Retrieve a task trajectory."""
        validate_id(task_id, "task_id")
        async with self._request("Tasks.trajectory") as sdk:
            return await sdk.tasks.get_trajectory(task_id)

    async def screenshots(
        self,
        task_id: str,
        **params: Unpack[RequestOptions],
    ) -> ScreenshotListResponse:
        """Retrieve task screenshots."""
        validate_id(task_id, "task_id")
        async with self._request("Tasks.screenshots") as sdk:
            return await sdk.tasks.screenshots.list(task_id, **params)
