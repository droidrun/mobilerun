"""Account-wide files and applications, using default or explicit credentials."""

from __future__ import annotations

import mimetypes
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from mobilerun.clients.cloud.resource import CloudResource
from mobilerun.models import App, Billing, WorkspaceFile

if TYPE_CHECKING:
    from mobilerun_core import AsyncDevice
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.types.file_confirm_response import FileConfirmResponse
    from mobilerun_sdk.types.file_list_response import File


class Workspace(CloudResource):
    """Manage account assets independently of any particular device.

    Credentials default to MOBILERUN_API_KEY, then saved login. Overrides select
    the workspace account; devices keep their own credentials.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        billing: Billing | str | None = None,
        client: AsyncMobilerun | None = None,
    ) -> None:
        super().__init__(
            billing=billing, api_key=api_key, base_url=base_url, client=client
        )

    @staticmethod
    def _file(item: File | FileConfirmResponse) -> WorkspaceFile:
        return WorkspaceFile(
            item.file_id,
            item.filename,
            item.mime_type,
            int(item.size_bytes),
            item.created_at,
        )

    async def _list_files(self, client: AsyncMobilerun) -> list[WorkspaceFile]:
        with self._errors("List files"):
            result = await client.files.list(zone="user")
            return [self._file(item) for item in result.files]

    async def _download_file(self, client: AsyncMobilerun, file_id: str) -> bytes:
        from mobilerun.utils.network.quiet import quiet_transport_logs

        with self._errors("Download file"):
            with quiet_transport_logs("mobilerun_sdk._base_client"):
                response = await client.files.with_raw_response.download(file_id)
                return await response.read()

    async def upload_file(
        self, path: str | Path, *, billing: Billing | str | None = None
    ) -> WorkspaceFile:
        """Upload a file through a signed URL and confirm successful storage."""
        import httpx

        from mobilerun.clients.cloud.signed_http import SignedHTTP

        mode = self._billing_policy(billing).require(
            Billing.PAID, "Prepare file upload"
        )
        path = Path(path)
        content = path.read_bytes()
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        async with self._client(mode) as client:
            with self._errors("Prepare file upload"):
                signed = await client.files.upload_url(
                    filename=path.name,
                    mime_type=mime_type,
                    size_bytes=len(content),
                    zone="user",
                )
            with self._errors("Upload file"):
                try:
                    async with SignedHTTP.open(httpx.AsyncClient()) as http:
                        response = await http.put(
                            signed.put_url,
                            content=content,
                            headers={"Content-Type": mime_type},
                            timeout=None,
                        )
                        response.raise_for_status()
                    return self._file(await client.files.confirm(signed.file_id))
                except BaseException:
                    try:
                        await client.files.cancel_pending(signed.file_id)
                    except Exception:
                        pass
                    raise

    async def list_files(self) -> list[WorkspaceFile]:
        """List files belonging to this workspace."""
        billing = self._billing.require(Billing.NO_COMMERCE, "List files")
        async with self._client(billing) as client:
            return await self._list_files(client)

    async def download_file(self, file_id: str, dest: str | Path = ".") -> Path:
        """Download a workspace file, resolving its name for directory targets."""
        billing = self._billing.require(Billing.NO_COMMERCE, "Download file")
        async with self._client(billing) as client:
            items = await self._list_files(client)
            item = next((item for item in items if item.id == file_id), None)
            if item is None:
                raise FileNotFoundError(f"Workspace file not found: {file_id}")
            destination = Path(dest)
            if destination.is_dir() or str(dest).endswith("/"):
                destination.mkdir(parents=True, exist_ok=True)
                destination /= Path(item.name).name
            data = await self._download_file(client, file_id)
        destination.write_bytes(data)
        return destination

    async def delete_file(self, file_id: str) -> None:
        """Delete a workspace file."""
        async with self._request("Delete file", Billing.NO_COMMERCE) as client:
            await client.files.delete(file_id)

    async def push_file(
        self,
        file: WorkspaceFile,
        device: AsyncDevice,
        device_path: str,
        *,
        scan_media: bool = False,
    ) -> None:
        """Download a workspace file and write it to a full path on the device."""
        billing = self._billing.require(Billing.NO_COMMERCE, "Download file")
        async with self._client(billing) as client:
            data = await self._download_file(client, file.id)
        if scan_media:
            await device.push_file(data, device_path, scan_media=True)
        else:
            await device.push_file(data, device_path)

    async def pull_file(
        self,
        device: AsyncDevice,
        device_path: str,
        *,
        billing: Billing | str | None = None,
    ) -> WorkspaceFile:
        """Read a device file and upload it to the workspace using its basename."""
        name = PurePosixPath(device_path).name
        if (
            not name
            or name == ".."
            or Path(name).name != name
            or device_path.endswith(("/", "/."))
        ):
            raise ValueError("Pass a full device file path, including its filename")
        mode = self._billing_policy(billing).require(
            Billing.PAID, "Prepare file upload"
        )
        data = await device.pull_file(device_path)
        with TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return await self.upload_file(path, billing=mode)

    async def upload_app(
        self, path: str | Path, *, billing: Billing | str | None = None
    ) -> App:
        """Upload an APK to the account app library without connecting a device."""
        from dataclasses import replace

        from mobilerun_core import AsyncMobilerun
        from mobilerun_core.errors import AppOperationError, CloudRequestError

        from mobilerun.clients.cloud.errors import CloudErrorMapper
        from mobilerun.utils.network.quiet import quiet_transport_logs

        mode = self._billing_policy(billing).require(
            Billing.PAID, "Prepare cloud app upload"
        )
        try:
            async with self._client(mode) as client, AsyncMobilerun() as core:
                with quiet_transport_logs("mobilerun_sdk._base_client"):
                    uploaded = await core.upload_app(path, client=client)
        except CloudRequestError as exc:
            failure = CloudErrorMapper.from_exception(exc, "Upload cloud app")
        except AppOperationError as exc:
            if not isinstance(exc.__cause__, CloudRequestError):
                raise
            failure = CloudErrorMapper.from_exception(exc.__cause__, "Upload cloud app")
        else:
            return App(
                replace(
                    uploaded.identity,
                    version_name=uploaded.identity.version_name or None,
                ),
                uploaded.name,
                resource_id=uploaded.resource_id,
                path=Path(path),
            )
        raise failure from None

    async def list_apps(self) -> list[App]:
        """List all workspace apps."""
        from mobilerun_core import AppIdentity

        apps: list[App] = []
        async with self._request("List cloud apps", Billing.NO_COMMERCE) as client:
            page = 1
            while True:
                result = await client.apps.list(page=page, page_size=100)
                apps.extend(
                    App(
                        AppIdentity(
                            item.bundle_id,
                            item.version.version_code,
                            item.version.version_name or None,
                        ),
                        item.display_name,
                        resource_id=item.id,
                    )
                    for item in result.items
                )
                if not result.pagination.has_next:
                    return apps
                page += 1

    async def get_app(self, resource_id: str) -> App:
        """Look up a workspace app by its resource ID."""
        from mobilerun_core import AppIdentity

        async with self._request("Retrieve cloud app", Billing.NO_COMMERCE) as client:
            result = await client.apps.retrieve(resource_id)
            return App(
                AppIdentity(result.data.bundle_id),
                result.data.display_name,
                resource_id,
            )

    async def delete_app(self, resource_id: str) -> None:
        """Delete an uploaded app and its files/metadata, not a phone install."""
        async with self._request("Delete workspace app", Billing.NO_COMMERCE) as client:
            await client.apps.delete(resource_id)
