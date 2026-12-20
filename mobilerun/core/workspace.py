"""Account-wide files and applications, using default or explicit credentials."""

from __future__ import annotations

import mimetypes
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

from mobilerun.clients.cloud.resources.identity import Identity
from mobilerun.errors.base import InvalidParameter
from mobilerun.models import App, WorkspaceFile
from mobilerun.utils.validation import validate_id

if TYPE_CHECKING:
    from mobilerun_core import Device
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.types.agents.file_confirm_response import FileConfirmResponse
    from mobilerun_sdk.types.agents.file_list_all_response import File


class Workspace(Identity):
    """Manage account assets independently of any particular device.

    Credentials default to MOBILERUN_API_KEY, then saved login. Overrides select
    the workspace account; devices keep their own credentials.
    """

    @staticmethod
    def _validate_path(value: object, parameter: str) -> None:
        if not isinstance(value, (str, Path)) or not str(value) or "\0" in str(value):
            raise InvalidParameter(parameter, "use a valid path")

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
        result = await client.agents.files.list_all(zone="user")
        return [self._file(item) for item in result.files]

    async def _download_file(self, client: AsyncMobilerun, file_id: str) -> bytes:
        from mobilerun.utils.network.quiet import quiet_transport_logs

        with quiet_transport_logs("mobilerun_sdk._base_client"):
            response = await client.files.with_raw_response.contents(file_id)
            return await response.read()

    async def upload_file(self, path: str | Path) -> WorkspaceFile:
        """Upload a file through a signed URL and confirm successful storage."""
        self._validate_path(path, "path")
        import httpx

        from mobilerun.clients.cloud.transport.presigned_transfer import SignedHTTP

        path = Path(path)
        content = path.read_bytes()
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        async with self._request("Workspace.upload_file") as client:
            signed = await client.agents.files.upload_url(
                filename=path.name,
                mime_type=mime_type,
                size_bytes=len(content),
                zone="user",
            )
            with self._errors(label="Upload file"):
                try:
                    async with SignedHTTP.open(httpx.AsyncClient()) as http:
                        response = await http.put(
                            signed.put_url,
                            content=content,
                            headers={"Content-Type": mime_type},
                            timeout=None,
                        )
                        response.raise_for_status()
                    return self._file(await client.agents.files.confirm(signed.file_id))
                except BaseException:
                    try:
                        await client.agents.files.cancel_pending(signed.file_id)
                    except Exception:
                        pass
                    raise

    async def list_files(self) -> list[WorkspaceFile]:
        """List files belonging to this workspace."""
        async with self._request("Workspace.list_files") as client:
            return await self._list_files(client)

    async def download_file(
        self,
        file_id: str,
        dest: str | Path = ".",
    ) -> Path:
        """Download a workspace file, resolving its name for directory targets."""
        validate_id(file_id, "file_id")
        self._validate_path(dest, "dest")
        async with self._request("Workspace.download_file") as client:
            with self._errors("Workspace.list_files"):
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
        validate_id(file_id, "file_id")
        async with self._request("Workspace.delete_file") as client:
            await client.files.delete(file_id)

    async def push_file(
        self,
        file: WorkspaceFile,
        device: Device,
        device_path: str,
        *,
        scan_media: bool = False,
    ) -> None:
        """Download a workspace file and write it to a full path on the device."""
        if not isinstance(file, WorkspaceFile):
            raise InvalidParameter("file", "use a workspace file")
        validate_id(file.id, "file_id")
        validate_id(device_path, "device_path")
        if "\0" in device_path:
            raise InvalidParameter("device_path", "use a valid device path")
        async with self._request("Workspace.push_file") as client:
            data = await self._download_file(client, file.id)
        if scan_media:
            await device.push_file(data, device_path, scan_media=True)
        else:
            await device.push_file(data, device_path)

    async def pull_file(
        self,
        device: Device,
        device_path: str,
    ) -> WorkspaceFile:
        """Read a device file and upload it to the workspace using its basename."""
        validate_id(device_path, "device_path")
        if "\0" in device_path:
            raise InvalidParameter("device_path", "use a valid device path")
        name = PurePosixPath(device_path).name
        if (
            not name
            or name == ".."
            or Path(name).name != name
            or device_path.endswith(("/", "/."))
        ):
            raise InvalidParameter("device_path", "use a full device file path")
        data = await device.pull_file(device_path)
        with TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return await self.upload_file(path)

    async def upload_app(self, path: str | Path) -> App:
        """Upload an APK to the account app library without connecting a device."""
        self._validate_path(path, "path")
        from dataclasses import replace

        from mobilerun_core import inspect_apk
        from mobilerun_sdk import UploadError
        from mobilerun_sdk.sdk import AsyncAppManager

        from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
        from mobilerun.utils.network.quiet import quiet_transport_logs

        apk = await inspect_apk(Path(path))
        identity = apk.identity
        try:
            async with self._request("Workspace.upload_app") as client:
                with quiet_transport_logs("mobilerun_sdk._base_client"):
                    uploaded = await AsyncAppManager(client).upload(
                        files=[Path(path)],
                        bundle_id=identity.app_id,
                        display_name=apk.name,
                        version_code=cast(int, identity.version_code),
                        version_name=identity.version_name or "",
                        platform="android",
                    )
        except UploadError as exc:
            failure = CloudErrorMapper.from_exception(
                exc.__cause__ or exc, label="Upload cloud app"
            )
        else:
            return App(
                replace(identity, version_name=identity.version_name or None),
                uploaded.display_name or apk.name,
                resource_id=uploaded.id,
                path=Path(path),
            )
        raise failure from None

    async def list_apps(self) -> list[App]:
        """List all workspace apps."""
        from mobilerun_core import AppIdentity
        from mobilerun_sdk.sdk import AsyncAppManager
        from mobilerun_sdk.types.app_list_response import Item

        async with self._request("Workspace.list_apps") as client:
            apps = []
            async for app in AsyncAppManager(client).list(page=1, page_size=100):
                item = cast(Item, app.info)
                apps.append(
                    App(
                        AppIdentity(
                            item.bundle_id,
                            item.version.version_code,
                            item.version.version_name or None,
                        ),
                        item.display_name,
                        resource_id=item.id,
                    )
                )
            return apps

    async def get_app(self, resource_id: str) -> App:
        """Look up a workspace app by its resource ID."""
        validate_id(resource_id, "resource_id")
        from mobilerun_core import AppIdentity

        async with self._request("Workspace.get_app") as client:
            result = await client.apps.retrieve(resource_id)
            return App(
                AppIdentity(result.data.bundle_id),
                result.data.display_name,
                resource_id,
            )

    async def delete_app(self, resource_id: str) -> None:
        """Delete an uploaded app and its files/metadata, not a phone install."""
        validate_id(resource_id, "resource_id")
        async with self._request("Workspace.delete_app") as client:
            await client.apps.delete(resource_id)
