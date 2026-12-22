"""Manage vault and private local credential stores."""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Iterable
from contextlib import redirect_stdout
from itertools import groupby
from typing import Concatenate, NoReturn, ParamSpec, TextIO, TypeVar, cast

import click
from mobilerun_core import AsyncMobilerun

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import MenuGroup, is_interactive
from mobilerun.cli.base.prompts import (
    confirm_prompt,
    multi_select_prompt,
    select_prompt,
    text_prompt,
)
from mobilerun.config.settings import FIELD_ORDER, FIELD_TYPES, get_settings
from mobilerun.core.credentials.file import FileCredentials
from mobilerun.models.cli import SelectChoice
from mobilerun.models.credentials import CredentialMetadata
from mobilerun.utils.paths import local_store_path

P = ParamSpec("P")
T = TypeVar("T")


def _run(
    local_call: Callable[Concatenate[FileCredentials, P], Awaitable[T]],
    cloud_call: Callable[Concatenate[AsyncMobilerun, P], Awaitable[T]],
    local: bool,
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    async def invoke() -> T:
        if not local:
            async with AsyncMobilerun() as run:
                return await cloud_call(run, *args, **kwargs)
        store = FileCredentials(get_settings().local_credentials_path)
        try:
            return await local_call(store, *args, **kwargs)
        finally:
            await store.aclose()

    try:
        return asyncio.run(invoke())
    except PermissionError as exc:
        if local and "chmod 600" in str(exc):
            raise click.ClickException(
                "Credentials file is accessible to others. Run chmod 600 on it."
            ) from None
        raise


def _entries(package: str | None = None, *, local: bool) -> list[CredentialMetadata]:
    async def local_list(
        store: FileCredentials, package: str | None
    ) -> list[CredentialMetadata]:
        return [
            {
                "package": item.package_name,
                "name": item.credential_name,
                "fields": list(item.fields),
            }
            for item in store.entries
            if package is None or item.package_name == package
        ]

    async def cloud_list(
        run: AsyncMobilerun, package: str | None
    ) -> list[CredentialMetadata]:
        handles = [handle async for handle in run.credentials.list()]
        try:
            return [
                {
                    "package": handle.package_name,
                    "name": entry.credential_name,
                    "fields": list(entry.fields),
                    "source": "1password" if entry.source == "onepassword" else "vault",
                }
                for handle in handles
                if package is None or handle.package_name == package
                for entry in handle.entries
            ]
        finally:
            for handle in handles:
                await handle.aclose()

    return _run(local_list, cloud_list, local, package)


def _cancel() -> NoReturn:
    click.echo("Cancelled.")
    raise click.exceptions.Exit(0)


def _pick(label: str, values: Iterable[str | None]) -> str:
    values = sorted(set(value for value in values if value is not None))
    if not values:
        raise click.ClickException(f"No {label.lower()} found.")
    result = select_prompt(label, [SelectChoice(value, value) for value in values])
    if result is None:
        _cancel()
    return result


def _resolve(
    package: str | None,
    name: str | None,
    field: str | None = None,
    *,
    need_field: bool = False,
    local: bool = False,
) -> tuple[str | None, str, str | None]:
    if package and name and (field or not need_field):
        return package, name, field
    if not is_interactive():
        raise click.UsageError("Missing required package, name, or field.")
    entries = _entries(local=local)
    if not package:
        choices = [
            SelectChoice(item, item)
            for item in sorted({e["package"] for e in entries if e["package"]})
        ]
        if local and any(e["package"] is None for e in entries):
            choices.append(SelectChoice("__general__", "No app (general)"))
        if not choices:
            raise click.ClickException("No package found.")
        package = select_prompt("Package", choices)
        if package is None:
            _cancel()
        if package == "__general__":
            package = None
    matching = [item for item in entries if item["package"] == package]
    name = name or _pick("Name", [item["name"] for item in matching])
    if need_field and not field:
        field = _pick(
            "Field",
            [f for item in matching if item["name"] == name for f in item["fields"]],
        )
    return package, name, field


def _installed_packages() -> list[str]:
    async def fetch() -> list[str]:
        from mobilerun_core import AsyncMobilerun

        from mobilerun.config.loader import ConfigLoader

        config = ConfigLoader.load(None).device
        serial = config.serial
        if not serial:
            return []
        async with AsyncMobilerun() as run:
            if serial.lower().startswith(("http://", "https://")):
                token = config.resolve_auth_token("android")
                if not token:
                    return []
                device = await run.connect(
                    backend="local-android-http", url=serial, token=token
                )
            else:
                device = await run.connect(
                    serial,
                    backend="local-android-adb",
                    use_tcp=config.use_tcp,
                    portal_mode=config.portal_mode,
                )
            return [item.identity.app_id for item in await device.list_apps()]

    try:
        return asyncio.run(asyncio.wait_for(fetch(), timeout=1.5))
    except Exception:
        return []


def _save_package(local: bool) -> str | None:
    entries = _entries(local=local)
    packages = {item["package"] for item in entries if item["package"]}
    packages.update(_installed_packages())
    choices = [SelectChoice(package, package) for package in sorted(packages)]
    if local:
        choices.append(SelectChoice("__general__", "No app (general)"))
    choices.append(
        SelectChoice("__manual__", "Enter manually…", "e.g. com.google.android.gm")
    )
    selected = select_prompt("Package", choices)
    if selected is None:
        _cancel()
    if selected == "__general__":
        return None
    if selected == "__manual__":
        selected = text_prompt("Package (e.g. com.google.android.gm)").strip()
        if not selected:
            _cancel()
    return selected


@click.group(
    cls=MenuGroup,
    help="Manage saved credentials for agents (cloud vault or local file).",
)
def credentials() -> None:
    pass


@credentials.command("path")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
def path(as_json: bool) -> None:
    """Show the local credentials file path."""
    settings = get_settings()
    info = local_store_path(
        settings.local_credentials_path,
        overridden=settings.MOBILERUN_CREDENTIALS_FILE is not None,
    )
    click.echo(info.format(as_json))


@credentials.command("list")
@click.option("--package")
@click.option("--json", "as_json", is_flag=True)
@click.option("--local", is_flag=True)
@click.option("--vault", is_flag=True)
def list_credentials(
    package: str | None, as_json: bool, local: bool, vault: bool
) -> None:
    """List names and field names without values."""
    if local and vault:
        raise click.UsageError("Choose --local or --vault, not both.")
    safe: list[CredentialMetadata] = []
    for source in (["local"] if local else ["vault"] if vault else ["vault", "local"]):
        entries = _entries(package, local=source == "local")
        safe.extend(
            {
                "source": item.get("source", source) if source == "vault" else source,
                "package": item["package"],
                "name": item["name"],
                "fields": list(item["fields"]),
            }
            for item in entries
        )
    if as_json:
        click.echo(json.dumps(safe, ensure_ascii=False))
    else:
        if not safe:
            render.empty("credentials", "Add one: mobilerun credentials save")
            return
        safe.sort(
            key=lambda item: ((item["package"] or "").lower(), item["name"].lower())
        )
        render.heading(len(safe), "credential")
        for package, group in groupby(safe, key=lambda item: item["package"]):
            render.message(package or "General")
            rows = []
            for item in group:
                fields = sorted(
                    item["fields"],
                    key=lambda field: (
                        FIELD_ORDER.index(field)
                        if field in FIELD_ORDER
                        else len(FIELD_ORDER)
                    ),
                )
                rows.append(
                    [
                        f"  {item['name']}",
                        render.secondary(", ".join(fields)),
                        render.secondary(item["source"]),
                    ]
                )
            render.table(rows)


@credentials.command("save")
@click.argument("package", required=False)
@click.argument("name", required=False)
@click.option(
    "--field", "fields", multiple=True, type=click.Choice(sorted(FIELD_TYPES))
)
@click.option("--from-json", "json_file", type=click.File("r"))
@click.option("--local", is_flag=True)
def save(
    package: str | None,
    name: str | None,
    fields: tuple[str, ...] | list[str] | None,
    json_file: TextIO | None,
    local: bool,
) -> None:
    """Save fields from hidden prompts or a JSON object in FILE (or -)."""
    interactive = is_interactive()
    if interactive and not package:
        if not local:
            store = select_prompt(
                "Store",
                [
                    SelectChoice("vault", "Vault (cloud tasks)"),
                    SelectChoice("local", "Local file (local devices only)"),
                ],
            )
            if store is None:
                _cancel()
            local = store == "local"
        package = _save_package(local)
    if interactive and not name:
        name = text_prompt("Name", default="default")
        if not name:
            _cancel()
    if not name or (not package and not (interactive and local)):
        raise click.UsageError("Missing required PACKAGE or NAME.")
    if not fields and not json_file and interactive:
        fields = multi_select_prompt(
            "Fields", [SelectChoice(field, field) for field in sorted(FIELD_TYPES)]
        )
        if not fields:
            _cancel()
    if bool(fields) == bool(json_file):
        raise click.UsageError("Specify either --field or --from-json.")
    if json_file:
        try:
            values = json.load(json_file)
        except (ValueError, UnicodeError):
            raise click.ClickException("Invalid JSON input.") from None
        if (
            not isinstance(values, dict)
            or not values
            or not all(
                isinstance(k, str) and k in FIELD_TYPES and isinstance(v, str)
                for k, v in values.items()
            )
        ):
            raise click.ClickException(
                "JSON must be an object of supported field names and string values."
            )
    else:
        assert fields  # Exactly one of fields and json_file was validated above.
        values = {field: click.prompt(field, hide_input=True) for field in fields}
    existing = _entries(package, local=local)
    if any(item["name"] == name and item["package"] == package for item in existing):
        with redirect_stdout(sys.stderr):
            if not interactive or not confirm_prompt(
                f"Update existing credential {name}?", default=False
            ):
                raise click.Abort()

    async def save_cloud(
        run: AsyncMobilerun, package: str | None, name: str, values: dict[str, str]
    ) -> None:
        provider = await run.credentials.upsert(cast(str, package), name, values)
        await provider.aclose()

    _run(
        FileCredentials.save,
        save_cloud,
        local,
        package,
        name,
        values,
    )
    render.success("Credential saved.")


@credentials.command("update")
@click.argument("package", required=False)
@click.argument("name", required=False)
@click.argument("field", required=False)
@click.option("--stdin", "from_stdin", is_flag=True, help="Read the value from stdin.")
@click.option("--local", is_flag=True)
def update(
    package: str | None,
    name: str | None,
    field: str | None,
    from_stdin: bool,
    local: bool,
) -> None:
    """Update one field from a hidden prompt or stdin."""
    package, name, field = _resolve(package, name, field, need_field=True, local=local)
    if field is None or field not in FIELD_TYPES:
        raise click.UsageError("Unsupported credential field.")
    value = (
        click.get_text_stream("stdin").read().removesuffix("\n")
        if from_stdin
        else click.prompt(field, hide_input=True)
    )

    async def cloud_update(
        run: AsyncMobilerun, package: str | None, name: str, field: str, value: str
    ) -> None:
        vault = await run.credentials.connect(cast(str, package))
        try:
            await vault.update(name, field, value)
        finally:
            await vault.aclose()

    _run(
        FileCredentials.update,
        cloud_update,
        local,
        package,
        name,
        field,
        value,
    )
    render.success("Credential updated.")


@credentials.command("delete")
@click.argument("package", required=False)
@click.argument("name", required=False)
@click.argument("field", required=False)
@click.option("--yes", "-y", is_flag=True)
@click.option("--local", is_flag=True)
def delete(
    package: str | None, name: str | None, field: str | None, yes: bool, local: bool
) -> None:
    """Delete a credential or one field."""
    package, name, field = _resolve(package, name, field, local=local)
    if field is None and not yes and is_interactive():
        entries = _entries(package, local=local)
        fields = [
            f
            for item in entries
            if item["package"] == package and item["name"] == name
            for f in item["fields"]
        ]
        choices = [SelectChoice("__all__", "Entire credential")] + [
            SelectChoice(value, value) for value in sorted(set(fields))
        ]
        selected = select_prompt("Field", choices)
        if selected is None:
            _cancel()
        field = None if selected == "__all__" else selected
    if not yes:
        interactive = is_interactive()
        with redirect_stdout(sys.stderr):
            if not interactive or not confirm_prompt(
                f"Delete {name}{' field ' + field if field else ''}?", default=False
            ):
                raise click.Abort()

    async def cloud_delete(
        run: AsyncMobilerun, package: str | None, name: str, field: str | None
    ) -> None:
        vault = await run.credentials.connect(cast(str, package))
        try:
            await vault.delete(name, field)
        finally:
            await vault.aclose()

    _run(
        FileCredentials.delete,
        cloud_delete,
        local,
        package,
        name,
        field,
    )
    render.success("Credential deleted.")
