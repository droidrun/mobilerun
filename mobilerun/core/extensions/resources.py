"""Compile only the domain objects or bound operations selected by the caller."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Annotated, Any, Literal, cast

from mobilerun_core import ConnectProxyRef, Credentials, Device
from mobilerun_core.domains import (
    Credential,
    DictCredentials,
    FileCredentials,
    Mailbox,
    NotCloudResolvable,
    PhoneNumber,
    Proxy,
    Tasks,
    interface_of,
    ref,
    type_credential,
)
from pydantic import ValidationInfo, ValidatorFunctionWrapHandler, WrapValidator

from mobilerun.core.phone_number.messages import bind_number, wait_for_code
from mobilerun.core.phone_number.messages import messages as sms_messages
from mobilerun.core.proxy.grants import apply
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.context import ContextItem
from mobilerun.utils.codes import wait_for_otp

from .base import Extension
from .functions import tool
from .helpers.resource_interface import InterfaceMethod


async def messages(mailbox: Any) -> list[dict[str, Any]]:
    """List mailbox message metadata without reading bodies."""
    return [
        message.info.model_dump(
            mode="json",
            include={
                "id",
                "mailbox_id",
                "received_at",
                "from_address",
                "subject",
                "preview",
                "has_otp",
            },
        )
        async for message in mailbox.messages.list()
    ]


async def type_field(credential: Any, device: Device, field: str) -> None:
    (
        "Type one field of a saved credential into the focused input. "
        "The field must belong to the chosen credential."
    )
    await type_credential(device, credential, field)


async def run(tasks: Any, device: Device, *, task: str) -> str:
    """Start a task on the current cloud device and return the task ID."""
    target = ref(device)
    if target.kind != "device":
        raise TypeError("Tasks require a cloud device")
    return (await tasks.run(device_id=target.id, task=task)).id


async def status(selection: tuple[Proxy, str]) -> str | None:
    """Read the selected account proxy's cached status, independent of device routing."""
    proxy, identifier = selection
    if proxy.id != identifier:
        raise ExtensionBindError("Selected proxy ID changed")
    return proxy.status


_PROJECTIONS: dict[Callable[..., Any], Callable[..., Any]] = {
    Mailbox.wait_for_otp: wait_for_otp,
    Tasks.run: run,
}
_EXTRA: dict[type, tuple[Callable[..., Any], ...]] = {
    Mailbox: (messages,),
    Credential: (type_field,),
    PhoneNumber: (sms_messages, wait_for_code),
}
_INVALID_EXTENSION = (
    "tools= takes devices, mailboxes and other domain objects, "
    "their methods, or Extension instances. "
    "Use MobilerunAgent from mobilerun-agents to pass your own functions."
    " Pass the extension itself, not one of its methods."
)


def _credential_field(fields_by_id: dict[str, tuple[str, ...]]) -> Any:
    names = tuple(
        dict.fromkeys(field for fields in fields_by_id.values() for field in fields)
    )
    annotation: Any = Literal[names] if names else str

    def validate(
        value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> Any:
        if "id" not in info.data:
            # The id already failed validation. Keep it as the only error.
            return value
        field = handler(value)
        if field not in fields_by_id[info.data["id"]]:
            raise ValueError("Field does not belong to the credential")
        return field

    return Annotated[annotation, WrapValidator(validate)]


def _operation(
    name: str,
    method: InterfaceMethod,
    group: dict[str | None, Callable[..., Any]],
    device: Callable[[], Device],
    *,
    annotations: Mapping[str, Any] = MappingProxyType({}),
) -> Callable[..., Any]:
    parameters = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)]
    if None not in group:
        identifier: Any = Literal[tuple(group)]
        parameters.append(
            inspect.Parameter(
                "id", inspect.Parameter.KEYWORD_ONLY, annotation=identifier
            )
        )
    for parameter in method.exposed:
        parameters.append(
            parameter.replace(
                kind=inspect.Parameter.KEYWORD_ONLY,
                annotation=annotations.get(parameter.name, parameter.annotation),
            )
        )

    async def call(self: Extension, /, **arguments: Any) -> Any:
        operation = group[arguments.pop("id", None)]
        for parameter in method.injected:
            arguments[parameter] = device()
        return await operation(**arguments)

    call.__signature__ = inspect.Signature(parameters, return_annotation=method.returns)  # type: ignore[attr-defined]
    call.__annotations__ = {p.name: p.annotation for p in parameters[1:]} | {
        "return": method.returns
    }
    return tool(name=name, description=method.description)(call)


def is_credential(resource: object) -> bool:
    """Recognize Core credential handles, collections and their bound methods without I/O."""
    item = inspect.unwrap(cast(Any, resource))
    if inspect.ismethod(item):
        item = inspect.unwrap(cast(Any, item.__self__))
    if isinstance(item, (Credentials, DictCredentials, FileCredentials)):
        return True
    try:
        return interface_of(item).cls is Credential
    except TypeError:
        return False


def is_resource(item: object) -> bool:
    """Identify resource inputs that the operator must validate."""
    if inspect.ismethod(item):
        item = item.__self__
    if isinstance(item, Extension):
        return True
    if isinstance(item, partial):
        return item.func is apply
    if isinstance(item, type) or inspect.isfunction(item):
        return False
    try:
        interface_of(item)
    except TypeError:
        return any(
            cls.__module__.partition(".")[0]
            in {"mobilerun_core", "mobilerun_core_local", "mobilerun_sdk"}
            for cls in type(item).__mro__
        )
    return True


def _resource_tools(
    resources: Sequence[Any],
    device: Callable[[], Device],
    select_device: Callable[[Device, str | None], None],
) -> tuple[Extension, tuple[ContextItem, ...], bool]:
    """Group per operation so a bound method never grants its siblings."""
    groups: dict[str, dict[str | None, Callable[..., Any]]] = {}
    methods: dict[str, InterfaceMethod] = {}
    context: dict[tuple[str, str], ContextItem] = {}
    credentials = []
    cloud_native = True
    connect_proxy_ids: set[str] = set()
    for supplied in resources:
        applying = isinstance(supplied, partial)
        if applying:
            if (
                type(supplied) is not partial
                or supplied.func is not apply
                or len(supplied.args) != 1
                or supplied.keywords
            ):
                raise TypeError("Only apply_proxy(proxy) may be supplied as a partial")
            supplied = supplied.args[0]
        bound = inspect.ismethod(supplied)
        item = supplied.__self__ if bound else supplied
        if isinstance(item, (type, Extension)) or inspect.isfunction(item):
            raise TypeError(_INVALID_EXTENSION)
        try:
            interface = interface_of(item)
        except TypeError:
            raise TypeError(_INVALID_EXTENSION) from None
        if applying and (
            bound or isinstance(item, partial) or interface.cls is not Proxy
        ):
            raise TypeError("Expected a Core account proxy")
        kind = interface.kind
        selected = supplied.__name__ if bound else None
        declared = {
            fn.__name__: fn
            for fn in interface.methods
            if not applying
            and fn.__name__ not in {"aclose", "close"}
            and (selected is None or fn.__name__ == selected)
        }
        if selected is not None and (
            not declared or getattr(item, selected, None) != supplied
        ):
            raise TypeError("Method is outside the domain interface")
        if kind == "device" or Device in interface.cls.__mro__:
            cloud_native = False
            select_device(item, selected)
            continue
        if bound or applying or interface.cls is Tasks:
            cloud_native = False
        operations: list[tuple[Callable[..., Any], Callable[..., Any]]] = []
        identifier = None
        if applying:
            identifier = ref(item).id
            connect_proxy_ids.add(identifier)
            operations.append((apply, partial(apply, ConnectProxyRef(identifier))))
            context.setdefault(
                (kind, identifier), ContextItem("extensions", kind, {"id": identifier})
            )
        elif hasattr(item, "id"):
            try:
                identifier = ref(item).id
            except NotCloudResolvable:
                identifier = item.id
            if interface.cls is Credential:
                info = item.info
                package = item.package_name or None
                fields = [f.field_type for f in info.fields]
                credentials.append(
                    (identifier, package, info.credential_name, tuple(fields))
                )
                data = {
                    "package": package,
                    "name": info.credential_name,
                    "fields": fields,
                }
            elif interface.cls is Proxy:
                data = {"status": item.status}
                operations.append((status, partial(status, (item, identifier))))
            else:
                data = {
                    prop: value
                    for prop in interface.properties
                    if isinstance(
                        (value := getattr(item, prop)),
                        (str, int, float, bool, type(None)),
                    )
                }
            context[kind, identifier] = ContextItem(
                "extensions", kind, {"id": identifier, **data}
            )

        if interface.cls is PhoneNumber:
            if identifier is None:
                raise TypeError("Expected a phone number ID")
            item = bind_number(item, identifier)
        for key, fn in declared.items():
            if projection := _PROJECTIONS.get(fn):
                operations.append((projection, partial(projection, item)))
            else:
                operations.append((fn, getattr(item, key)))
        if not applying and not bound:
            for extra in _EXTRA.get(interface.cls, ()):
                operations.append((extra, partial(extra, item)))
        for definition, operation in operations:
            name = f"{kind}_{definition.__name__}"
            if name not in methods:
                try:
                    methods[name] = InterfaceMethod.of(
                        definition, timestamps=interface.cls is PhoneNumber
                    )
                except TypeError:
                    if bound or len(operations) == 1:
                        raise
                    continue
            group = groups.setdefault(name, {})
            if identifier in group:
                if identifier is None:
                    raise ValueError(f"Duplicate {kind} collection for {name}")
                raise ValueError(f"Duplicate {kind} id {identifier!r}")
            group[identifier] = operation
    namespace = Extension(name="extensions")
    namespace._connect_proxy_ids = frozenset(connect_proxy_ids)
    namespace._grant_ids = tuple((name, tuple(group)) for name, group in groups.items())
    namespace.cloud_native = cloud_native
    namespace._short_tool_names = True
    namespace._credential_refs = tuple(credentials)
    namespace._resource_device = device
    fields_by_id = {
        cast(str, identifier): fields for identifier, _, _, fields in credentials
    }
    for name, group in groups.items():
        annotations = {}
        if name == f"credential_{type_field.__name__}":
            annotations["field"] = _credential_field(
                {
                    identifier: fields
                    for identifier, fields in fields_by_id.items()
                    if identifier in group
                }
            )
        operation = _operation(
            name, methods[name], group, device, annotations=annotations
        )
        setattr(namespace, name, operation)
    return namespace, tuple(context.values()), any(m.injected for m in methods.values())
