"""Compile only the domain objects or bound operations selected by the caller."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Literal

from mobilerun_core import ConnectProxyRef, Device
from mobilerun_core.domains import (
    Credential,
    Interface,
    Mailbox,
    NotCloudResolvable,
    PhoneNumber,
    Proxy,
    Tasks,
    interface_of,
    ref,
    type_credential,
)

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
    """Type one field into the focused input of ``device``."""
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
    "extensions= takes devices, mailboxes and other domain objects, "
    "their methods, or Extension instances. Pass your own functions in tools=."
)


def _operation(
    name: str,
    method: InterfaceMethod,
    group: dict[str | None, Callable[..., Any]],
    device: Callable[[], Device],
) -> Callable[..., Any]:
    parameters = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)]
    if None not in group:
        identifier: Any = Literal[tuple(group)]
        parameters.append(
            inspect.Parameter(
                "id", inspect.Parameter.KEYWORD_ONLY, annotation=identifier
            )
        )
    parameters.extend(
        p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in method.exposed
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


def _resource_selection(
    supplied: Any,
) -> tuple[Any, Interface, bool, str | None, dict[str, Callable[..., Any]]]:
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
    if isinstance(item, type) or inspect.isfunction(item):
        raise TypeError(_INVALID_EXTENSION)
    try:
        interface = interface_of(item)
    except TypeError:
        raise TypeError(_INVALID_EXTENSION) from None
    if applying and (bound or isinstance(item, partial) or interface.cls is not Proxy):
        raise TypeError("Expected a Core account proxy")
    selected = supplied.__name__ if bound else None
    declared: dict[str, Callable[..., Any]] = {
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
    return item, interface, applying, selected, declared


def is_selectable(item: object) -> bool:
    """Return whether an item is an extension or a selectable domain grant."""
    try:
        if isinstance(item, Extension):
            return True
        _, interface, _, selected, _ = _resource_selection(item)
        if selected is not None and (
            interface.kind == "device" or Device in interface.cls.__mro__
        ):
            from mobilerun.core.operator.bindings import NATIVE_NAMES

            return selected in NATIVE_NAMES
    except Exception:
        return False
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
        item, interface, applying, selected, declared = _resource_selection(supplied)
        kind = interface.kind
        bound = selected is not None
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
    for name, group in groups.items():
        setattr(namespace, name, _operation(name, methods[name], group, device))
    return namespace, tuple(context.values()), any(m.injected for m in methods.values())
