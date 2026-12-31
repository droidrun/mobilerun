"""Operators expose only the domain operations selected by the caller."""

from datetime import datetime
from typing import ClassVar, Literal, Protocol

import pytest
from mobilerun_core import Device, Mailbox, PhoneNumber, PhoneNumbers
from mobilerun_core.domains import (
    Resource,
)
from mobilerun_core.domains.cloud import CloudClient
from mobilerun_core.testing import FakeCredential, FakeDevice, FakeDevices, FakeMailbox
from mobilerun_sdk import AsyncConnectProxy

from mobilerun.core.extensions import (
    Extension,
    ToolArgumentsError,
    ToolInvocationError,
    is_resource,
    tool_methods,
)
from mobilerun.core.operator import Operator
from mobilerun.core.proxy import apply_proxy
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.context import ContextItem
from tests.support.devices import fake_device

OPTIONAL_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}


def resources():
    return [
        FakeMailbox("a@example.test", id="mail-1"),
        FakeMailbox("b@example.test", id="mail-2"),
        FakeCredential("com.a", "work", ["user", "password"], id="cred-1"),
        FakeCredential("com.b", "home", ["password"], id="cred-2"),
        FakeCredential("com.c", "play", ["token"], id="cred-3"),
    ]


def tools_of(extension):
    return {tool.name: tool for tool in extension.tools()}


class Foreign:
    def method(self):
        pass


class ClosableMailbox(FakeMailbox):
    async def aclose(self):
        pass


@pytest.mark.parametrize(
    ("make_item", "expected"),
    [
        pytest.param(fake_device, True, id="device"),
        pytest.param(lambda: fake_device().tap, True, id="device-action"),
        pytest.param(lambda: fake_device().observe, True, id="device-observation"),
        pytest.param(
            lambda: FakeDevice.build().screenshot_bytes, True, id="device-screenshot"
        ),
        pytest.param(FakeMailbox, True, id="mailbox"),
        pytest.param(lambda: FakeMailbox().wait_for_otp, True, id="mailbox-method"),
        pytest.param(lambda: (FakeMailbox(), "messages"), True, id="named-grant"),
        pytest.param(lambda: ClosableMailbox().aclose, True, id="mailbox-close"),
        pytest.param(Extension, True, id="extension"),
        pytest.param(lambda: Extension().context, True, id="extension-method"),
        pytest.param(lambda: FakeDevices().get, True, id="collection-method"),
        pytest.param(
            lambda: apply_proxy(AsyncConnectProxy(None, "proxy")),
            True,
            id="apply-proxy",
        ),
        pytest.param(lambda: FakeMailbox, False, id="class"),
        pytest.param(lambda: resources, False, id="function"),
        pytest.param(lambda: Foreign().method, False, id="foreign-method"),
        pytest.param(object, False, id="foreign-object"),
    ],
)
def test_is_resource(make_item, expected):
    assert is_resource(make_item()) is expected


def test_operator_rejects_screenshot_as_an_extension():
    phone = FakeDevice.build()
    with pytest.raises(TypeError, match="Method is outside the native action set"):
        Operator(tools=[phone.screenshot_bytes])


def test_two_mailboxes_and_three_credentials_give_exactly_three_tools():
    tools = tools_of(Operator(tools=resources()))
    assert {name: tool.input_schema for name, tool in tools.items()} == {
        "mailbox_wait_for_otp": {
            "additionalProperties": False,
            "properties": {
                "id": {"enum": ["mail-1", "mail-2"], "title": "Id", "type": "string"},
                "sender": {**OPTIONAL_STRING, "title": "Sender"},
                "timeout": {"default": 120, "title": "Timeout", "type": "number"},
            },
            "required": ["id"],
            "title": "mailbox_wait_for_otp",
            "type": "object",
        },
        "mailbox_messages": {
            "additionalProperties": False,
            "properties": {
                "id": {"enum": ["mail-1", "mail-2"], "title": "Id", "type": "string"},
            },
            "required": ["id"],
            "title": "mailbox_messages",
            "type": "object",
        },
        "credential_type_field": {
            "additionalProperties": False,
            "properties": {
                "id": {
                    "enum": ["cred-1", "cred-2", "cred-3"],
                    "title": "Id",
                    "type": "string",
                },
                "field": {
                    "enum": ["user", "password", "token"],
                    "title": "Field",
                    "type": "string",
                },
            },
            "required": ["id", "field"],
            "title": "credential_type_field",
            "type": "object",
        },
    }
    assert tools["credential_type_field"].description == (
        "Type one field of a saved credential into the focused input. "
        "The field must belong to the chosen credential."
    )


def test_tool_methods_rejects_domain_without_compilable_methods():
    class Needy(Resource, Protocol):
        kind: ClassVar[Literal["needy"]] = "needy"

        async def close(self) -> None: ...

        async def ask(self, when: datetime) -> str: ...

    with pytest.raises(TypeError, match="Needy has no resource tools"):
        tool_methods(Needy)


def test_tool_methods_rejects_device():
    with pytest.raises(TypeError, match="Device has no resource tools"):
        tool_methods(Device)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("domain", "names", "tools"),
    [
        (
            Mailbox,
            ("wait_for_otp", "messages"),
            ("mailbox_wait_for_otp", "mailbox_messages"),
        ),
        (
            PhoneNumber,
            ("messages", "wait_for_code"),
            ("phone_number_messages", "phone_number_wait_for_code"),
        ),
    ],
)
async def test_tool_methods_match_compiled_tools(domain, names, tools):
    async with CloudClient(
        api_key="offline", base_url="https://example.invalid"
    ) as client:
        handles = {
            Mailbox: FakeMailbox(),
            PhoneNumber: PhoneNumbers(client=client).from_id("line"),
        }
        compiled = tuple(tools_of(Operator(tools=[handles[domain]])))
    assert tool_methods(domain) == names
    assert compiled == tools


@pytest.mark.anyio
async def test_named_mailbox_messages_grant_only_exposes_messages():
    mailbox = FakeMailbox(id="mail-1")
    tools = tools_of(Operator(tools=[(mailbox, "messages")]))
    assert list(tools) == ["mailbox_messages"]
    assert await tools["mailbox_messages"].invoke({"id": "mail-1"}) == []


@pytest.mark.anyio
async def test_named_phone_number_code_grant_only_exposes_wait_for_code():
    async with CloudClient(
        api_key="offline", base_url="https://example.invalid"
    ) as client:
        number = PhoneNumbers(client=client).from_id("line")
        tools = tools_of(Operator(tools=[(number, "wait_for_code")]))
    assert list(tools) == ["phone_number_wait_for_code"]
    assert (
        tools["phone_number_wait_for_code"].input_schema["properties"]["id"]["const"]
        == "line"
    )


def test_named_grants_group_only_ids_that_share_a_method():
    first = FakeMailbox(id="mail-1")
    second = FakeMailbox(id="mail-2")
    third = FakeMailbox(id="mail-3")
    tools = tools_of(
        Operator(
            tools=[(first, "messages"), (second, "wait_for_otp"), (third, "messages")]
        )
    )
    assert set(tools) == {"mailbox_messages", "mailbox_wait_for_otp"}
    assert tools["mailbox_messages"].input_schema["properties"]["id"]["enum"] == [
        "mail-1",
        "mail-3",
    ]
    assert (
        tools["mailbox_wait_for_otp"].input_schema["properties"]["id"]["const"]
        == "mail-2"
    )


def test_named_grant_rejects_method_outside_the_domain():
    with pytest.raises(
        TypeError, match="'wait_for_code' is outside the domain interface tools"
    ):
        Operator(tools=[(FakeMailbox(), "wait_for_code")])


def test_credential_with_one_field_uses_const():
    credential = FakeCredential("app", "work", ["password"])
    (tool,) = Operator(tools=[credential]).tools()
    assert tool.input_schema["properties"]["field"] == {
        "const": "password",
        "title": "Field",
        "type": "string",
    }


def test_credential_without_fields_compiles_with_a_string_schema():
    credential = FakeCredential("app", "work", [], id="empty")
    (tool,) = Operator(tools=[credential]).tools()
    assert tool.input_schema["properties"]["field"] == {
        "title": "Field",
        "type": "string",
    }
    with pytest.raises(ToolArgumentsError):
        tool.validate_arguments({"id": "empty", "field": "password"})


@pytest.mark.anyio
async def test_credential_field_must_belong_to_chosen_credential():
    items = resources()
    operator = Operator(tools=items)
    operator.preflight(fake_device())
    tool = tools_of(operator)["credential_type_field"]
    with pytest.raises(ToolArgumentsError):
        await tool.invoke({"id": "cred-1", "field": "token"})
    assert [item.typed for item in items[2:]] == [[], [], []]
    assert tool.validate_arguments({"id": "cred-3", "field": "token"}).field == "token"


@pytest.mark.anyio
async def test_type_field_goes_to_exactly_that_credential_with_the_agent_device():
    from tests.support.devices import FakeDriver

    device = fake_device(
        driver=FakeDriver(
            ui_tree={
                "phone_state": {"packageName": "com.b"},
                "a11y_tree": [
                    {
                        "className": "android.widget.EditText",
                        "isEditable": True,
                        "isFocused": True,
                        "boundsInScreen": {
                            "left": 0,
                            "top": 0,
                            "right": 10,
                            "bottom": 10,
                        },
                    }
                ],
            }
        )
    )
    items = resources()
    operator = Operator(tools=items)
    operator.preflight(device)
    tool = tools_of(operator)["credential_type_field"]
    assert await tool.invoke({"id": "cred-2", "field": "password"}) is None
    assert [item.typed for item in items[2:]] == [
        [],
        [("com.b", "home", "password")],
        [],
    ]


@pytest.mark.anyio
async def test_a_mailbox_call_returns_the_code_of_the_chosen_mailbox():
    items = [
        FakeMailbox(id="mail-1", codes=["111111"]),
        FakeMailbox("b@example.test", ["222222"], id="mail-2"),
    ]
    tool = tools_of(Operator(tools=items))["mailbox_wait_for_otp"]
    assert await tool.invoke({"id": "mail-2", "sender": "Example"}) == "222222"
    assert items[1].waits[0]["sender"] == "Example"
    assert not items[0].waits


@pytest.mark.anyio
async def test_messages_only_expose_selected_mailbox_metadata():
    from mobilerun_sdk.types.mailboxes.message_list_response import Item

    row = Item.construct(
        id="msg",
        subject="Welcome",
        body="body-canary",
        fromAddress="sender",
        mailboxId="fake-mailbox",
        preview="preview",
        hasOtp=False,
        receivedAt="2026-01-01T00:00:00Z",
    )
    box = FakeMailbox(messages=[row])
    other = FakeMailbox(id="other")
    tool = tools_of(Operator(tools=[box, other.wait_for_otp]))["mailbox_messages"]
    assert await tool.invoke({"id": box.id}) == [
        {
            "id": "msg",
            "subject": "Welcome",
            "from_address": "sender",
            "mailbox_id": box.id,
            "preview": "preview",
            "has_otp": False,
            "received_at": "2026-01-01T00:00:00Z",
        }
    ]
    with pytest.raises(ToolArgumentsError):
        await tool.invoke({"id": other.id})


@pytest.mark.anyio
async def test_unknown_id_is_a_tool_error_and_nothing_is_called():
    items = resources()
    extension = Operator(tools=items)
    tool = tools_of(extension)["credential_type_field"]
    with pytest.raises(ToolArgumentsError):
        await tool.invoke({"id": "cred-9", "field": "password"})
    assert [item.typed for item in items[2:]] == [[], [], []]


@pytest.mark.anyio
async def test_context_has_metadata_and_no_values():
    context = await Operator(tools=resources()[1:4]).context()
    assert context == (
        ContextItem(
            "extensions", "mailbox", {"id": "mail-2", "address": "b@example.test"}
        ),
        ContextItem(
            "extensions",
            "credential",
            {
                "id": "cred-1",
                "package": "com.a",
                "name": "work",
                "fields": ["user", "password"],
            },
        ),
        ContextItem(
            "extensions",
            "credential",
            {
                "id": "cred-2",
                "package": "com.b",
                "name": "home",
                "fields": ["password"],
            },
        ),
    )


@pytest.mark.anyio
async def test_bound_method_only_grants_one_operation():
    box = FakeMailbox(codes=["123456"])
    tools = tools_of(Operator(tools=[box.wait_for_otp]))
    assert list(tools) == ["mailbox_wait_for_otp"]
    (compiled,) = tools.values()
    model = type(compiled.validate_arguments({"id": box.id}))
    assert model.model_json_schema() == compiled.input_schema
    assert await tools["mailbox_wait_for_otp"].invoke({"id": box.id}) == "123456"
    from mobilerun_sdk import omit

    assert box.waits == [{"sender": omit, "after": omit, "timeout": 120}]
    with pytest.raises(TypeError):
        Operator(tools=[FakeMailbox.wait_for_otp])


def _actions(operator, phone, names=None):
    return list(operator.bound_actions(phone, native_names=names, wait_duration=0))


STANDARD_ACTIONS = [
    "tap",
    "tap_element",
    "swipe",
    "type",
    "key",
    "wait",
    "start_app",
    "list_apps",
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("select", "expected"),
    [
        pytest.param(lambda phone: None, STANDARD_ACTIONS, id="omitted"),
        pytest.param(lambda phone: [], STANDARD_ACTIONS, id="empty-list"),
        pytest.param(lambda phone: (), STANDARD_ACTIONS, id="empty-tuple"),
        pytest.param(lambda phone: [Extension()], STANDARD_ACTIONS, id="extension"),
        pytest.param(lambda phone: [phone.tap], ["tap"], id="device-action"),
        pytest.param(lambda phone: [FakeMailbox()], STANDARD_ACTIONS, id="mailbox"),
        pytest.param(
            lambda phone: [FakeCredential("com.example", "login", ["password"])],
            STANDARD_ACTIONS,
            id="credential",
        ),
        pytest.param(
            lambda phone: [FakeMailbox(), phone.tap], ["tap"], id="mailbox-and-tap"
        ),
    ],
)
async def test_native_defaults_follow_domain_selection(select, expected, monkeypatch):
    async with FakeDevice.build() as phone:
        supports = phone.supports
        monkeypatch.setattr(
            phone, "supports", lambda name: name == "type_secret" or supports(name)
        )
        operator = Operator(tools=select(phone))
        operator.preflight(phone)
        assert [action.name for action in _actions(operator, phone)] == expected


def test_mixed_extensions_keep_only_selected_grants_on_copy():
    from copy import copy

    phone = fake_device()
    custom = Extension(name="ordinary")
    original = Operator(tools=[custom, FakeMailbox().wait_for_otp, phone.tap])
    clone = copy(original)
    clone.preflight(phone)
    assert clone.extensions[0] is custom
    assert [action.name for action in _actions(clone, phone)] == ["tap"]
    assert [tool.canonical_name for tool in clone.tools()] == [
        "extensions.mailbox_wait_for_otp"
    ]


def test_operator_rejects_retired_selection_keyword():
    from mobilerun.core.operator.cloud import CloudAgentOperator
    from mobilerun.macro import MacroOperator

    with pytest.raises(TypeError, match="resources"):
        Operator(resources=[])
    with pytest.raises(TypeError, match="resources"):
        CloudAgentOperator(resources=[])
    with pytest.raises(TypeError, match="resources"):
        MacroOperator(resources=[])


def test_device_selections_use_only_supported_native_actions():
    from mobilerun.core.operator.bindings import NATIVE_NAMES

    phone = fake_device()
    for resources, expected in [
        ([phone], [name for name in NATIVE_NAMES if phone.supports(name)]),
        ([phone.tap], ["tap"]),
        ([phone.tap, phone.tap], ["tap"]),
    ]:
        operator = Operator(tools=resources)
        operator.preflight(phone)
        assert not operator.tools()
        assert [action.name for action in _actions(operator, phone)] == expected


def test_native_defaults_and_union_preserve_explicit_empty_choices():
    from mobilerun.core.operator.bindings import NATIVE_NAMES
    from tests.support.devices import FakeDriver

    phone = fake_device()
    operator = Operator(tools=[Extension(name="ordinary")])
    operator.preflight(phone)
    assert [a.name for a in _actions(operator, phone)] == [
        n for n in NATIVE_NAMES if phone.supports(n)
    ]
    assert not _actions(operator, phone, [])
    mixed = Operator(tools=[phone.tap, FakeMailbox().wait_for_otp])
    mixed.preflight(phone)
    assert list(tools_of(mixed)) == ["mailbox_wait_for_otp"]
    assert [a.name for a in _actions(mixed, phone, ["wait"])] == ["tap", "wait"]
    assert [a.name for a in _actions(mixed, phone, ["wait", "tap", "observe"])] == [
        "tap",
        "wait",
    ]
    unsupported = fake_device(driver=FakeDriver(supported=()))
    selected = Operator(tools=[unsupported.tap])
    selected.preflight(unsupported)
    assert not _actions(selected, unsupported)


@pytest.mark.anyio
async def test_selected_link_still_checks_url_and_exact_handle():
    from mobilerun.core.operator.bindings import InvalidOperation
    from tests.support.devices import FakeDriver

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone, fake_device() as other:
        assert phone.id == other.id
        with pytest.raises(ExtensionBindError):
            Operator(tools=[phone.tap, other.wait])
        operator = Operator(tools=[phone.open_deep_link])
        with pytest.raises(ExtensionBindError):
            _actions(operator, phone)
        with pytest.raises(ExtensionBindError):
            operator.preflight(other)
        operator.preflight(phone)
        with pytest.raises(ExtensionBindError):
            _actions(operator, other)
        (link,) = _actions(operator, phone)
        with pytest.raises(InvalidOperation):
            await link.invoke({"deep_link": "file://example.org/outside"}, None)
        assert not driver.calls


@pytest.mark.parametrize(
    "operation",
    [
        "push_file",
        "install_app",
        "aclose",
        "type_secret",
        "set_proxy",
        "observe",
        "ui",
        "screenshot_bytes",
        "execute_script",
        "uninstall_app",
    ],
)
def test_unsafe_bound_device_operation_is_refused(operation):
    with pytest.raises(TypeError):
        Operator(tools=[getattr(fake_device(), operation)])


class Greeter(Resource, Protocol):
    """A test-local interface the framework has never seen."""

    kind: ClassVar[Literal["greeter"]] = "greeter"

    @property
    def id(self) -> str: ...

    @property
    def language(self) -> str: ...

    async def greet(
        self,
        name: str,
        *,
        shout: bool = False,
        since: datetime | None = None,
        device: Device | None = None,
    ) -> str:
        """Greet someone."""
        ...


class Polite(Greeter):
    def __init__(self, id):
        self._id = id
        self.received = None

    @property
    def id(self):
        return self._id

    @property
    def language(self):
        return "en"

    async def greet(self, name, *, shout=False, since=None, device=None):
        self.received = (name, shout, since, device)
        return f"hello {name}"


@pytest.mark.anyio
async def test_a_new_interface_becomes_tools_and_context_without_framework_edits():
    greeter = Polite("g-1")
    extension = Operator(tools=[greeter])
    tool = tools_of(extension)["greeter_greet"]
    assert tool.description == "Greet someone."
    assert tool.input_schema == {
        "additionalProperties": False,
        "properties": {
            "id": {"const": "g-1", "title": "Id", "type": "string"},
            "name": {"title": "Name", "type": "string"},
            "shout": {"default": False, "title": "Shout", "type": "boolean"},
        },
        "required": ["id", "name"],
        "title": "greeter_greet",
        "type": "object",
    }
    assert await tool.invoke({"id": "g-1", "name": "Ada"}) == "hello Ada"
    assert greeter.received == ("Ada", False, None, None)
    assert await extension.context() == (
        ContextItem("extensions", "greeter", {"id": "g-1", "language": "en"}),
    )


def test_a_hidden_parameter_without_a_default_is_refused():
    class Needy(Resource, Protocol):
        kind: ClassVar[Literal["needy"]] = "needy"

        @property
        def id(self) -> str: ...

        async def ask(self, when: datetime) -> str: ...

    class Impl(Needy):
        id = "n-1"

    with pytest.raises(TypeError, match="parameter 'when'"):
        Operator(tools=[Impl()])


@pytest.mark.parametrize(
    "invalid",
    [object(), lambda: None, Extension().context, FakeDevices().get],
    ids=["object", "function", "extension-method", "collection-method"],
)
def test_invalid_extension_explains_where_to_pass_functions(invalid):
    with pytest.raises(TypeError) as failure:
        Operator(tools=[invalid])
    assert str(failure.value) == (
        "tools= takes devices, mailboxes and other domain objects, "
        "their methods, or Extension instances. "
        "Use MobilerunAgent from mobilerun-agents to pass your own functions."
        " Pass the extension itself, not one of its methods."
    )


@pytest.mark.anyio
async def test_a_caller_override_is_called_and_the_schema_stays_the_interface():
    class Mine(Polite):
        async def greet(self, name, **options):
            return "custom " + name

    tool = tools_of(Operator(tools=[Mine("g")]))["greeter_greet"]
    assert await tool.invoke({"id": "g", "name": "Ada"}) == "custom Ada"
    assert set(tool.input_schema["properties"]) == {"id", "name", "shout"}


@pytest.mark.anyio
async def test_a_typing_extension_stays_on_its_first_device():
    first, second = fake_device(), fake_device()
    extension = Operator(tools=resources()[2:])
    extension.preflight(first)
    extension.preflight(first)
    assert extension._bound_device() is first
    with pytest.raises(ExtensionBindError, match="different device"):
        extension.preflight(second)


def test_an_operator_receives_tools_directly():
    custom = Extension(name="custom")
    operator = Operator(tools=[custom, *resources()])
    assert operator.extensions[0] is custom
    assert [e.name for e in operator.extensions] == ["custom", "extensions"]
    assert [tool.name for tool in operator.tools()] == [
        "mailbox_wait_for_otp",
        "mailbox_messages",
        "credential_type_field",
    ]


def test_two_resources_of_one_kind_with_the_same_id_are_refused():
    twins = [FakeMailbox(id="mail-1"), FakeMailbox("b@example.test", id="mail-1")]
    with pytest.raises(ValueError, match="Duplicate mailbox id 'mail-1'"):
        Operator(tools=twins)


@pytest.mark.anyio
async def test_a_core_file_credential_types_locally_and_is_refused_by_a_cloud_task(
    tmp_path,
):
    from types import SimpleNamespace
    from typing import cast
    from unittest.mock import AsyncMock

    from mobilerun_core import DeviceInfo
    from mobilerun_core.domains import FileCredentials
    from mobilerun_sdk import AsyncMobilerun

    from mobilerun.core.operator.cloud import CloudAgentOperator
    from mobilerun.errors import OperatorNotSupported
    from tests.support.devices import FakeDriver

    path = tmp_path / "credentials.yaml"
    path.write_text("app:\n  work:\n    password: file-canary\n")
    path.chmod(0o600)
    credential = await FileCredentials(path).get("app/work")
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "app"},
            "a11y_tree": [
                {
                    "className": "android.widget.EditText",
                    "isEditable": True,
                    "isFocused": True,
                    "boundsInScreen": {"left": 0, "top": 0, "right": 10, "bottom": 10},
                }
            ],
        }
    )
    async with fake_device(driver=driver) as device:
        extension = Operator(tools=[credential])
        extension.preflight(device)
        tool = tools_of(extension)["credential_type_field"]
        assert await tool.invoke({"id": "app/work", "field": "password"}) is None
    assert ("input_text", ("file-canary",)) in [
        (name, args) for name, args, _ in driver.calls
    ]

    tasks = AsyncMock()
    phone = SimpleNamespace(
        id="phone",
        device_id="phone",
        info=lambda: DeviceInfo("phone", "cloud"),
    )
    operator = CloudAgentOperator(
        client=cast(AsyncMobilerun, SimpleNamespace(tasks=tasks)),
        tools=[credential],
    )
    with pytest.raises(OperatorNotSupported, match="non-cloud-native"):
        await operator.do(cast(Device, phone), "go")
    tasks.run.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("package", "field", "error", "code"),
    [
        ("other", "password", ToolInvocationError, "SecretInputRejected"),
        ("app", "absent", ToolArgumentsError, None),
    ],
)
async def test_credential_denial_never_types(package, field, error, code):
    from tests.support.devices import FakeDriver

    credential = FakeCredential("app", "work", ["password"], id="cred")
    driver = FakeDriver(
        ui_tree={"phone_state": {"packageName": package}, "a11y_tree": []}
    )
    async with fake_device(driver=driver) as phone:
        operator = Operator(tools=[credential])
        operator.preflight(phone)
        with pytest.raises(error) as caught:
            await tools_of(operator)["credential_type_field"].invoke(
                {"id": "cred", "field": field}
            )
    assert getattr(caught.value, "code", None) == code
    assert caught.value.__context__ is None
    assert not credential.typed
    assert all(name != "input_text" for name, *_ in driver.calls)


@pytest.mark.anyio
@pytest.mark.parametrize("bound", [False, True])
async def test_task_collection_runs_only_the_declared_operation(bound, monkeypatch):
    import json

    import httpx
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.sdk import AsyncTaskManager

    requests = []

    def respond(request):
        requests.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"id": "task-1", "streamUrl": "private-canary"})

    async with AsyncMobilerun(
        api_key="offline",
        base_url="https://example.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        tasks = AsyncTaskManager(client)
        operator = Operator(tools=[tasks.run if bound else tasks])
        assert await operator.context() == ()
        tools = tools_of(operator)
        assert list(tools) == ["tasks_run"]
        tool = tools["tasks_run"]
        assert tool.input_schema["required"] == ["task"]
        assert list(tool.input_schema["properties"]) == ["task"]
        args = {"task": "read screen"}
        with pytest.raises(ToolInvocationError) as caught:
            await tool.invoke(args)
        assert caught.value.code == "ExtensionBindError"
        phone = _cloud_phone(monkeypatch, "phone")
        operator.preflight(phone)
        for key in (
            "device_id",
            "deviceId",
            "id",
            "target",
            "extra_headers",
            "extra_body",
        ):
            with pytest.raises(ToolArgumentsError):
                await tool.invoke({**args, key: "foreign"})
        assert not requests
        assert await tool.invoke(args) == "task-1"
        assert requests == [
            ("POST", "/v1/tasks", {"deviceId": "phone", "task": "read screen"})
        ]


def test_task_collection_rejects_ambiguous_dispatch_and_non_interface_methods():
    from mobilerun_core.testing import FakeTasks

    tasks = FakeTasks()
    with pytest.raises(TypeError, match="outside the domain interface"):
        Operator(tools=[tasks.get])
    with pytest.raises(ValueError, match="Duplicate tasks"):
        Operator(tools=[tasks, FakeTasks().run])


def test_close_is_never_an_agent_operation():
    class Borrowed:
        kind = "borrowed"
        id = "ref"

        async def close(self) -> None:
            pytest.fail("caller owns the handle")

    item = Borrowed()
    assert not Operator(tools=[item]).tools()
    with pytest.raises(TypeError):
        Operator(tools=[item.close])


def test_extensions_namespace_cannot_shadow_caller_extension():
    with pytest.raises(ValueError, match="Duplicate extensions"):
        Operator(tools=[Extension(name="extensions"), *resources()])


def test_classic_extension_keeps_its_custom_namespace():
    from mobilerun.core.extensions import tool

    class Custom(Extension):
        @tool
        async def ping(self) -> str:
            return "pong"

    custom = Custom(name="resources")
    operator = Operator(tools=[custom])
    assert operator.extensions == (custom,)
    (operation,) = operator.tools()
    assert operation.name == operation.canonical_name == "resources.ping"


@pytest.mark.anyio
@pytest.mark.functions
async def test_functions_bound_mailbox_preserves_exact_tool_selection():
    from mobilerun_functions._internal.bindings import bind
    from mobilerun_functions._internal.common import LoopOwner

    box = bind(FakeMailbox(id="bound", codes=["123456"]), LoopOwner())
    whole = Operator(tools=[box]).tools()
    selected = Operator(tools=[box.wait_for_otp]).tools()
    otp = ("mailbox_wait_for_otp", "extensions.mailbox_wait_for_otp")
    assert [(t.name, t.canonical_name) for t in whole] == [
        otp,
        ("mailbox_messages", "extensions.mailbox_messages"),
    ]
    assert [(t.name, t.canonical_name) for t in selected] == [otp]
    assert await selected[0].invoke({"id": "bound"}) == "123456"


def _cloud_phone(monkeypatch, identifier):
    from dataclasses import replace

    from tests.support.devices import FakeDriver

    phone = fake_device(driver=FakeDriver(device_id=identifier))
    monkeypatch.setattr(phone, "cloud_resolvable", True)
    metadata = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(phone, "info", lambda: metadata)
    return phone


@pytest.mark.anyio
async def test_tasks_refuse_local_handles_and_copies_bind_independently(monkeypatch):
    from copy import copy

    from mobilerun_core.testing import FakeTasks

    tasks = FakeTasks()
    local = Operator(tools=[tasks])
    local.preflight(fake_device())
    with pytest.raises(ToolInvocationError) as caught:
        await local.tools()[0].invoke({"task": "go"})
    assert caught.value.code == "NotCloudResolvable"
    original = Operator(tools=[tasks.run])
    original.preflight(_cloud_phone(monkeypatch, "first"))
    cloned = copy(original)
    with pytest.raises(ToolInvocationError) as unbound:
        await cloned.tools()[0].invoke({"task": "go"})
    assert unbound.value.code == "ExtensionBindError"
    assert not tasks.calls
    cloned.preflight(_cloud_phone(monkeypatch, "second"))
    for operator in (cloned, original):
        await operator.tools()[0].invoke({"task": "go"})
    assert tasks.calls == [
        {"device_id": "second", "task": "go"},
        {"device_id": "first", "task": "go"},
    ]


@pytest.mark.anyio
async def test_task_replay_requires_preflight_on_the_same_handle(monkeypatch):
    from mobilerun_core.testing import FakeTasks

    from mobilerun.macro import MacroPlayer, MacroPreflightError, MacroStep

    tasks = FakeTasks()
    phone = _cloud_phone(monkeypatch, "same")
    other = _cloud_phone(monkeypatch, "same")
    operator = Operator(tools=[tasks])

    def step(**kwargs):
        return MacroStep(
            schema_version=3,
            i=1,
            action="extension_call",
            args={
                "name": "extensions.tasks_run",
                "arguments": {"task": "go", **kwargs},
            },
        )

    player = MacroPlayer(phone, extensions=operator.extensions)
    with pytest.raises(MacroPreflightError):
        await player.play_step(step())
    operator.preflight(phone)
    with pytest.raises(MacroPreflightError):
        await MacroPlayer(other, extensions=operator.extensions).play_step(step())
    with pytest.raises(MacroPreflightError):
        await player.play_step(step(device_id="foreign"))
    assert not tasks.calls
    await player.play_step(step())
    assert tasks.calls == [{"device_id": "same", "task": "go"}]


def test_cloud_operator_rejects_local_action_and_nested_task_grants(monkeypatch):
    from mobilerun_core.testing import FakeTasks

    from mobilerun.core.operator.cloud import CloudAgentOperator
    from mobilerun.errors import OperatorNotSupported

    phone = _cloud_phone(monkeypatch, "phone")
    for resource in (phone, phone.tap, FakeTasks(), FakeTasks().run):
        with pytest.raises(OperatorNotSupported, match="non-cloud-native"):
            CloudAgentOperator(tools=[resource]).preflight(phone)


def test_resource_sends_stay_blocked_with_device_and_task_grants():
    from mobilerun_core.testing import FakeTasks

    class Number(Resource, Protocol):
        kind: ClassVar[str] = "phone_number"

        async def send(self, to: str, text: str) -> str: ...

    class LocalNumber(Number):
        id = "number"

        async def send(self, to: str, text: str) -> str:
            raise AssertionError("Unexpected send")

    phone = fake_device()
    for extra in ([], [phone.tap], [FakeTasks()]):
        operator = Operator(tools=[LocalNumber(), *extra])
        operator.preflight(phone)
        send = tools_of(operator)["phone_number_send"]
        assert send.canonical_name == "extensions.phone_number_send"
        blocked = operator.blocked_sends()
        assert isinstance(blocked, frozenset)
        assert blocked == {
            send.canonical_name,
            "extensions.send",
            "extensions.mailbox_send",
        }


def test_blocked_sends_include_inherited_aliases():
    from mobilerun.core.extensions import tool

    class Sender(Extension):
        @tool(name="deliver")
        async def send(self, text: str) -> None:
            """Send a message."""

    class Hosted(Sender):
        cloud_native = True

    operator = Operator(
        tools=[
            Sender(name="local"),
            Hosted(name="hosted"),
        ]
    )
    blocked = operator.blocked_sends()
    assert {"hosted.deliver", "hosted.send"} <= blocked
    assert not any(name.startswith("local.") for name in blocked)


@pytest.mark.anyio
async def test_is_credential_recognizes_local_handles_and_collections(tmp_path):
    from mobilerun_core.domains import DictCredentials, FileCredential, FileCredentials

    from mobilerun.core.extensions import is_credential

    held = DictCredentials({"login": "fixture"})
    file = FileCredentials(tmp_path / "private.yaml")
    assert is_credential(held)
    assert is_credential(await held.get("/login"))
    assert is_credential(held.get)
    assert is_credential(file)
    assert is_credential(file.list)
    assert is_credential(
        FileCredential(tmp_path / "private.yaml", "app", "login", ["password"])
    )


def test_is_credential_recognizes_cloud_handles_and_collections():
    from mobilerun_core import Credentials
    from mobilerun_sdk.sdk import AsyncCredential

    from mobilerun.core.extensions import is_credential

    collection = Credentials(client=object())
    login = AsyncCredential(None, "app", "login")
    assert is_credential(collection)
    assert is_credential(collection.get)
    assert is_credential(login)
    assert is_credential(login.update)


def test_is_credential_excludes_noncredential_grants():
    from mobilerun_sdk import AsyncPhoneNumber

    from mobilerun.core.extensions import is_credential

    proxy = AsyncConnectProxy(None, "proxy")
    assert not is_credential(fake_device().tap)
    assert not is_credential(FakeMailbox())
    assert not is_credential(AsyncPhoneNumber(None, "number"))
    assert not is_credential(proxy)
    assert not is_credential(apply_proxy(proxy))
