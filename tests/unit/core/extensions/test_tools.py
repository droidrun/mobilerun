import asyncio
import logging
from dataclasses import dataclass
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field, field_validator

from mobilerun.core import extensions
from mobilerun.core.extensions import bind_atomic
from mobilerun.core.operator import Operator


class Payload(BaseModel):
    value: int


@dataclass
class Report:
    count: int


def test_function_declaration_is_available_at_public_boundary():
    @extensions.function
    async def lookup() -> str:
        """Look up the label."""
        return "label"

    declaration = extensions.get_function_declaration(lookup)
    assert declaration is not None
    assert (declaration.name, declaration.description) == (
        "lookup",
        "Look up the label.",
    )
    assert "get_function_declaration" in extensions.__all__


def test_decorated_method_exposes_schemas_and_invokes_with_typed_arguments():
    class Mail(extensions.Extension):
        @extensions.function
        async def summarize(
            self,
            query: str,
            limit: int,
            ratio: float,
            unread: bool,
            labels: list[str],
            payload: Payload,
            report: Report,
            folder: Literal["inbox", "drafts"] = "inbox",
            skip: int | None = None,
        ) -> Report:
            """Summarize matching messages.
            Include the selected folder.

            This paragraph is not shown to the agent.
            """
            return Report(payload.value + report.count)

        async def hidden(self) -> None:
            raise AssertionError("not a tool")

    (tool,) = Operator(extensions=[Mail(name="mail")]).tools()
    assert isinstance(tool, extensions.Tool)
    assert tool.name == "mail.summarize"
    assert (
        tool.description == "Summarize matching messages. Include the selected folder."
    )
    schema = tool.input_schema
    props = schema["properties"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == [
        "query",
        "limit",
        "ratio",
        "unread",
        "labels",
        "payload",
        "report",
    ]
    assert {
        name: props[name]["type"]
        for name in ("query", "limit", "ratio", "unread", "labels")
    } == {
        "query": "string",
        "limit": "integer",
        "ratio": "number",
        "unread": "boolean",
        "labels": "array",
    }
    assert props["labels"]["items"] == {"type": "string"}
    assert props["folder"]["enum"] == ["inbox", "drafts"]
    assert props["folder"]["default"] == "inbox"
    assert props["skip"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert schema["$defs"]["Payload"]["properties"]["value"]["type"] == "integer"
    assert tool.output_schema["properties"]["count"]["type"] == "integer"
    assert asyncio.run(
        tool.invoke(
            dict(
                query="go",
                limit=1,
                ratio=0.5,
                unread=True,
                labels=["work"],
                payload={"value": 4},
                report={"count": 2},
            )
        )
    ) == {"count": 6}


@pytest.mark.parametrize(
    "arguments", [{}, {"count": "1"}, {"count": 1, "extra": True}, []]
)
def test_input_rejected_before_call(arguments):
    class Counter(extensions.Extension):
        @extensions.function()
        async def set_count(self, count: int) -> None:
            pytest.fail("invalid arguments reached the body")

    (tool,) = Operator(extensions=[Counter()]).tools()
    with pytest.raises(extensions.ToolArgumentsError, match="extension.set_count"):
        asyncio.run(tool.invoke(arguments))


def test_sensitive_values_are_not_in_errors_logs_reprs_or_schema(caplog):
    secret = "test-secret-canary-282"

    class Vault(extensions.Extension):
        @extensions.function(sensitive_parameters=("value",))
        async def put(self, value: list[Literal["test-secret-canary-282"]]) -> None:
            logging.getLogger(__name__).warning("writing %s", value)
            raise ValueError(value)

    vault = Vault(name="vault")
    (tool,) = Operator(extensions=[vault]).tools()
    assert tool.sensitive_parameters == frozenset({"value"})
    for operation in (tool.invoke({"value": [secret]}), vault.put([secret])):
        with pytest.raises(extensions.ToolInvocationError) as captured:
            asyncio.run(operation)
        assert captured.value.__context__ is None
        assert captured.value.__cause__ is None
        assert secret not in str(captured.value) + repr(captured.value)
    with pytest.raises(extensions.ToolArgumentsError) as captured:
        asyncio.run(tool.invoke({"value": secret}))
    assert captured.value.__context__ is None
    assert (
        secret
        not in repr(captured.value) + repr(tool) + repr(tool.input_schema) + caplog.text
    )


@pytest.mark.parametrize(
    "alias_kind", ["alias", "validation_alias", "serialization_alias"]
)
def test_sensitive_tool_parameter_rejects_pydantic_alias(alias_kind):
    canary = "synthetic-tool-schema-example"

    class Vault(extensions.Extension):
        @extensions.function(sensitive_parameters=("password",))
        async def put(
            self,
            password: Annotated[str, Field(examples=[canary], **{alias_kind: "token"})],
        ) -> None:
            pass

    with pytest.raises(
        extensions.ToolCompilationError, match="Invalid tool for 'vault.put'"
    ) as caught:
        extensions.compile_tools([Vault(name="vault")])
    if canary in str(caught.value):
        pytest.fail("Compilation exposed a sensitive example", pytrace=False)
    assert caught.value.__context__ is None


def test_public_tool_parameter_accepts_pydantic_alias():
    class Search(extensions.Extension):
        @extensions.function
        async def count(self, query: Annotated[str, Field(alias="q")]) -> int:
            return len(query)

    (tool,) = extensions.compile_tools([Search()])
    assert set(tool.input_schema["properties"]) == {"q"}
    assert asyncio.run(tool.invoke({"q": "sample"})) == 6


def test_wrong_output_is_a_safe_invocation_error():
    class Bad(extensions.Extension):
        @extensions.function
        async def count(self) -> int:
            return "wrong output canary"

    (tool,) = Operator(extensions=[Bad()]).tools()
    with pytest.raises(extensions.ToolInvocationError) as captured:
        asyncio.run(tool.invoke({}))
    assert "wrong output canary" not in repr(captured.value)
    assert captured.value.__context__ is None


def test_validate_arguments_returns_typed_values_without_dispatch():
    class Counter(extensions.Extension):
        @extensions.function
        async def update(self, payload: Payload, multiplier: int = 2) -> None:
            pytest.fail("preflight invoked the tool")

    def reject_dispatch(info):
        pytest.fail(f"preflight attempted to dispatch {info.name}")

    (tool,) = extensions.compile_tools([Counter()])
    with extensions.tool_dispatch_guard(reject_dispatch):
        values = dict(tool.validate_arguments({"payload": {"value": 4}}))
    assert isinstance(values["payload"], Payload)
    assert values == {"payload": Payload(value=4), "multiplier": 2}


@pytest.mark.parametrize("render", [repr, str], ids=["repr", "str"])
def test_validated_sensitive_value_is_hidden_but_still_dispatched(render):
    canary = "validated-argument-canary"

    class Vault(extensions.Extension):
        @extensions.function(sensitive_parameters=("password",))
        async def check(self, password: str, attempts: int = 2) -> bool:
            return password == canary and attempts == 2

    (tool,) = Operator(extensions=[Vault()]).tools()
    arguments = {"password": canary}
    parsed = tool.validate_arguments(arguments)
    if canary in render(parsed):
        pytest.fail("Validated arguments exposed a sensitive value", pytrace=False)
    assert "attempts=2" in render(parsed)
    assert asyncio.run(tool.invoke(arguments)) is True


@pytest.mark.parametrize("invoke", [False, True])
def test_sensitive_values_are_masked_during_input_validation(caplog, invoke):
    class SecretPayload(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def report(cls, value):
            logging.getLogger(__name__).warning("validating %s", value)
            raise ValueError(value)

    class Vault(extensions.Extension):
        @extensions.function(sensitive_parameters=("token",))
        async def put(self, token: SecretPayload) -> None:
            pytest.fail("invalid input reached the body")

    (tool,) = Operator(extensions=[Vault()]).tools()
    arguments = {"token": {"value": "validation-canary-283"}}
    with pytest.raises(extensions.ToolArgumentsError) as captured:
        if invoke:
            asyncio.run(tool.invoke(arguments))
        else:
            tool.validate_arguments(arguments)
    assert captured.value.__context__ is None
    assert "validation-canary-283" not in str(captured.value)
    assert "validation-canary-283" not in caplog.text


def test_atomic_tools_replace_parent_in_order_and_keep_canonical_identity():
    calls = []
    compiled = []

    def aliases(bound):
        compiled.append(bound.__self__)

        async def github() -> None:
            """Type the GitHub credential."""
            await bound("github")

        @extensions.function(name="gmail", description="Type the Gmail credential.")
        async def narrowed() -> None:
            await bound("gmail")

        return github, narrowed

    class Vault(extensions.Extension):
        @extensions.function(name="start", description="Start typing.")
        async def begin(self) -> None:
            pass

        @extensions.function(to_atomic=aliases, sensitive_parameters=("name",))
        async def type_secret(self, name: str) -> None:
            calls.append(name)

        @extensions.function(to_atomic=lambda _: ())
        async def suppressed(self) -> None:
            pass

    vault = Vault(name="vault")
    other = Vault(name="other")
    tools = Operator(extensions=[vault, other]).tools()
    assert [tool.name for tool in tools] == [
        "vault.start",
        "vault.github",
        "vault.gmail",
        "other.start",
        "other.github",
        "other.gmail",
    ]
    assert tools[0].description == "Start typing."
    assert tools[1].description == "Type the GitHub credential."
    assert tools[2].description == "Type the Gmail credential."
    assert tools[1].canonical_name == "vault.type_secret"
    assert tools[0].bound_arguments is None
    assert tools[1].is_atomic and tools[1].bound_arguments is None
    assert tools[1].sensitive_parameters == frozenset({"name"})
    assert tools[1].input_schema["properties"] == {}
    assert tools[1].output_schema == {"type": "null"}
    for tool in tools[1:3]:
        assert asyncio.run(tool.invoke({})) is None
    assert compiled == [vault, other]
    assert calls == ["github", "gmail"]
    canonical = extensions.compile_tools([vault], expand_atomics=False)
    assert [tool.name for tool in canonical] == [
        "vault.start",
        "vault.type_secret",
        "vault.suppressed",
    ]
    assert compiled == [vault, other]
    asyncio.run(canonical[1].invoke({"name": "python"}))
    assert calls[-1] == "python"


@pytest.mark.parametrize("count", [2, "2"])
def test_bound_atomic_arguments_are_validated_and_safe(count):
    canary = "atomic-input-canary"

    def aliases(bound):
        async def pick() -> bool:
            return await bound(count=count, token=canary, labels=["work"])

        return (
            bind_atomic(pick, {"count": count, "token": canary, "labels": ["work"]}),
        )

    class Vault(extensions.Extension):
        @extensions.function(to_atomic=aliases, sensitive_parameters=("token",))
        async def check(self, count: int, token: str, labels: list[str]) -> bool:
            return count == 2 and token == canary and labels == ["work"]

    if isinstance(count, str):
        with pytest.raises(
            extensions.ToolCompilationError, match="Invalid atomic expansion"
        ):
            extensions.compile_tools([Vault()])
        return
    (tool,) = extensions.compile_tools([Vault()])
    assert tool.is_atomic and tool.bound_arguments == {
        "count": 2,
        "token": "***",
        "labels": ["work"],
    }
    with pytest.raises(TypeError):
        tool.bound_arguments["count"] = 3
    tool.bound_arguments["labels"].append("changed")
    assert tool.bound_arguments["labels"] == ["work"]
    assert "work" not in repr(tool) and canary not in repr(tool)
    assert asyncio.run(tool.invoke({})) is True


def test_bound_atomic_arguments_keep_wire_alias_without_defaults():
    def aliases(bound):
        async def ready() -> str:
            return await bound("ok")

        return (bind_atomic(ready, {"wireText": "ok"}),)

    class Service(extensions.Extension):
        @extensions.function(to_atomic=aliases)
        async def send(
            self,
            text: Annotated[
                str, Field(validation_alias="wireText", serialization_alias="outText")
            ],
            suffix: str = "!",
        ) -> str:
            return text + suffix

    service = Service()
    (atomic,) = extensions.compile_tools([service])
    (canonical,) = extensions.compile_tools([service], expand_atomics=False)
    assert asyncio.run(atomic.invoke({})) == "ok!"
    assert atomic.bound_arguments == {"wireText": "ok"}
    assert asyncio.run(canonical.invoke(atomic.bound_arguments)) == "ok!"


def test_guard_sees_value_free_alias_and_nested_canonical_call():
    calls = []
    guarded = []

    def alias(bound):
        async def choice() -> None:
            await bound("not in guard metadata")

        return (choice,)

    class Vault(extensions.Extension):
        @extensions.function(to_atomic=alias, sensitive_parameters=("name",))
        async def secret(self, name: str) -> None:
            calls.append(name)

    (tool,) = Operator(extensions=[Vault(name="vault")]).tools()
    with extensions.tool_dispatch_guard(guarded.append):
        asyncio.run(tool.invoke({}))
    assert [
        (info.name, info.canonical_name, info.sensitive_parameters) for info in guarded
    ] == [
        ("vault.choice", "vault.secret", frozenset({"name"})),
        ("vault.secret", "vault.secret", frozenset({"name"})),
    ]
    assert "not in guard metadata" not in repr(guarded)
    assert len(calls) == 1


def test_direct_typed_call_cannot_bypass_dispatch_guard():
    class Vault(extensions.Extension):
        @extensions.function
        async def disallowed(self) -> None:
            pytest.fail("guard failed to stop direct call")

    def deny(info):
        raise PermissionError(info.name)

    with (
        extensions.tool_dispatch_guard(deny),
        pytest.raises(PermissionError, match="extension.disallowed"),
    ):
        asyncio.run(Vault().disallowed())


def test_atomic_alias_with_same_name_as_replaced_parent_is_still_guarded():
    def select(bound):
        async def pick() -> str:
            pytest.fail("guard failed to stop alias")

        return (pick,)

    class Vault(extensions.Extension):
        @extensions.function(to_atomic=select)
        async def pick(self, name: str) -> str:
            return name

    def deny(info):
        raise PermissionError(info.name)

    (tool,) = Operator(extensions=[Vault()]).tools()
    with (
        extensions.tool_dispatch_guard(deny),
        pytest.raises(PermissionError, match="extension.pick"),
    ):
        asyncio.run(tool.invoke({}))


def test_attribute_override_must_opt_in_and_discovery_does_not_run_properties():
    class Parent(extensions.Extension):
        @extensions.function
        async def inherited(self) -> None:
            pass

        @extensions.function
        async def opt_out(self) -> None:
            pass

    class Child(Parent):
        async def opt_out(self) -> None:
            pass

        @property
        def property_that_must_not_run(self):
            pytest.fail("discovery evaluated a property")

        @extensions.function
        async def last(self) -> None:
            pass

    assert [tool.name for tool in Operator(extensions=[Child()]).tools()] == [
        "extension.inherited",
        "extension.last",
    ]


def test_sync_function_is_rejected():
    with pytest.raises(TypeError, match="async"):

        @extensions.function
        def sync_method(self) -> None:
            pass


async def with_default(value: int = 1) -> None:
    pass


async def unnamed() -> None:
    pass


unnamed.__name__ = "<lambda>"


def broken_factory(_):
    raise ValueError("do not show factory exception")


@pytest.mark.parametrize(
    "factory",
    [
        lambda _: None,
        lambda _: (object(),),
        lambda _: (with_default,),
        lambda _: (unnamed,),
        lambda _: (lambda: None,),
        broken_factory,
    ],
)
def test_invalid_atomic_expansion_names_the_owner(factory):
    class Vault(extensions.Extension):
        @extensions.function(to_atomic=factory)
        async def type_secret(self, name: str) -> None:
            pass

    with pytest.raises(
        extensions.ToolCompilationError, match="vault.type_secret"
    ) as captured:
        Operator(extensions=[Vault(name="vault")]).tools()
    assert "do not show factory exception" not in repr(captured.value)
    assert captured.value.__context__ is None


def test_duplicate_tool_names_report_both_owners():
    class First(extensions.Extension):
        @extensions.function(name="same")
        async def one(self) -> None:
            pass

    class Second(extensions.Extension):
        @extensions.function(name="same")
        async def two(self) -> None:
            pass

    with pytest.raises(
        extensions.ToolCompilationError, match=r"mail.same.*First.one.*Second.two"
    ):
        Operator(extensions=[First(name="mail"), Second(name="mail")]).tools()


@pytest.mark.parametrize("expand_atomics", [True, False])
def test_distinct_atomic_aliases_do_not_hide_duplicate_canonical_names(expand_atomics):
    async def first_alias() -> None:
        pass

    async def second_alias() -> None:
        pass

    class Vault(extensions.Extension):
        @extensions.function(name="same", to_atomic=lambda _: (first_alias,))
        async def one(self) -> None:
            pass

        @extensions.function(name="same", to_atomic=lambda _: (second_alias,))
        async def two(self) -> None:
            pass

    with pytest.raises(
        extensions.ToolCompilationError, match=r"vault.same.*Vault.one.*Vault.two"
    ):
        extensions.compile_tools([Vault(name="vault")], expand_atomics=expand_atomics)


def test_duplicate_visible_alias_names_still_report_both_owners():
    async def alias() -> None:
        pass

    class Vault(extensions.Extension):
        @extensions.function(to_atomic=lambda _: (alias,))
        async def one(self) -> None:
            pass

        @extensions.function(to_atomic=lambda _: (alias,))
        async def two(self) -> None:
            pass

    with pytest.raises(
        extensions.ToolCompilationError, match=r"vault.alias.*Vault.one.*Vault.two"
    ):
        Operator(extensions=[Vault(name="vault")]).tools()
