import asyncio
import logging
from collections import deque
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    field_serializer,
    model_validator,
)
from pydantic.dataclasses import dataclass

from mobilerun.agent.oneflows import structured_output_agent
from mobilerun.agent.oneflows.structured_output_agent import StructuredOutputAgent


class StructuredOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str


class AliasedOutput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    value: str = Field(alias="some-key")
    note: str | None


class NumericOutput(BaseModel):
    value: float


class NestedOutput(BaseModel):
    values: dict[str, list[NumericOutput]]


class DarkModeOutput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    success: bool | None = None
    dark_mode_enabled: bool | None = Field(default=None, alias="darkModeEnabled")


class SettingsOutput(BaseModel):
    settings: DarkModeOutput


class SettingsListOutput(BaseModel):
    items: list[DarkModeOutput]


class DroppedListItemOutput(RootModel[list[DarkModeOutput]]):
    @model_validator(mode="after")
    def drop_trailing_item(self):
        self.root = self.root[:1]
        return self


class ReorderedDictOutput(RootModel[dict[int, DarkModeOutput]]):
    @model_validator(mode="after")
    def reverse_dict_order(self):
        self.root = dict(reversed(self.root.items()))
        return self


class HashableSettings(DarkModeOutput):
    model_config = ConfigDict(frozen=True)


@dataclass
class DataclassSettings:
    settings: DarkModeOutput


class DerivedOutput(BaseModel):
    success: bool | None = None
    summary: str = "unknown"

    @model_validator(mode="after")
    def derive_summary(self):
        self.summary = "enabled" if self.success else "unknown"
        return self


class AliasChoicesOutput(BaseModel):
    value: str | None = Field(
        default=None,
        alias="wireValue",
        validation_alias=AliasChoices("alternate", AliasPath("items", 0, "value")),
    )


class NameOnlyOutput(BaseModel):
    model_config = ConfigDict(validate_by_alias=False)

    value: str | None = Field(default=None, alias="wireValue")


class ExtrasOutput(BaseModel):
    model_config = ConfigDict(extra="allow")


class NormalizedOutput(BaseModel):
    value: str = "default"

    @model_validator(mode="before")
    @classmethod
    def normalize(cls, data):
        if isinstance(data, str):
            return {"value": data}
        if not isinstance(data, dict):
            return data
        if "legacy_value" in data:
            return {"value": data["legacy_value"]}
        if data.get("value") == "unknown":
            return {}
        return data


@pytest.fixture
def run_agent():
    def run(answer_text, expected=None, *, model=None, error=None):
        predict = AsyncMock(return_value=expected, side_effect=error)

        async def run_workflow():
            agent = StructuredOutputAgent(
                llm=SimpleNamespace(astructured_predict=predict),
                pydantic_model=model if model is not None else type(expected),
                answer_text=answer_text,
            )
            return await agent.run()

        return asyncio.run(run_workflow()), predict

    return run


@pytest.mark.parametrize(
    ("answer_text", "expected", "expected_json"),
    [
        ('{"value": "direct"}', StructuredOutput(value="direct"), {"value": "direct"}),
        (
            ' \n{"value": "direct"}\t ',
            StructuredOutput(value="direct"),
            {"value": "direct"},
        ),
        (
            '{"some-key": "direct", "note": null}',
            AliasedOutput(value="direct", note=None),
            {"some-key": "direct", "note": None},
        ),
        ('{"value": 1.5}', NumericOutput(value=1.5), {"value": 1.5}),
        (
            '{"value": 1.5, "ignored": NaN}',
            NumericOutput(value=1.5),
            {"value": 1.5},
        ),
        (
            '{"darkModeEnabled": true, "ignored": "note"}',
            DarkModeOutput(dark_mode_enabled=True),
            {"success": None, "darkModeEnabled": True},
        ),
        (
            '{"dark_mode_enabled": true, "ignored": "note"}',
            DarkModeOutput(dark_mode_enabled=True),
            {"success": None, "darkModeEnabled": True},
        ),
        ("{}", DarkModeOutput(), {"success": None, "darkModeEnabled": None}),
        (
            '{"success":null}',
            DarkModeOutput(),
            {"success": None, "darkModeEnabled": None},
        ),
        ("{}", DerivedOutput(), {"success": None, "summary": "unknown"}),
        ('{"extra": true}', ExtrasOutput(extra=True), {"extra": True}),
        ("[1, 2]", RootModel[list[int]]([1, 2]), [1, 2]),
        ("7", RootModel[int](7), 7),
        (
            '{"extra": true}',
            RootModel[dict[str, bool]]({"extra": True}),
            {"extra": True},
        ),
        (
            '{"alternate": "direct"}',
            AliasChoicesOutput(alternate="direct"),
            {"wireValue": "direct"},
        ),
        (
            '{"items": [{"value": "direct"}]}',
            AliasChoicesOutput(alternate="direct"),
            {"wireValue": "direct"},
        ),
        (
            '{"items":[{"value":null}]}',
            AliasChoicesOutput(),
            {"wireValue": None},
        ),
        ('{"value":"direct"}', NameOnlyOutput(value="direct"), {"wireValue": "direct"}),
        (
            '{"settings":{"darkModeEnabled":true}}',
            SettingsOutput(settings=DarkModeOutput(dark_mode_enabled=True)),
            {"settings": {"success": None, "darkModeEnabled": True}},
        ),
        (
            '{"items":[{"darkModeEnabled":true}]}',
            SettingsListOutput(items=[DarkModeOutput(dark_mode_enabled=True)]),
            {"items": [{"success": None, "darkModeEnabled": True}]},
        ),
        (
            '{"darkModeEnabled":true}',
            RootModel[DarkModeOutput](DarkModeOutput(dark_mode_enabled=True)),
            {"success": None, "darkModeEnabled": True},
        ),
        (
            '{"settings":{"darkModeEnabled":true}}',
            RootModel[dict[str, DarkModeOutput]](
                {"settings": DarkModeOutput(dark_mode_enabled=True)}
            ),
            {"settings": {"success": None, "darkModeEnabled": True}},
        ),
    ],
    ids=[
        "plain-json",
        "surrounding-whitespace",
        "alias-and-null",
        "finite-float",
        "ignored-extra-nan",
        "recognized-alias-with-ignored-extra",
        "recognized-field-name-with-ignored-extra",
        "empty-object-uses-schema-defaults",
        "recognized-null-with-no-discarded-key",
        "empty-object-with-after-validator",
        "extras-only-allowed",
        "list-root",
        "scalar-root",
        "object-root",
        "alias-choice-string",
        "alias-choice-path",
        "alias-path-null-with-no-discarded-key",
        "name-validation-with-alias-disabled",
        "recognized-nested-field",
        "recognized-list-element-field",
        "recognized-model-root-field",
        "recognized-dict-value-field",
    ],
)
def test_valid_json_skips_llm(run_agent, answer_text, expected, expected_json):
    result, predict = run_agent(answer_text, expected)

    assert result == {
        "structured_output": expected,
        "success": True,
        "error_message": "",
    }
    assert (
        result["structured_output"].model_dump(mode="json", by_alias=True)
        == expected_json
    )
    predict.assert_not_called()


def test_before_validator_renames_only_input_key_uses_extractor(run_agent):
    answer_text = '{"legacy_value":"direct"}'
    inferred = NormalizedOutput(value="inferred")

    result, predict = run_agent(answer_text, inferred)

    assert result["structured_output"] == inferred
    predict.assert_awaited_once()
    assert predict.await_args.kwargs == {"text": answer_text}


def test_before_validator_can_drop_a_declared_input_key(run_agent):
    result, predict = run_agent('{"value":"unknown"}', model=NormalizedOutput)

    assert result["success"] is True
    assert result["structured_output"] == NormalizedOutput(value="default")
    predict.assert_not_called()


def test_scalar_normalized_by_before_validator_skips_second_parse(
    run_agent, monkeypatch
):
    parse = Mock(wraps=structured_output_agent.from_json)
    monkeypatch.setattr(structured_output_agent, "from_json", parse)

    result, predict = run_agent('"direct"', model=NormalizedOutput)

    assert result["success"] is True
    assert result["structured_output"] == NormalizedOutput(value="direct")
    parse.assert_not_called()
    predict.assert_not_called()


@pytest.mark.parametrize(
    ("answer_text", "inferred"),
    [
        ("The value is inferred.", StructuredOutput(value="inferred")),
        ("{}", StructuredOutput(value="inferred")),
        ('{"value": "direct", "extra": true}', StructuredOutput(value="inferred")),
        ('```json\n{"value": "direct"}\n```', StructuredOutput(value="inferred")),
        ('{"value": "\ud800"}', StructuredOutput(value="inferred")),
        (
            '{"message":"Dark mode was successfully enabled"}',
            DarkModeOutput(success=True, dark_mode_enabled=True),
        ),
        (
            '{"success":null,"message":"Dark mode enabled"}',
            DarkModeOutput(dark_mode_enabled=True),
        ),
        (
            '{"settings":{"darkModeEnabled":null,"message":"x"}}',
            SettingsOutput(settings=DarkModeOutput(dark_mode_enabled=True)),
        ),
        (
            '{"items":[{"value":null}],"message":"x"}',
            AliasChoicesOutput(alternate="inferred"),
        ),
        (
            '{"message":"Dark mode was successfully enabled"}',
            DerivedOutput(success=True),
        ),
        (
            '{"items": [{"unrecognized": true}]}',
            AliasChoicesOutput(alternate="inferred"),
        ),
        ('{"wireValue":"ignored"}', AliasChoicesOutput(alternate="inferred")),
        ('{"value":"ignored"}', AliasChoicesOutput(alternate="inferred")),
        ('{"wireValue":"ignored"}', NameOnlyOutput(value="inferred")),
        (
            '{"settings":{"message":"Dark mode enabled"}}',
            SettingsOutput(settings=DarkModeOutput(dark_mode_enabled=True)),
        ),
        (
            '{"items":[{"message":"x"}]}',
            SettingsListOutput(items=[DarkModeOutput(dark_mode_enabled=True)]),
        ),
        (
            '{"message":"x"}',
            RootModel[DarkModeOutput](DarkModeOutput(dark_mode_enabled=True)),
        ),
        (
            '[{"message":"x"}]',
            RootModel[tuple[DarkModeOutput, ...]](
                (DarkModeOutput(dark_mode_enabled=True),)
            ),
        ),
        (
            '{"settings":{"message":"x"}}',
            RootModel[dict[str, DarkModeOutput]](
                {"settings": DarkModeOutput(dark_mode_enabled=True)}
            ),
        ),
        (
            '[{"darkModeEnabled":false},{"message":"x"}]',
            DroppedListItemOutput([DarkModeOutput(dark_mode_enabled=True)]),
        ),
        (
            '{"01":{"darkModeEnabled":true},"02":{"darkModeEnabled":false}}',
            ReorderedDictOutput({1: DarkModeOutput(dark_mode_enabled=True)}),
        ),
        (
            '[{"message":"x"}]',
            RootModel[deque[DarkModeOutput]](
                deque([DarkModeOutput(dark_mode_enabled=True)])
            ),
        ),
        (
            '[{"message":"x"}]',
            RootModel[set[HashableSettings]](
                {HashableSettings(dark_mode_enabled=True)}
            ),
        ),
        (
            '[{"message":"x"}]',
            RootModel[frozenset[HashableSettings]](
                frozenset({HashableSettings(dark_mode_enabled=True)})
            ),
        ),
        (
            '{"settings":{"message":"x"}}',
            RootModel[DataclassSettings](
                DataclassSettings(DarkModeOutput(dark_mode_enabled=True))
            ),
        ),
    ],
    ids=[
        "prose",
        "missing-required-field",
        "forbidden-extra-field",
        "code-fence",
        "unpaired-surrogate",
        "all-input-fields-ignored",
        "only-recognized-field-is-null",
        "only-recognized-nested-field-is-null",
        "only-recognized-alias-path-is-null",
        "after-validator-sets-derived-field-but-all-input-fields-ignored",
        "alias-path-prefix-without-leaf",
        "validation-alias-overrides-alias",
        "name-validation-not-enabled-for-aliased-field",
        "alias-validation-disabled",
        "all-nested-fields-ignored",
        "all-list-element-fields-ignored",
        "all-model-root-fields-ignored",
        "all-tuple-element-fields-ignored",
        "all-dict-value-fields-ignored",
        "validator-drops-trailing-list-item",
        "validator-reorders-coerced-dict-keys",
        "unsupported-deque-root",
        "unsupported-set-root",
        "unsupported-frozenset-root",
        "unsupported-dataclass-root",
    ],
)
def test_other_answers_use_llm_extraction(run_agent, answer_text, inferred):
    result, predict = run_agent(answer_text, inferred)

    assert result == {
        "structured_output": inferred,
        "success": True,
        "error_message": "",
    }
    predict.assert_awaited_once()
    assert predict.await_args.kwargs == {"text": answer_text}


@pytest.mark.parametrize(
    ("answer_text", "inferred"),
    [
        *(
            (f'{{"value": {literal}}}', NumericOutput(value=1.5))
            for literal in [
                "NaN",
                "Infinity",
                "-Infinity",
                "1e999",
                '"NaN"',
                '"Infinity"',
            ]
        ),
        ('{"values": {"nested": [{"value": 1e999}]}}', NestedOutput(values={})),
    ],
    ids=[
        "NaN",
        "Infinity",
        "-Infinity",
        "overflow",
        "quoted-NaN",
        "quoted-Infinity",
        "nested",
    ],
)
def test_non_finite_values_use_llm_extraction(run_agent, answer_text, inferred):
    result, predict = run_agent(answer_text, inferred)

    predict.assert_awaited_once()
    assert result == {
        "structured_output": inferred,
        "success": True,
        "error_message": "",
    }


def test_fraction_validation_type_error_uses_llm_extraction(run_agent):
    class RatioOutput(BaseModel):
        ratio: Fraction

    answer_text = '{"ratio":{"numerator":1,"denominator":2}}'
    inferred = RatioOutput(ratio="1/2")
    result, predict = run_agent(answer_text, inferred)

    assert result["success"] is True
    assert result["structured_output"].model_dump(mode="json") == {"ratio": "1/2"}
    predict.assert_awaited_once()
    assert predict.await_args.kwargs == {"text": answer_text}


def test_json_serialization_error_uses_llm_extraction(run_agent, caplog, monkeypatch):
    class SerializableOutput(BaseModel):
        value: str

        @field_serializer("value", when_used="json")
        def serialize_value(self, value):
            if not value:
                raise ValueError("private exception text")
            return value

    inferred = SerializableOutput(value="inferred")
    logger = logging.getLogger("mobilerun")
    monkeypatch.setattr(logger, "propagate", True)
    answer_text = '{"value": "", "private input": true}'
    with caplog.at_level(logging.DEBUG, logger="mobilerun"):
        result, predict = run_agent(answer_text, inferred)

    assert result == {
        "structured_output": inferred,
        "success": True,
        "error_message": "",
    }
    predict.assert_awaited_once()
    debug_messages = [
        r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG
    ]
    assert any("PydanticSerializationError" in message for message in debug_messages)
    assert "private exception text" not in caplog.text
    assert "private input" not in caplog.text


def test_llm_extraction_error_reports_failure(run_agent):
    result, predict = run_agent(
        "Not JSON", model=StructuredOutput, error=TypeError("extractor failed")
    )

    assert result == {
        "structured_output": None,
        "success": False,
        "error_message": "extractor failed",
    }
    assert predict.await_count == 3
