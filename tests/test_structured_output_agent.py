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


class NumericOutput(BaseModel):
    value: float


class RatioOutput(BaseModel):
    ratio: Fraction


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


@dataclass
class DataclassSettings:
    settings: DarkModeOutput


class DroppedListItemOutput(RootModel[list[DarkModeOutput]]):
    @model_validator(mode="after")
    def drop_trailing_item(self):
        self.root = self.root[:1]
        return self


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
    ("answer_text", "expected"),
    [
        (' \n{"value":"direct"}\t ', StructuredOutput(value="direct")),
        ('{"value":1.5}', NumericOutput(value=1.5)),
        (
            '{"darkModeEnabled":true,"ignored":NaN}',
            DarkModeOutput(dark_mode_enabled=True),
        ),
        ('{"dark_mode_enabled":true}', DarkModeOutput(dark_mode_enabled=True)),
        ('{"success":null}', DarkModeOutput()),
        ("{}", DerivedOutput()),
        ('{"extra":true}', ExtrasOutput(extra=True)),
        ("[1, 2]", RootModel[list[int]]([1, 2])),
        ("7", RootModel[int](7)),
        ('{"alternate":"direct"}', AliasChoicesOutput(alternate="direct")),
        ('{"items":[{"value":"path"}]}', AliasChoicesOutput(alternate="path")),
        ('{"items":[{"value":null}]}', AliasChoicesOutput()),
        ('{"value":"direct"}', NameOnlyOutput(value="direct")),
        ('{"value":"unknown"}', NormalizedOutput()),
        (
            '{"settings":{"darkModeEnabled":true}}',
            SettingsOutput(settings=DarkModeOutput(dark_mode_enabled=True)),
        ),
        (
            '{"items":[{"darkModeEnabled":true}]}',
            SettingsListOutput(items=[DarkModeOutput(dark_mode_enabled=True)]),
        ),
        (
            '{"darkModeEnabled":true}',
            RootModel[DarkModeOutput](DarkModeOutput(dark_mode_enabled=True)),
        ),
        (
            '{"settings":{"darkModeEnabled":true}}',
            RootModel[dict[str, DarkModeOutput]](
                {"settings": DarkModeOutput(dark_mode_enabled=True)}
            ),
        ),
    ],
)
def test_valid_json_skips_llm(run_agent, answer_text, expected):
    result, predict = run_agent(answer_text, model=type(expected))

    assert result == {
        "structured_output": expected,
        "success": True,
        "error_message": "",
    }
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
        ('```json\n{"value":"direct"}\n```', StructuredOutput(value="inferred")),
        ("{}", StructuredOutput(value="inferred")),
        ('{"value": "direct", "extra": true}', StructuredOutput(value="inferred")),
        ('{"value":"\ud800"}', StructuredOutput(value="inferred")),
        ('{"legacy_value":"direct"}', NormalizedOutput(value="inferred")),
        ('{"ratio":{"numerator":1,"denominator":2}}', RatioOutput(ratio="1/2")),
        ('{"value":NaN}', NumericOutput(value=1.5)),
        ('{"values":{"nested":[{"value":1e999}]}}', NestedOutput(values={})),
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
            '{"01":{"darkModeEnabled":false}}',
            RootModel[dict[int, DarkModeOutput]](
                {1: DarkModeOutput(dark_mode_enabled=True)}
            ),
        ),
        (
            '[{"message":"x"}]',
            RootModel[deque[DarkModeOutput]](
                deque([DarkModeOutput(dark_mode_enabled=True)])
            ),
        ),
        (
            '{"settings":{"message":"x"}}',
            RootModel[DataclassSettings](
                DataclassSettings(DarkModeOutput(dark_mode_enabled=True))
            ),
        ),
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
