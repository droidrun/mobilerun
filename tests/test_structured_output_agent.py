import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    ],
    ids=[
        "plain-json",
        "surrounding-whitespace",
        "alias-and-null",
        "finite-float",
        "ignored-extra-nan",
    ],
)
def test_valid_json_skips_llm(answer_text, expected, expected_json):
    llm = SimpleNamespace(astructured_predict=AsyncMock(return_value=expected))

    async def run():
        agent = StructuredOutputAgent(
            llm=llm, pydantic_model=type(expected), answer_text=answer_text
        )
        return await agent.run()

    result = asyncio.run(run())

    assert result == {
        "structured_output": expected,
        "success": True,
        "error_message": "",
    }
    assert (
        result["structured_output"].model_dump(mode="json", by_alias=True)
        == expected_json
    )
    llm.astructured_predict.assert_not_called()


@pytest.mark.parametrize(
    "answer_text",
    [
        "The value is inferred.",
        "{}",
        '{"value": "direct", "extra": true}',
        '```json\n{"value": "direct"}\n```',
        '{"value": "\ud800"}',
    ],
    ids=[
        "prose",
        "missing-required-field",
        "forbidden-extra-field",
        "code-fence",
        "unpaired-surrogate",
    ],
)
def test_other_answers_use_llm_extraction(answer_text):
    inferred = StructuredOutput(value="inferred")
    llm = SimpleNamespace(astructured_predict=AsyncMock(return_value=inferred))

    async def run():
        agent = StructuredOutputAgent(
            llm=llm, pydantic_model=StructuredOutput, answer_text=answer_text
        )
        return await agent.run()

    result = asyncio.run(run())

    assert result == {
        "structured_output": inferred,
        "success": True,
        "error_message": "",
    }
    llm.astructured_predict.assert_awaited_once()
    assert llm.astructured_predict.await_args.kwargs == {"text": answer_text}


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
def test_non_finite_values_use_llm_extraction(answer_text, inferred):
    llm = SimpleNamespace(astructured_predict=AsyncMock(return_value=inferred))

    async def run():
        agent = StructuredOutputAgent(
            llm=llm, pydantic_model=type(inferred), answer_text=answer_text
        )
        return await agent.run()

    result = asyncio.run(run())

    llm.astructured_predict.assert_awaited_once()
    assert result == {
        "structured_output": inferred,
        "success": True,
        "error_message": "",
    }


def test_validator_type_error_does_not_use_llm_extraction():
    class BrokenOutput(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def validate_value(cls, value):
            raise TypeError("broken validator")

    llm = SimpleNamespace(astructured_predict=AsyncMock())

    async def run():
        agent = StructuredOutputAgent(
            llm=llm, pydantic_model=BrokenOutput, answer_text='{"value": "direct"}'
        )
        return await agent.run()

    assert asyncio.run(run()) == {
        "structured_output": None,
        "success": False,
        "error_message": "broken validator",
    }
    llm.astructured_predict.assert_not_called()
