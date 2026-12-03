"""
StructuredOutputAgent - Extract structured data from final answers.

Validates the whole answer as JSON against a Pydantic model first.
Falls back to LLM extraction if validation or serialization fails, the result
has non-finite floats, or input containers can't be matched to validated values.
Every nonempty object matched to a model, including nested and root values,
must contain a recognized field name, validation alias, or retained extra key.
If any keys are discarded, a recognized input value must be non-null.
Lists are matched by position, so custom validators that reorder items are not
detected.
"""

import logging
from math import isfinite
from typing import Type

from llama_index.core.llms.llm import LLM
from llama_index.core.prompts import PromptTemplate
from llama_index.core.workflow import Context, StartEvent, StopEvent, Workflow, step
from pydantic import AliasChoices, AliasPath, BaseModel, RootModel, ValidationError
from pydantic_core import PydanticUndefined, from_json

from mobilerun.agent.utils.errors import describe_error
from mobilerun.agent.utils.inference import astructured_predict_with_retries

logger = logging.getLogger("mobilerun")


def _has_non_finite_float(value: object) -> bool:
    if isinstance(value, float):
        return not isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite_float(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_non_finite_float(item) for item in value)
    return False


class StructuredOutputAgent(Workflow):
    """
    Agent that extracts structured output from text answers.

    Tries direct JSON parsing before asking the LLM to extract the output.
    """

    def __init__(
        self,
        llm: LLM,
        pydantic_model: Type[BaseModel],
        answer_text: str,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.llm = llm
        self.pydantic_model = pydantic_model
        self.answer_text = answer_text

    @classmethod
    def _recognizes_input_objects(cls, answer: object, validated: object) -> bool:
        if isinstance(validated, RootModel):
            return cls._recognizes_input_objects(answer, validated.root)
        if isinstance(answer, list):
            if not isinstance(validated, (list, tuple)):
                return not answer
            return len(answer) == len(validated) and all(
                cls._recognizes_input_objects(item, value)
                for item, value in zip(answer, validated, strict=True)
            )
        if not isinstance(answer, dict):
            return True
        if isinstance(validated, dict):
            return answer.keys() == validated.keys() and all(
                cls._recognizes_input_objects(item, validated[key])
                for key, item in answer.items()
            )
        if not answer:
            return True
        if not isinstance(validated, BaseModel):
            return False

        # Inspect the original input: validators can add to model_fields_set.
        model = type(validated)
        config = model.model_config
        extras = validated.model_extra or {}
        extra_keys = answer.keys() & extras.keys()
        recognized_keys = extra_keys.copy()
        recognized_non_null = any(answer[key] is not None for key in extra_keys)
        for name, field in model.model_fields.items():
            alias = field.validation_alias
            item = PydanticUndefined
            key = name
            if alias is not None and config.get("validate_by_alias", True):
                for choice in (
                    alias.choices if isinstance(alias, AliasChoices) else (alias,)
                ):
                    item = (
                        choice.search_dict_for_path(answer)
                        if isinstance(choice, AliasPath)
                        else answer.get(choice, PydanticUndefined)
                    )
                    if item is not PydanticUndefined:
                        key = (
                            choice.path[0] if isinstance(choice, AliasPath) else choice
                        )
                        break
            if item is PydanticUndefined and (
                alias is None or config.get("validate_by_name", False)
            ):
                item = answer.get(name, PydanticUndefined)
            if item is not PydanticUndefined:
                recognized_keys.add(key)
                recognized_non_null |= item is not None
                if not cls._recognizes_input_objects(item, getattr(validated, name)):
                    return False
        return (recognized_non_null or recognized_keys == answer.keys()) and all(
            cls._recognizes_input_objects(answer[key], extras[key])
            for key in extra_keys
        )

    @step
    async def extract_structured_output(
        self, ctx: Context, ev: StartEvent
    ) -> StopEvent:
        """
        Validate the answer as JSON or fall back to structured prediction.
        """
        logger.debug("🔍 Extracting structured output from final answer...")

        try:
            try:
                structured_output = self.pydantic_model.model_validate_json(
                    self.answer_text
                )
                # Only JSON objects and arrays can contain discarded fields.
                if self.answer_text.lstrip(" \t\r\n").startswith(
                    ("{", "[")
                ) and not self._recognizes_input_objects(
                    from_json(self.answer_text), structured_output
                ):
                    structured_output = None

                # Only numbers in the alias-aware JSON-mode payload must be finite.
                if structured_output is not None and _has_non_finite_float(
                    structured_output.model_dump(mode="json", by_alias=True)
                ):
                    structured_output = None
            except ValidationError:
                structured_output = None
            except Exception as exc:
                logger.debug("Direct JSON parsing failed: %s", type(exc).__name__)
                structured_output = None

            if structured_output is None:
                logger.debug(
                    "Direct JSON parsing did not produce usable structured output"
                )
                # Create prompt for extraction
                prompt = PromptTemplate(
                    "Extract structured information from the following text:\n\n{text}"
                )

                # Use structured_predict to extract data
                logger.info("🔍 StructuredOutput response:", extra={"color": "magenta"})
                structured_output = await astructured_predict_with_retries(
                    self.llm, self.pydantic_model, prompt, text=self.answer_text
                )
            else:
                logger.debug("Parsed structured output directly from the JSON answer")

            logger.debug("✅ Successfully extracted structured output")

            return StopEvent(
                result={
                    "structured_output": structured_output,
                    "success": True,
                    "error_message": "",
                }
            )

        except Exception as e:
            error = describe_error(e)
            logger.error(f"❌ Failed to extract structured output: {error}")

            return StopEvent(
                result={
                    "structured_output": None,
                    "success": False,
                    "error_message": error,
                }
            )
