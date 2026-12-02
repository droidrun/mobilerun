"""
StructuredOutputAgent - Extract structured data from final answers.

Validates the whole answer as JSON against a Pydantic model first.
Falls back to LLM extraction if validation or serialization fails or the result
has non-finite floats. For a nonempty object with a non-root schema, the fast
path requires at least one original top-level key that the schema accepts by
field name or validation alias, or keeps as an extra. A custom before-validator
that only renames otherwise unrecognized keys falls back to extraction.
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

    def _has_recognized_input_field(self, answer: dict[str, object]) -> bool:
        # Inspect the original input: validators can add to model_fields_set.
        config = self.pydantic_model.model_config
        for name, field in self.pydantic_model.model_fields.items():
            alias = field.validation_alias
            if (
                alias is None or config.get("validate_by_name", False)
            ) and name in answer:
                return True
            if alias is None or not config.get("validate_by_alias", True):
                continue
            for choice in (
                alias.choices if isinstance(alias, AliasChoices) else (alias,)
            ):
                if isinstance(choice, AliasPath):
                    if choice.search_dict_for_path(answer) is not PydanticUndefined:
                        return True
                elif choice in answer:
                    return True
        return False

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
                # Validation succeeded; the first JSON token identifies objects.
                if not isinstance(
                    structured_output, RootModel
                ) and self.answer_text.lstrip(" \t\r\n").startswith("{"):
                    answer = from_json(self.answer_text)
                    if (
                        answer  # Empty objects can use schema defaults.
                        and not (
                            answer.keys() & (structured_output.model_extra or {}).keys()
                        )
                        and not self._has_recognized_input_field(answer)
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
