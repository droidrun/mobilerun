"""
StructuredOutputAgent - Extract structured data from final answers.

Validates the whole answer as JSON against a Pydantic model first.
Falls back to LLM extraction if validation fails or the result has non-finite floats.
"""

import logging
from math import isfinite
from typing import Type

from llama_index.core.llms.llm import LLM
from llama_index.core.prompts import PromptTemplate
from llama_index.core.workflow import Context, StartEvent, StopEvent, Workflow, step
from pydantic import BaseModel, ValidationError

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

    Parses schema-valid JSON directly when its serialized floats are finite.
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
            except ValidationError:
                structured_output = None

            # Pydantic must accept the whole message in JSON mode, not strict RFC 8259.
            # Only numbers in the alias-aware JSON-mode payload must be finite.
            if structured_output is None or _has_non_finite_float(
                structured_output.model_dump(mode="json", by_alias=True)
            ):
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
