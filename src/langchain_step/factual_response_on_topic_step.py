""" """

from overrides import overrides

from langchain_core.runnables.base import Runnable
from langchain.prompts import (
    ChatPromptTemplate,
)
from langchain_core.output_parsers import BaseOutputParser

# TODO: use customer downloaded examples for example selector
from langchain_interface.steps import Step
from langchain_interface.instances.instance import LLMResponse


class FactualResponseOnTopicOutputParser(BaseOutputParser[LLMResponse]):

    @overrides
    def parse(self, text: str) -> LLMResponse:
        """ """
        return LLMResponse(
            messages=text.strip(),
        )

    @property
    def _type(self) -> str:
        return "factual-response-on-topic"


class FactualResponseOnTopicStep(Step):

    @overrides
    def get_prompt_template(self) -> Runnable:
        """ """

        return ChatPromptTemplate.from_messages(
            [
                (
                    "human", (
                        "Tell me a bio of {topic}."
                    )
                ),
            ]
        )

    @overrides
    def get_output_parser(self) -> BaseOutputParser:
        """ """

        return FactualResponseOnTopicOutputParser()
