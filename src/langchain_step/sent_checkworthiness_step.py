""" """

import re
from dataclasses import dataclass
from overrides import overrides

from langchain_core.runnables.base import Runnable
from langchain.prompts import (
    ChatPromptTemplate,
)
from langchain_core.output_parsers import BaseOutputParser

from langchain_interface.steps.step import Step
from langchain_interface.instances.instance import LLMResponse

from ..utils.prompts import CHECKWORTHY_PROMPT


@dataclass(frozen=True, eq=True)
class SentCheckworthinessResponse(LLMResponse):
    checkworthiness: list[float]


class SentCheckworthinessOutputParser(BaseOutputParser[SentCheckworthinessResponse]):
    def parse(self, text: str) -> dict:
        output = text.strip().lower()
        return SentCheckworthinessResponse(messages=text, checkworthiness=[1.0 if re.search("yes", rsb) is not None else 0.0 for rsb in output.split(",")])

    def _type(self) -> str:
        return "sent-checkworthiness"


@Step.register("sent-checkworthiness")
class SentCheckworthinessStep(Step):
    """ """
    @overrides
    def get_prompt_template(self) -> Runnable:
        """ """
        return ChatPromptTemplate.from_messages(
            [
                ("human", CHECKWORTHY_PROMPT)
            ]
        )

    @overrides
    def get_output_parser(self) -> BaseOutputParser:
        """ """
        return SentCheckworthinessOutputParser()
