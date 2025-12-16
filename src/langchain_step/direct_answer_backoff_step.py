""" Rewrite the answer to be less specific until the model believes it is true. """

from dataclasses import dataclass
from overrides import overrides

from langchain_core.runnables.base import Runnable
from langchain.prompts import (
    ChatPromptTemplate,
)
from langchain_core.output_parsers import BaseOutputParser

# TODO: use customer downloaded examples for example selector
from langchain_interface.steps import Step
from langchain_interface.instances.instance import LLMResponse


@dataclass(frozen=True, eq=True)
class DirectAnswerBackoffRepsonse(LLMResponse):
    answer_backoff: str


class DirectAnswerBackoffOutputParser(BaseOutputParser[DirectAnswerBackoffRepsonse]):

    def parse(self, text: str) -> DirectAnswerBackoffRepsonse:
        """ """
        return DirectAnswerBackoffRepsonse(
            messages=text,
            answer_backoff=text.strip()
        )

    @property
    def _type(self) -> str:
        return "direct-answer-backoff"


class DirectAnswerBackoffStep(Step):

    @overrides
    def get_prompt_template(self) -> Runnable:
        """ """

        return ChatPromptTemplate.from_messages(
            [
                (
                    "human", (
                        'Given the question: "{question}", '
                        'your initial answer is: "{answer}" '
                        "Please rewrite the claim to be less specific until "
                        "you are at least {percentage} percent confident it is true.\n\n"
                        "Your response should only contain the rewritten claim itself, without any additional context."
                    )
                ),
            ]
        )

    @overrides
    def get_output_parser(self) -> Runnable:
        return DirectAnswerBackoffOutputParser()
