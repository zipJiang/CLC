"""
"""

from abc import ABC, abstractmethod
from typing import Any
from registrable import Registrable


class Retriever(Registrable, ABC):
    def __init__(self):
        """
        """
        super().__init__()

    @abstractmethod
    def get_passages(self, topic: str, question: str, k: int) -> list[dict[str, Any]]:
        """
        """
        raise NotImplementedError()

    def get_passages_batched(self, topics: list[str], questions: list[str], k: int) -> list[list[dict[str, Any]]]:
        """
        """

        return [self.get_passages(topic, question, k) for topic, question in zip(topics, questions)]
