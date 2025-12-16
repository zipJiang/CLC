""" """

from abc import ABC, abstractmethod
from typing import Any


class BaseTemplate(ABC):
    """ """
    def __init__(
        self,
    ):
        """ """
        super().__init__()

    @abstractmethod
    def get_prompt_template(self, **kwargs) -> list[dict[str, Any]] | str:
        """ """

        raise NotImplementedError("This method must be implemented in the derived class.")

    @abstractmethod
    def get_completion_template(
        self,
        **kwargs
    ) -> list[dict[str, Any]] | str:
        """ """

        raise NotImplementedError("This method must be implemented in the derived class.")
