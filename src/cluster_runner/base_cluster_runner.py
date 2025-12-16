""" """

from registrable import Registrable
from abc import ABC, abstractmethod
from typing import (
    Any
)


class BaseClusterRunner(Registrable, ABC):
    """ """
    def __init__(
        self,
        targets: list[int]
    ):
        self._targets = sorted(targets, reverse=False)

    @abstractmethod
    def run(self, inputs: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        """ """
        raise NotImplementedError
