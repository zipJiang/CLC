"""
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from registrable import Registrable
from ..utils.instances import ScorerInstance


class Scorer(ABC, Registrable):
    """ """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def _score(self, instance: ScorerInstance) -> dict[str, str | float]:
        """ """
        raise NotImplementedError("Override the scoring to get proper scoring.")

    def __call__(
        self,
        instance: ScorerInstance | list[ScorerInstance],
        return_raw: bool = False,
    ) -> dict[str, str | float] | float | list[dict[str, str | float]] | list[float]:
        """ """

        if not isinstance(instance, ScorerInstance):
            results = self._batch_score(instances=instance)
            if not return_raw:
                return [r["parsed"] for r in results]
            return results

        result = self._score(instance)
        if not return_raw:
            return result["parsed"]
        return result

    def _batch_score(self, instances: list[ScorerInstance]) -> list[dict[str, str | float]]:
        """ """
        return [self._score(instance) for instance in instances]

    async def _async_batch_score(self, instances: list[ScorerInstance]) -> AsyncGenerator[tuple[int, dict[str, str | float]], None]:
        """ """
        raise NotImplementedError("Override the async scoring to get proper async scoring.")
