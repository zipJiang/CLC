""" Calculate Embedding for each node in the graph, and cluster the nodes based on the embeddings. """

from overrides import overrides
from typing import (
    Any
)
from .base_cluster_runner import BaseClusterRunner


class EmbeddingClusterRunner(BaseClusterRunner):
    def __init__(
        self,
        targets: list[int],
        model_name: str,
    ):
        super().__init__(targets=targets)
        self._model_name = model_name

    @overrides
    def run(self, inputs: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        """ """

        def _prepare_prompts(item: dict[str, Any]) -> list[str]:
            choices = item["selected"] + item["candidates"]
            return [f"the {item['answer_type'].lower()} that is {c}" for c in choices]

        number_of_choices = []
        prompts = []

        for item in inputs:
            extension = _prepare_prompts(item)
            number_of_choices.append(len(extension))
            prompts.extend(extension)

        # now pass all of the prompts to the model
        pass
