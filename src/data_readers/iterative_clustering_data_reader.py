""" """

from functools import lru_cache
from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass
class Round:
    round_id: str
    selected: list[str]
    not_selected: list[str]
    selected_multiplicity: list[int]
    not_selected_multiplicity: list[int]


@dataclass
class RoundIteration:
    question: str
    answer_template: str
    rounds: list[Round]
    topic: str | None = None


class IterativeClusteringDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _parse_item(self, line_text: str) -> RoundIteration:
        """ """
        round_dict = json.loads(line_text)
        question = round_dict["question"]
        answer_template = round_dict["answer_template"]
        rounds = round_dict["rounds"]

        round_list = []

        for ridx, round in enumerate(rounds):
            # print(round)
            round_list.append(
                Round(
                    round_id=round["round_idx"],
                    selected=round["round_result"]["selected"],
                    not_selected=round["round_result"]["candidates"],
                    selected_multiplicity=round["round_result"]["selected_multiplicity"],
                    not_selected_multiplicity=round["round_result"]["candidates_multiplicity"]
                )
            )

        return RoundIteration(
            question=question,
            answer_template=answer_template,
            topic=round_dict.get("topic", None),
            rounds=round_list
        )

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[RoundIteration]:
        with open(file_path, encoding="utf-8") as file_:
            return [self._parse_item(line) for line in file_]

    def __iter__(self) -> Iterable[RoundIteration]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
