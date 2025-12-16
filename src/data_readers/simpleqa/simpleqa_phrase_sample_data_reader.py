""" Similar to other answer cluster data but are for simple QA """


from functools import lru_cache
from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass(eq=True)
class SimpleQAPhraseSamplingInstance:
    index: int
    answer_type: str
    question: str
    gold_answer: str
    sampled_answers: list[str]


class SimpleQAPhraseSamplingDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[SimpleQAPhraseSamplingInstance]:
        with open(file_path, encoding="utf-8") as file_:
            datalist = [
                SimpleQAPhraseSamplingInstance(**json.loads(line))
                for line in file_
            ]

        return datalist

    def __iter__(self) -> Iterable[SimpleQAPhraseSamplingInstance]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
