""" """

from functools import lru_cache
from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass
class AnswerPhraseSampleItem:
    question: str
    topic: str
    back_ref_id: int
    cidx: int
    answer_template: str
    placeholder_start: int
    placeholder_end: int
    answers: list[str]


class AnswerPhraseSampleDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _parse_item(self, line_text: str) -> AnswerPhraseSampleItem:
        """ """
        line_dict = json.loads(line_text)
        # line_dict.pop("messages")
        return AnswerPhraseSampleItem(
            **line_dict
        )

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[AnswerPhraseSampleItem]:
        with open(file_path, encoding="utf-8") as file_:
            return [self._parse_item(line) for line in file_]

    def __iter__(self) -> Iterable[AnswerPhraseSampleItem]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
