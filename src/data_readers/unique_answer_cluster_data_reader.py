""" """

from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass(frozen=True, eq=True)
class UniqueAnswerClusterItem:
    topic: str
    question: str
    back_ref_id: int  # Notice that back_ref_id is the one ref back to last time
    answer_template: str
    filtered_answers: list[str]
    clusters: list[str]


class UniqueAnswerClusterDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _parse_item(self, line_text: str) -> UniqueAnswerClusterItem:
        line_dict = json.loads(line_text)
        line_dict.pop("messages")
        # print(line_dict)
        return UniqueAnswerClusterItem(**line_dict)

    def _read_file(self, file_path: str) -> list[UniqueAnswerClusterItem]:
        with open(file_path, encoding="utf-8") as file_:
            return [self._parse_item(line) for line in file_]

    def __iter__(self) -> Iterable[UniqueAnswerClusterItem]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
