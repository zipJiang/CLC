""" """

from functools import lru_cache
from collections.abc import Iterable
try:
    import ujson as json
except ImportError:
    import json
from dataclasses import dataclass


@dataclass(eq=True)
class NQInstance:
    index: int
    topic: str
    answer_type: str
    question: str
    answer: str


class NQDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[NQInstance]:
        data_list = []
        with open(file_path, encoding="utf-8") as file_:
            for line in file_:
                data_list.append(NQInstance(
                    **json.loads(line)
                ))

        return data_list

    def __iter__(self) -> Iterable[NQInstance]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
