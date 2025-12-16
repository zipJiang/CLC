""" Read the data for scoring in the SimpleQA task. """

from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass(eq=True)
class BackOff:
    score: float
    backoff: str
    multiplicity: int


@dataclass(eq=True)
class SimpleQAScoredQuestion:
    index: int
    question: str
    gold_answer: str
    answer_type: str
    backoffs: list[BackOff]


class SimpleQAScoringDataReader:

    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _read_file(self, file_path: str) -> list[SimpleQAScoredQuestion]:
        """ """

        with open(file_path, encoding="utf-8") as file_:
            datalist = []

            for line in file_:
                data = json.loads(line)
                backoffs = [
                    BackOff(**backoff) for backoff in data["claims"]
                ]
                datalist.append(
                    SimpleQAScoredQuestion(
                        index=data["index"],
                        question=data["question"],
                        gold_answer=data["gold_answer"],
                        answer_type=data["answer_type"],
                        backoffs=backoffs
                    )
                )

        return datalist

    def __iter__(self) -> Iterable[SimpleQAScoredQuestion]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
