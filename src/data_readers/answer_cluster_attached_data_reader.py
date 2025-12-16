"""
"""

from functools import lru_cache
from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass, field


@dataclass(frozen=True, eq=True)
class AttachingAnswer:
    answer: str
    answer_id: int


@dataclass(eq=True)
class AnswerAttachedCluster:
    cluster_name: str
    answers: list[AttachingAnswer]
    multiplicity: int = field(init=False)

    def __post_init__(self):
        self.multiplicity = len(self.answers)


@dataclass(frozen=True, eq=True)
class AnswerClusterAttachedItem:
    question: str
    topic: str
    answer_template: str
    filtered_answers: list[str]
    clusters: list[AnswerAttachedCluster]


class AnswerClusterAttachedDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _parse_item(self, line_text: str) -> AnswerClusterAttachedItem:
        """ """
        line_dict = json.loads(line_text)
        # line_dict.pop("messages")
        return AnswerClusterAttachedItem(
            question=line_dict["question"],
            topic=line_dict["topic"],
            answer_template=line_dict["answer_template"],
            filtered_answers=line_dict["filtered_answers"],
            clusters=[
                AnswerAttachedCluster(
                    cluster_name=cluster["cluster"],
                    answers=[
                        AttachingAnswer(
                            answer=attaching_answer["answer"],
                            answer_id=attaching_answer["aidx"]
                        )
                        for attaching_answer in cluster["answers"]
                    ]
                )
                for cluster in line_dict["clusters"]
            ]
        )

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[AnswerClusterAttachedItem]:
        with open(file_path, encoding="utf-8") as file_:
            return [self._parse_item(line) for line in file_]

    def __iter__(self) -> Iterable[AnswerClusterAttachedItem]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
