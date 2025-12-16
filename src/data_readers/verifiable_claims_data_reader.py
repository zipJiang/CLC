""" """


from functools import lru_cache
from collections.abc import Iterable
import ujson as json
from dataclasses import dataclass


@dataclass
class ClaimExtraction:
    generation: str
    topic: str
    tag: str
    claims: list[str]


class VerifiableClaimsDataReader:
    def __init__(self, data_path: list[str] | str):
        if not isinstance(data_path, list):
            data_path = [data_path]

        self._data_paths = data_path

    def _parse_item(self, line_text: str) -> ClaimExtraction:
        """ """
        item = json.loads(line_text)
        return ClaimExtraction(
            generation=item["response"],
            tag=item["prompt_source"],
            claims=item["all_claims"]
        )

    @lru_cache(maxsize=3)
    def _read_file(self, file_path: str) -> list[ClaimExtraction]:
        with open(file_path, encoding="utf-8") as file_:
            return [self._parse_item(line) for line in file_]

    def __iter__(self) -> Iterable[ClaimExtraction]:
        for file_path in self._data_paths:
            for item in self._read_file(file_path):
                yield item
