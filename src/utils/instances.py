"""
"""

from dataclasses import dataclass, field
from langchain_interface.instances import Instance


@dataclass(frozen=True, eq=True)
class InContextExample(Instance):
    input_text: str
    generation: str


@dataclass(frozen=True, eq=True)
class ScorerInstance(Instance):
    text: str
    source_text: None | str
    topic: None | str


@dataclass(frozen=True, eq=True)
class DedupScorerInstance(ScorerInstance):
    in_sent_claim_idx: int
    from_sent_idx: int
    sent: str
    sent_checkworthy: float
    claim_checkworthy: float


@dataclass(frozen=True, eq=True)
class DecontextScorerInstance(ScorerInstance):
    sent: str

@dataclass(frozen=True, eq=True)
class RelevancyScorerInstance(ScorerInstance):
    sent: str


@dataclass(frozen=True, eq=True)
class LLMQueryInstance(Instance):
    id: int | None = None
    input: str | None = None
    output: str | None = None


@dataclass(frozen=True, eq=True)
class DecontextInstance(LLMQueryInstance):
    sentence: str | None = ""

@dataclass(frozen=True, eq=True)
class RelevancyInstance(LLMQueryInstance):
    question: str | None = ""
    sentence: str | None = ""

@dataclass(frozen=True, eq=True)
class NextSearchInstance(LLMQueryInstance):
    knowledge: list[str] = field(default_factory=list)
