from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def normalize_modality(raw: str | None) -> str:
    if not raw:
        return "text"
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not parts:
        return "text"
    return ",".join(parts)


@dataclass(slots=True)
class QuerySample:
    qid: str
    task_name: str
    dataset_name: str
    split: str
    instruction: str | None
    text: str | None
    image_path: Path | None
    modality: str
    src_content: Mapping[str, Any] | str | None = None
    positive_ids: list[str] = field(default_factory=list)
    negative_ids: list[str] = field(default_factory=list)

    def as_mmembed_input(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.text:
            payload["txt"] = self.text
        if self.image_path:
            payload["img"] = self.image_path
        return payload


@dataclass(slots=True)
class CandidateSample:
    did: str
    task_name: str
    dataset_name: str
    text: str | None
    image_path: Path | None
    modality: str
    src_content: Mapping[str, Any] | str | None = None

    def as_mmembed_input(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.text:
            payload["txt"] = self.text
        if self.image_path:
            payload["img"] = self.image_path
        return payload


@dataclass(slots=True)
class QrelRecord:
    qid: str
    did: str
    label: int


@dataclass(slots=True)
class TaskBundle:
    task_name: str
    dataset_name: str
    split: str
    query_file: Path
    candidate_file: Path
    qrels_file: Path | None
    queries: list[QuerySample]
    candidates: list[CandidateSample]
    qrels: list[QrelRecord]


@dataclass(slots=True)
class RetrievalHit:
    did: str
    score: float
    rank: int


@dataclass(slots=True)
class RerankResult:
    did: str
    retrieval_score: float
    rerank_score: float
    final_score: float
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)
