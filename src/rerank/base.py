from __future__ import annotations

from abc import ABC, abstractmethod

from src.data.schema import CandidateSample, QuerySample, RerankResult, RetrievalHit


class BaseReranker(ABC):
    @abstractmethod
    def score_candidate(self, query: QuerySample, candidate: CandidateSample, retrieval_score: float) -> RerankResult:
        raise NotImplementedError

    def score_candidates(
        self,
        query: QuerySample,
        candidates: list[CandidateSample],
        retrieval_hits: list[RetrievalHit],
    ) -> list[RerankResult]:
        results = [
            self.score_candidate(query, candidate, hit.score)
            for candidate, hit in zip(candidates, retrieval_hits, strict=True)
        ]
        ranked = self.aggregate(results)
        for rank, result in enumerate(ranked, start=1):
            result.rank = rank
        return ranked

    def aggregate(self, scores_or_votes: list[RerankResult]) -> list[RerankResult]:
        return sorted(scores_or_votes, key=lambda item: item.final_score, reverse=True)
