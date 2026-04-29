from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.schema import RetrievalHit


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return embeddings / norms


@dataclass(slots=True)
class BruteForceIndex:
    candidate_ids: list[str]
    candidate_embeddings: np.ndarray

    def __post_init__(self) -> None:
        self.candidate_embeddings = _normalize_rows(self.candidate_embeddings.astype(np.float32, copy=False))

    def search(self, query_embeddings: np.ndarray, top_k: int) -> list[list[RetrievalHit]]:
        if query_embeddings.size == 0:
            return []
        normalized_queries = _normalize_rows(query_embeddings.astype(np.float32, copy=False))
        scores = normalized_queries @ self.candidate_embeddings.T
        top_k = min(top_k, len(self.candidate_ids))
        top_indices = np.argpartition(-scores, kth=top_k - 1, axis=1)[:, :top_k]

        all_hits: list[list[RetrievalHit]] = []
        for row_id, row_indices in enumerate(top_indices):
            ranked = sorted(
                (
                    RetrievalHit(
                        did=self.candidate_ids[index],
                        score=float(scores[row_id, index]),
                        rank=0,
                    )
                    for index in row_indices
                ),
                key=lambda hit: hit.score,
                reverse=True,
            )
            for rank, hit in enumerate(ranked, start=1):
                hit.rank = rank
            all_hits.append(ranked)
        return all_hits
