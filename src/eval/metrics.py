from __future__ import annotations

import math
from collections import defaultdict


def qrels_to_lookup(qrels: list[tuple[str, str, int]] | list[object]) -> dict[str, dict[str, int]]:
    lookup: dict[str, dict[str, int]] = defaultdict(dict)
    for record in qrels:
        qid = getattr(record, "qid")
        did = getattr(record, "did")
        label = int(getattr(record, "label"))
        lookup[qid][did] = label
    return dict(lookup)


def recall_at_k(predicted_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(predicted_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(predicted_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, did in enumerate(predicted_ids, start=1):
        if did in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(predicted_ids: list[str], label_lookup: dict[str, int], k: int) -> float:
    gains = [label_lookup.get(did, 0) for did in predicted_ids[:k]]
    dcg = sum((2**gain - 1) / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal_gains = sorted(label_lookup.values(), reverse=True)[:k]
    if not ideal_gains:
        return 0.0
    idcg = sum((2**gain - 1) / math.log2(index + 2) for index, gain in enumerate(ideal_gains))
    return dcg / idcg if idcg else 0.0


def evaluate_run(
    run: dict[str, list[str]],
    qrels_lookup: dict[str, dict[str, int]],
    *,
    recall_ks: tuple[int, ...] = (5, 10),
    ndcg_k: int = 10,
) -> dict[str, float]:
    recall_scores: dict[int, list[float]] = {k: [] for k in sorted(set(recall_ks))}
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []

    for qid, predicted_ids in run.items():
        labels = qrels_lookup.get(qid, {})
        relevant_ids = {did for did, label in labels.items() if label > 0}
        for recall_k in recall_scores:
            recall_scores[recall_k].append(recall_at_k(predicted_ids, relevant_ids, recall_k))
        reciprocal_ranks.append(reciprocal_rank(predicted_ids, relevant_ids))
        ndcgs.append(ndcg_at_k(predicted_ids, labels, ndcg_k))

    denominator = max(len(run), 1)
    metrics = {
        "MRR": sum(reciprocal_ranks) / denominator,
        f"nDCG@{ndcg_k}": sum(ndcgs) / denominator,
        "query_count": float(len(run)),
    }
    for recall_k, values in recall_scores.items():
        metrics[f"Recall@{recall_k}"] = sum(values) / denominator
    return metrics
