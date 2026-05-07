"""Aggregation strategies for combining per-agent rerank verdicts.

Each strategy takes a list of per-agent verdicts (one per persona, all for the
same query/candidate pair) and returns a final ``(score, label, metadata)``
triple that is later wrapped into a ``RerankResult``.

A per-agent verdict is a small dict produced by the multi-agent rerankers:
    {
        "persona": str,         # persona name
        "label": str,           # "True" / "False"
        "score": float,         # in [0, 1], 1 == strongly relevant
        "reason": str,          # raw model rationale (may be empty)
        "weight": float,        # persona weight (defaults to 1.0)
    }
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence


AgentVerdict = dict[str, Any]
AggregatorOutput = tuple[float, str, dict[str, Any]]


_VALID_AGGREGATIONS: tuple[str, ...] = ("mean", "weighted_mean", "majority")


def _coerce_label(value: Any) -> str:
    text = str(value).strip().lower()
    return "True" if text == "true" else "False"


def _coerce_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    return min(max(score, 0.0), 1.0)


def _normalize_verdicts(verdicts: Iterable[AgentVerdict]) -> list[AgentVerdict]:
    normalized: list[AgentVerdict] = []
    for verdict in verdicts:
        normalized.append(
            {
                "persona": str(verdict.get("persona", "")),
                "label": _coerce_label(verdict.get("label", "False")),
                "score": _coerce_score(verdict.get("score", 0.0)),
                "reason": str(verdict.get("reason", "")),
                "weight": float(verdict.get("weight", 1.0)),
            }
        )
    return normalized


def aggregate_mean(verdicts: Sequence[AgentVerdict]) -> AggregatorOutput:
    """Plain arithmetic mean of per-agent scores."""
    normalized = _normalize_verdicts(verdicts)
    if not normalized:
        return 0.0, "False", {"strategy": "mean", "reason": "no agents responded"}
    final_score = sum(v["score"] for v in normalized) / len(normalized)
    final_label = "True" if final_score >= 0.5 else "False"
    return final_score, final_label, {
        "strategy": "mean",
        "agent_scores": [v["score"] for v in normalized],
        "agent_labels": [v["label"] for v in normalized],
    }


def aggregate_weighted_mean(
    verdicts: Sequence[AgentVerdict],
    weights: Sequence[float] | None = None,
) -> AggregatorOutput:
    """Weighted mean of per-agent scores.

    If ``weights`` is None, the weight stored on each verdict is used (defaults
    to 1.0 each). If ``weights`` is provided, its length must match.

    A non-positive total weight (e.g. all-zero or negative weights) raises
    rather than silently degrading to a plain mean -- otherwise an ablation
    that meant to mute some agents would produce numbers that look like the
    weighted run but are actually equivalent to ``mean``.
    """
    normalized = _normalize_verdicts(verdicts)
    if not normalized:
        return 0.0, "False", {"strategy": "weighted_mean", "reason": "no agents responded"}

    if weights is not None:
        if len(weights) != len(normalized):
            raise ValueError(
                f"weights length ({len(weights)}) does not match number of agents "
                f"({len(normalized)})."
            )
        effective_weights = [float(w) for w in weights]
    else:
        effective_weights = [v["weight"] for v in normalized]

    weight_sum = sum(effective_weights)
    if weight_sum <= 0:
        raise ValueError(
            "Total weight in aggregate_weighted_mean must be > 0, got "
            f"{weight_sum} (weights={effective_weights}). Either pick non-zero "
            "weights or switch --aggregation to 'mean'."
        )

    final_score = sum(v["score"] * w for v, w in zip(normalized, effective_weights, strict=True)) / weight_sum
    final_label = "True" if final_score >= 0.5 else "False"
    return final_score, final_label, {
        "strategy": "weighted_mean",
        "agent_scores": [v["score"] for v in normalized],
        "agent_weights": effective_weights,
    }


def aggregate_majority_then_score(verdicts: Sequence[AgentVerdict]) -> AggregatorOutput:
    """Majority vote on True/False label, mean score breaks ties.

    The final score is forced into ``[0, 0.49]`` for False and ``[0.5, 1.0]`` for
    True so that downstream sorting puts every True before every False, while
    still preserving intra-bucket ordering by mean score.
    """
    normalized = _normalize_verdicts(verdicts)
    if not normalized:
        return 0.0, "False", {"strategy": "majority", "reason": "no agents responded"}

    true_votes = sum(1 for v in normalized if v["label"] == "True")
    false_votes = len(normalized) - true_votes
    mean_score = sum(v["score"] for v in normalized) / len(normalized)

    if true_votes > false_votes:
        final_label = "True"
        final_score = max(0.5, mean_score)
    elif false_votes > true_votes:
        final_label = "False"
        final_score = min(0.49, mean_score)
    else:
        final_label = "True" if mean_score >= 0.5 else "False"
        final_score = mean_score

    return final_score, final_label, {
        "strategy": "majority",
        "true_votes": true_votes,
        "false_votes": false_votes,
        "mean_score": mean_score,
    }


def aggregate(
    verdicts: Sequence[AgentVerdict],
    strategy: str,
    weights: Sequence[float] | None = None,
) -> AggregatorOutput:
    """Dispatch to one of the named aggregation strategies."""
    if strategy == "mean":
        return aggregate_mean(verdicts)
    if strategy == "weighted_mean":
        return aggregate_weighted_mean(verdicts, weights)
    if strategy == "majority":
        return aggregate_majority_then_score(verdicts)
    raise ValueError(
        f"Unknown aggregation strategy '{strategy}'. "
        f"Valid: {', '.join(_VALID_AGGREGATIONS)}."
    )


def valid_aggregations() -> tuple[str, ...]:
    return _VALID_AGGREGATIONS
