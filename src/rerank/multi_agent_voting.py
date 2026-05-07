"""Multi-agent rerank by parallel voting / score aggregation.

For each (query, candidate) pair, every agent persona scores the pair
independently using the same backbone model with a persona-specific system
prompt. Per-agent verdicts are then combined via one of the strategies in
:mod:`src.rerank.aggregator`.

The implementation is intentionally synchronous to keep the framework simple
and free of extra dependencies; agents fire one HTTP request at a time, sharing
the same throttled :class:`OpenAICompatibleClient`.
"""

from __future__ import annotations

import time
from typing import Any

from src.data.schema import CandidateSample, QuerySample, RerankResult
from src.rerank.agent_personas import AgentPersona
from src.rerank.aggregator import aggregate, valid_aggregations
from src.rerank.base import BaseReranker
from src.rerank.single_agent_api import (
    OpenAICompatibleClient,
    build_chat_messages,
    parse_structured_response,
)


class MultiAgentVotingReranker(BaseReranker):
    """Run N persona agents per (query, candidate) and aggregate their scores."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        personas: list[AgentPersona],
        *,
        aggregation: str = "mean",
        agent_max_tokens: int = 256,
    ) -> None:
        if not personas:
            raise ValueError("MultiAgentVotingReranker requires at least one persona.")
        if aggregation not in valid_aggregations():
            raise ValueError(
                f"Unknown aggregation '{aggregation}'. Valid: {', '.join(valid_aggregations())}."
            )
        self.client = client
        self.personas = personas
        self.aggregation = aggregation
        self.agent_max_tokens = agent_max_tokens

    def _score_with_persona(
        self,
        query: QuerySample,
        candidate: CandidateSample,
        persona: AgentPersona,
    ) -> dict[str, Any]:
        messages = build_chat_messages(
            query,
            candidate,
            system_prompt_override=persona.system_prompt,
            structured=True,
        )
        started = time.monotonic()
        response = self.client.chat(
            messages,
            response_format={"type": "json_object"},
            max_tokens=self.agent_max_tokens,
        )
        elapsed = time.monotonic() - started
        label, score, reason, parse_method = parse_structured_response(response)
        return {
            "persona": persona.name,
            "label": label,
            "score": score,
            "reason": reason,
            "weight": persona.weight,
            "latency_seconds": elapsed,
            "parse_method": parse_method,
        }

    def score_candidate(
        self,
        query: QuerySample,
        candidate: CandidateSample,
        retrieval_score: float,
    ) -> RerankResult:
        per_agent = [self._score_with_persona(query, candidate, persona) for persona in self.personas]
        weights = [verdict["weight"] for verdict in per_agent] if self.aggregation == "weighted_mean" else None
        final_score, final_label, agg_meta = aggregate(per_agent, self.aggregation, weights=weights)

        return RerankResult(
            did=candidate.did,
            retrieval_score=retrieval_score,
            rerank_score=final_score,
            final_score=final_score,
            rank=0,
            metadata={
                "mode": "multi_agent_vote",
                "label": final_label,
                "aggregation": agg_meta,
                "per_agent": per_agent,
                "agent_count": len(per_agent),
            },
        )
