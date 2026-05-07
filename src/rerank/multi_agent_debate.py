"""Multi-agent rerank with round-based debate.

Round 1: every persona scores the (query, candidate) pair independently, just
like :class:`MultiAgentVotingReranker`.

Round k > 1: each persona is shown the previous round's verdicts from every
agent (label, score, brief reason) appended to the user prompt. The agent may
revise its own verdict in light of the disagreement.

Final aggregation uses the last round's verdicts only; the full history is
preserved in ``RerankResult.metadata['debate_trace']`` for case studies.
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


def _format_prior_round(round_index: int, verdicts: list[dict[str, Any]]) -> str:
    lines = [f"Round {round_index} verdicts from all agents (including yourself):"]
    for verdict in verdicts:
        reason = verdict.get("reason", "").strip().replace("\n", " ")
        if len(reason) > 280:
            reason = reason[:277] + "..."
        lines.append(
            f"- agent={verdict['persona']} | label={verdict['label']} | "
            f"score={verdict['score']:.2f} | reason={reason}"
        )
    return "\n".join(lines)


def _build_debate_context(
    history: list[list[dict[str, Any]]],
    persona_name: str,
) -> str:
    if not history:
        return ""
    parts: list[str] = []
    for round_index, round_verdicts in enumerate(history, start=1):
        parts.append(_format_prior_round(round_index, round_verdicts))
    parts.append(
        f"You are agent '{persona_name}'. Considering all the verdicts above, "
        "decide your own final verdict for this same (query, candidate) pair. "
        "You may stand by your previous answer or revise it. Reply with the same "
        "JSON schema as before."
    )
    return "\n\n".join(parts)


class MultiAgentDebateReranker(BaseReranker):
    """Round-based multi-agent debate reranker."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        personas: list[AgentPersona],
        *,
        rounds: int = 2,
        aggregation: str = "mean",
        agent_max_tokens: int = 384,
    ) -> None:
        if not personas:
            raise ValueError("MultiAgentDebateReranker requires at least one persona.")
        if rounds < 1:
            raise ValueError("rounds must be >= 1.")
        if aggregation not in valid_aggregations():
            raise ValueError(
                f"Unknown aggregation '{aggregation}'. Valid: {', '.join(valid_aggregations())}."
            )
        self.client = client
        self.personas = personas
        self.rounds = rounds
        self.aggregation = aggregation
        self.agent_max_tokens = agent_max_tokens

    def _score_with_persona(
        self,
        query: QuerySample,
        candidate: CandidateSample,
        persona: AgentPersona,
        history: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        debate_context = _build_debate_context(history, persona.name) if history else None
        messages = build_chat_messages(
            query,
            candidate,
            system_prompt_override=persona.system_prompt,
            structured=True,
            extra_user_text=debate_context,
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
        history: list[list[dict[str, Any]]] = []
        for _ in range(self.rounds):
            round_verdicts = [
                self._score_with_persona(query, candidate, persona, history)
                for persona in self.personas
            ]
            history.append(round_verdicts)

        last_round = history[-1]
        weights = [verdict["weight"] for verdict in last_round] if self.aggregation == "weighted_mean" else None
        final_score, final_label, agg_meta = aggregate(last_round, self.aggregation, weights=weights)

        return RerankResult(
            did=candidate.did,
            retrieval_score=retrieval_score,
            rerank_score=final_score,
            final_score=final_score,
            rank=0,
            metadata={
                "mode": "multi_agent_debate",
                "label": final_label,
                "rounds": self.rounds,
                "aggregation": agg_meta,
                "debate_trace": history,
                "agent_count": len(self.personas),
            },
        )
