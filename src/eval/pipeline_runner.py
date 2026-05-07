from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.data.mbeir_loader import MBEIRTaskSpec, load_single_task_bundle
from src.data.schema import RetrievalHit
from src.eval.metrics import evaluate_run, qrels_to_lookup
from src.io.results import write_json, write_jsonl
from src.rerank.agent_personas import DEFAULT_PERSONA_NAMES, resolve_personas
from src.rerank.base import BaseReranker
from src.rerank.multi_agent_debate import MultiAgentDebateReranker
from src.rerank.multi_agent_voting import MultiAgentVotingReranker
from src.rerank.single_agent_api import (
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    SingleAgentAPIReranker,
)
from src.retrieval.index import BruteForceIndex
from src.retrieval.mm_embed_retriever import MMEmbedConfig, MMEmbedRetriever


RerankerType = Literal["single", "multi_vote", "multi_debate"]


@dataclass(slots=True)
class PipelineConfig:
    dataset_root: Path
    output_dir: Path
    task_name: str = "mscoco"
    query_file: Path | None = None
    candidate_file: Path | None = None
    qrels_file: Path | None = None
    split: str = "val"
    pool_scope: str = "local"
    debug_max_queries: int | None = 100
    debug_max_candidates: int | None = None
    instruction_index: int = 0
    top_k: int = 10
    rerank_top_k: int = 10
    mmembed_model_path: str = "/u/wzhan/MM-Embed"
    mmembed_batch_size: int = 8
    enable_rerank: bool = True
    reranker_model: str | None = None
    reranker_api_key_env: str = "OPENAI_API_KEY"
    reranker_base_url: str = "https://api.openai.com/v1"
    reranker_supports_logprobs: bool = False
    reranker_type: RerankerType = "single"
    agent_personas: list[str] = field(default_factory=lambda: list(DEFAULT_PERSONA_NAMES))
    aggregation: str = "mean"
    agent_weights: list[float] | None = None
    debate_rounds: int = 2
    require_qrels: bool = True


def _build_reranker(config: PipelineConfig) -> BaseReranker:
    if not config.reranker_model:
        raise RuntimeError("Reranking is enabled but no reranker model was configured.")
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            model=config.reranker_model,
            api_key_env=config.reranker_api_key_env,
            base_url=config.reranker_base_url,
            supports_logprobs=config.reranker_supports_logprobs,
        )
    )
    if config.reranker_type == "single":
        return SingleAgentAPIReranker(client)
    if config.reranker_type == "multi_vote":
        personas = resolve_personas(config.agent_personas, weights=config.agent_weights)
        return MultiAgentVotingReranker(client, personas, aggregation=config.aggregation)
    if config.reranker_type == "multi_debate":
        personas = resolve_personas(config.agent_personas, weights=config.agent_weights)
        return MultiAgentDebateReranker(
            client,
            personas,
            rounds=config.debate_rounds,
            aggregation=config.aggregation,
        )
    raise ValueError(f"Unknown reranker_type: {config.reranker_type!r}")


def _build_task_spec(config: PipelineConfig) -> MBEIRTaskSpec:
    return MBEIRTaskSpec(
        dataset_root=config.dataset_root,
        task_name=config.task_name,
        query_file=config.query_file,
        candidate_file=config.candidate_file,
        qrels_file=config.qrels_file,
        split=config.split,
        pool_scope=config.pool_scope,
        instruction_index=config.instruction_index,
        debug_max_queries=config.debug_max_queries,
        debug_max_candidates=config.debug_max_candidates,
        require_qrels=config.require_qrels,
    )


def _make_output_dir(config: PipelineConfig) -> Path:
    task_dir = config.output_dir / config.task_name / config.split
    task_dir.mkdir(parents=True, exist_ok=True)
    return task_dir


def _serialize_hits(bundle, retrieval_hits_by_qid, rerank_hits_by_qid):
    rows: list[dict[str, Any]] = []
    for query in bundle.queries:
        retrieval_hits = retrieval_hits_by_qid.get(query.qid, [])
        rerank_hits = rerank_hits_by_qid.get(query.qid, [])
        rows.append(
            {
                "qid": query.qid,
                "task_name": query.task_name,
                "instruction": query.instruction,
                "query_text": query.text,
                "query_image_path": str(query.image_path) if query.image_path else None,
                "positive_ids": query.positive_ids,
                "retrieval_hits": retrieval_hits,
                "rerank_hits": rerank_hits,
            }
        )
    return rows


def _build_run_from_hits(hits_by_qid: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    return {qid: [hit["did"] for hit in hits] for qid, hits in hits_by_qid.items()}


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    bundle = load_single_task_bundle(_build_task_spec(config))
    retriever = MMEmbedRetriever(
        MMEmbedConfig(
            model_name_or_path=config.mmembed_model_path,
            batch_size=config.mmembed_batch_size,
        )
    )

    candidate_lookup = {candidate.did: candidate for candidate in bundle.candidates}
    candidate_embeddings = retriever.encode_candidates(bundle.candidates)
    query_embeddings = retriever.encode_queries(bundle.queries)
    index = BruteForceIndex(
        candidate_ids=[candidate.did for candidate in bundle.candidates],
        candidate_embeddings=candidate_embeddings,
    )

    raw_hits = index.search(query_embeddings, config.top_k)
    retrieval_hits_by_qid: dict[str, list[dict[str, Any]]] = {}
    for query, hits in zip(bundle.queries, raw_hits, strict=True):
        retrieval_hits_by_qid[query.qid] = [
            {"did": hit.did, "score": hit.score, "rank": hit.rank}
            for hit in hits
        ]

    rerank_hits_by_qid = {qid: list(hits) for qid, hits in retrieval_hits_by_qid.items()}
    rerank_metrics: dict[str, float] | None = None

    if config.enable_rerank:
        reranker = _build_reranker(config)
        rerank_hits_by_qid = {}
        for query in bundle.queries:
            hits = retrieval_hits_by_qid.get(query.qid, [])[: config.rerank_top_k]
            paired_hits = [(candidate_lookup[hit["did"]], hit) for hit in hits if hit["did"] in candidate_lookup]
            candidate_batch = [candidate for candidate, _ in paired_hits]
            scored = reranker.score_candidates(
                query,
                candidate_batch,
                [
                    RetrievalHit(did=hit["did"], score=hit["score"], rank=hit["rank"])
                    for _, hit in paired_hits
                ],
            )
            reranked = [
                {
                    "did": result.did,
                    "retrieval_score": result.retrieval_score,
                    "rerank_score": result.rerank_score,
                    "score": result.final_score,
                    "rank": result.rank,
                    "metadata": result.metadata,
                }
                for result in scored
            ]
            if len(hits) > len(reranked):
                for offset, hit in enumerate(hits[len(reranked) :], start=len(reranked) + 1):
                    reranked.append(
                        {
                            "did": hit["did"],
                            "retrieval_score": hit["score"],
                            "rerank_score": hit["score"],
                            "score": hit["score"],
                            "rank": offset,
                            "metadata": {"mode": "retrieval_fallback"},
                        }
                    )
            rerank_hits_by_qid[query.qid] = reranked

    qrels_lookup = qrels_to_lookup(bundle.qrels)
    retrieval_metrics = evaluate_run(
        _build_run_from_hits(retrieval_hits_by_qid),
        qrels_lookup,
        recall_ks=(5, config.top_k),
    )
    if config.enable_rerank:
        rerank_metrics = evaluate_run(
            _build_run_from_hits(rerank_hits_by_qid),
            qrels_lookup,
            recall_ks=(5, config.top_k),
        )

    output_dir = _make_output_dir(config)
    write_json(output_dir / "config.json", asdict(config))
    write_json(output_dir / "dataset_bundle.json", {
        "task_name": bundle.task_name,
        "dataset_name": bundle.dataset_name,
        "split": bundle.split,
        "query_file": str(bundle.query_file),
        "candidate_file": str(bundle.candidate_file),
        "qrels_file": str(bundle.qrels_file) if bundle.qrels_file else None,
        "query_count": len(bundle.queries),
        "candidate_count": len(bundle.candidates),
        "qrel_count": len(bundle.qrels),
    })
    write_json(output_dir / "metrics.json", {
        "retrieval": retrieval_metrics,
        "rerank": rerank_metrics,
    })
    write_jsonl(output_dir / "per_query_results.jsonl", _serialize_hits(bundle, retrieval_hits_by_qid, rerank_hits_by_qid))

    return {
        "bundle": bundle,
        "retrieval_metrics": retrieval_metrics,
        "rerank_metrics": rerank_metrics,
        "output_dir": output_dir,
    }
