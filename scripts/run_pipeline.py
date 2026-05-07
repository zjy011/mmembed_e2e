from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    add_common_args,
    add_multi_agent_args,
    parse_csv_floats,
    parse_csv_strings,
)
from src.eval.pipeline_runner import PipelineConfig, run_pipeline
from src.rerank.agent_personas import DEFAULT_PERSONA_NAMES


def parse_args() -> argparse.Namespace:
    parser = add_common_args(argparse.ArgumentParser(description="Run the MM-Embed + reranker pipeline."))
    parser.add_argument("--rerank-top-k", type=int, default=10, help="How many retrieved candidates to rerank.")
    parser.add_argument("--disable-rerank", action="store_true", help="Run retrieval-only baseline.")
    parser.add_argument("--reranker-model", default=None, help="OpenAI-compatible reranker model name.")
    parser.add_argument("--reranker-api-key-env", default="OPENAI_API_KEY", help="Env var holding API key.")
    parser.add_argument("--reranker-base-url", default="https://api.openai.com/v1", help="OpenAI-compatible API URL.")
    parser.add_argument("--reranker-supports-logprobs", action="store_true", help="Use True/False token probabilities when available.")
    add_multi_agent_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    personas = parse_csv_strings(args.agent_personas) or list(DEFAULT_PERSONA_NAMES)
    weights = parse_csv_floats(args.agent_weights)
    config = PipelineConfig(
        dataset_root=Path(args.dataset_root),
        output_dir=Path(args.output_dir),
        task_name=args.task_name,
        query_file=Path(args.query_file) if args.query_file else None,
        candidate_file=Path(args.candidate_file) if args.candidate_file else None,
        qrels_file=Path(args.qrels_file) if args.qrels_file else None,
        split=args.split,
        pool_scope=args.pool_scope,
        debug_max_queries=args.debug_max_queries,
        debug_max_candidates=args.debug_max_candidates,
        instruction_index=args.instruction_index,
        top_k=args.top_k,
        rerank_top_k=args.rerank_top_k,
        mmembed_model_path=args.mmembed_model_path,
        mmembed_batch_size=args.mmembed_batch_size,
        enable_rerank=not args.disable_rerank,
        reranker_model=args.reranker_model,
        reranker_api_key_env=args.reranker_api_key_env,
        reranker_base_url=args.reranker_base_url,
        reranker_supports_logprobs=args.reranker_supports_logprobs,
        reranker_type=args.reranker_type,
        agent_personas=personas,
        aggregation=args.aggregation,
        agent_weights=weights,
        debate_rounds=args.debate_rounds,
        require_qrels=not args.allow_missing_qrels,
    )
    result = run_pipeline(config)
    print(f"Output directory: {result['output_dir']}")
    print(f"Retrieval metrics: {result['retrieval_metrics']}")
    print(f"Rerank metrics: {result['rerank_metrics']}")


if __name__ == "__main__":
    main()
