from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import add_common_args
from src.eval.pipeline_runner import PipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = add_common_args(argparse.ArgumentParser(description="Run retrieval-only baseline with MM-Embed."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        rerank_top_k=args.top_k,
        mmembed_model_path=args.mmembed_model_path,
        mmembed_batch_size=args.mmembed_batch_size,
        enable_rerank=False,
        require_qrels=not args.allow_missing_qrels,
    )
    result = run_pipeline(config)
    print(f"Output directory: {result['output_dir']}")
    print(f"Retrieval metrics: {result['retrieval_metrics']}")


if __name__ == "__main__":
    main()
