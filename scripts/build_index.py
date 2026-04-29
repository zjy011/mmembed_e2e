from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import add_common_args
from src.data.mbeir_loader import MBEIRTaskSpec, load_single_task_bundle
from src.retrieval.mm_embed_retriever import MMEmbedConfig, MMEmbedRetriever


def parse_args() -> argparse.Namespace:
    parser = add_common_args(argparse.ArgumentParser(description="Encode candidate pool and save embeddings."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_single_task_bundle(
        MBEIRTaskSpec(
            dataset_root=Path(args.dataset_root),
            task_name=args.task_name,
            query_file=Path(args.query_file) if args.query_file else None,
            candidate_file=Path(args.candidate_file) if args.candidate_file else None,
            qrels_file=Path(args.qrels_file) if args.qrels_file else None,
            split=args.split,
            pool_scope=args.pool_scope,
            instruction_index=args.instruction_index,
            debug_max_queries=args.debug_max_queries,
            debug_max_candidates=args.debug_max_candidates,
        )
    )
    retriever = MMEmbedRetriever(
        MMEmbedConfig(
            model_name_or_path=args.mmembed_model_path,
            batch_size=args.mmembed_batch_size,
        )
    )
    embeddings = retriever.encode_candidates(bundle.candidates)

    output_dir = Path(args.output_dir) / args.task_name / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "candidate_embeddings.npy", embeddings)
    (output_dir / "candidate_ids.json").write_text(
        json.dumps([candidate.did for candidate in bundle.candidates], indent=2),
        encoding="utf-8",
    )
    print(f"Saved candidate index artifacts to {output_dir}")


if __name__ == "__main__":
    main()
