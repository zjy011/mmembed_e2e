from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dataset-root", required=True, help="Local path to the cloned M-BEIR dataset.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs"), help="Directory to save outputs.")
    parser.add_argument("--task-name", default="mscoco", help="Task substring used to discover query/candidate files.")
    parser.add_argument("--query-file", default=None, help="Optional explicit query jsonl path.")
    parser.add_argument("--candidate-file", default=None, help="Optional explicit candidate pool jsonl path.")
    parser.add_argument("--qrels-file", default=None, help="Optional explicit qrels path.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test", "union_train"], help="M-BEIR split.")
    parser.add_argument("--pool-scope", default="local", choices=["local", "global"], help="Candidate pool scope.")
    parser.add_argument("--debug-max-queries", type=int, default=100, help="Limit the number of queries for debugging.")
    parser.add_argument("--debug-max-candidates", type=int, default=None, help="Optional limit for candidate pool size during smoke tests.")
    parser.add_argument("--instruction-index", type=int, default=0, help="Which MM-Embed instruction variant to use.")
    parser.add_argument("--top-k", type=int, default=10, help="Retriever top-k.")
    parser.add_argument("--mmembed-model-path", default="/u/wzhan/MM-Embed", help="Local MM-Embed repo path.")
    parser.add_argument("--mmembed-batch-size", type=int, default=8, help="MM-Embed encoding batch size.")
    parser.add_argument(
        "--allow-missing-qrels",
        action="store_true",
        help=(
            "Explicit opt-out: continue even when no qrels can be located for the task. "
            "Without qrels every evaluation metric is 0, so this is almost always wrong; "
            "use only for debugging / smoke tests."
        ),
    )
    return parser


def add_multi_agent_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add reranker-type / persona / aggregation / debate args.

    Shared by every script that can drive a reranker. Defaults are chosen so
    that omitting these flags keeps the legacy single-agent behavior.
    """
    parser.add_argument(
        "--reranker-type",
        default="single",
        choices=["single", "multi_vote", "multi_debate"],
        help="Which reranker implementation to use.",
    )
    parser.add_argument(
        "--agent-personas",
        default=None,
        help=(
            "Comma-separated list of persona names from src/rerank/agent_personas.py. "
            "Only used when --reranker-type is multi_vote or multi_debate. "
            "Defaults to the registered DEFAULT_PERSONA_NAMES trio."
        ),
    )
    parser.add_argument(
        "--aggregation",
        default="mean",
        choices=["mean", "weighted_mean", "majority"],
        help="How to combine per-agent scores into a final rerank score.",
    )
    parser.add_argument(
        "--agent-weights",
        default=None,
        help="Optional comma-separated floats matching --agent-personas, used by weighted_mean.",
    )
    parser.add_argument(
        "--debate-rounds",
        type=int,
        default=2,
        help="Number of debate rounds when --reranker-type=multi_debate.",
    )
    return parser


def parse_csv_strings(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items if items else None


def parse_csv_floats(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    return [float(item) for item in raw.split(",") if item.strip()]
