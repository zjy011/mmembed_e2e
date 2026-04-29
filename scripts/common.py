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
    return parser
