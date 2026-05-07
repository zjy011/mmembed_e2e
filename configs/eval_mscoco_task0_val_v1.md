# Frozen Evaluation Setup: `mscoco_task0_val` v1

This is the **P0-1 baseline contract** for the multi-agent rerank study. Every
method (retriever-only, single-agent, multi-vote, multi-debate) MUST run with
the parameters below so that the resulting Recall / MRR / nDCG numbers are
strictly comparable.

If you change anything in this file, bump the version (`v1` -> `v2`) and re-run
all four methods; do not silently mix runs from different versions.

---

## 1. Dataset

- Source: `M-BEIR / mscoco_task0` (text -> image retrieval)
- Split: `val`
- Local path (relative to repo root): `data/mscoco_task0_val_full/`
- Files (auto-discovered by the loader):
  - `query/val/mbeir_mscoco_task0_val.jsonl` (24,819 queries)
  - `cand_pool/local/mbeir_mscoco_task0_val_cand_pool.jsonl` (5,000 candidates)
  - `qrels/val/mbeir_mscoco_task0_val_qrels.txt`
  - Images under `mbeir_images/mscoco_images/val2014/`

## 2. Sample sizes (frozen)

- Query subset: **first 500** (set `--debug-max-queries 500`)
- Candidate pool: **all 5,000** (do NOT set `--debug-max-candidates`)
- Retriever top-k: **10** (`--top-k 10`)
- Rerank top-k: **10** (`--rerank-top-k 10`)

The 500-query cap keeps API cost/time bounded while staying large enough that
Recall@10 differences of ~1 point are meaningful. Bump it up only if you also
re-run all four methods.

## 3. Metrics (reported)

- `Recall@5`
- `Recall@10`
- `MRR`
- `nDCG@10`

These are produced automatically by `src/eval/metrics.py` into
`outputs/<task_name>/<split>/metrics.json`.

## 4. Reranker model

- Model: `gpt-4o-mini`
- Temperature: `0.0`
- API: `https://api.openai.com/v1`
- Auth: `OPENAI_API_KEY` env var
- Logprobs path: **disabled** (`gpt-4o-mini` does not expose `True`/`False`
  token logprobs reliably; we always use the structured JSON path)

## 5. Multi-agent defaults

- Personas: `literal_grounding,holistic_semantic,devils_advocate`
  (see [src/rerank/agent_personas.py](../src/rerank/agent_personas.py))
- Aggregation: `mean`
- Debate rounds: `2`

## 6. Output layout

Each run writes to its own subdirectory under `outputs/` so the four runs do
not overwrite each other:

```text
outputs/
  retrieval_only/mscoco_task0/val/
  single_agent/mscoco_task0/val/
  multi_vote/mscoco_task0/val/
  multi_debate/mscoco_task0/val/
```

Use `--output-dir outputs/<run_label>` per command (see canonical commands
below).

## 7. Canonical commands

All four methods share the same data, query subset, retriever, and top-k. The
only knobs that change are the reranker type and the output directory.

```bash
# A) Retriever-only baseline
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --top-k 10 \
  --rerank-top-k 10 \
  --mmembed-model-path /path/to/MM-Embed \
  --disable-rerank \
  --output-dir outputs/retrieval_only

# B) Single-agent reranker (paper-style baseline)
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --top-k 10 \
  --rerank-top-k 10 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type single \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/single_agent

# C) Multi-agent weighted voting (3 personas, mean aggregation)
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --top-k 10 \
  --rerank-top-k 10 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type multi_vote \
  --agent-personas literal_grounding,holistic_semantic,devils_advocate \
  --aggregation mean \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/multi_vote

# D) Multi-agent debate (2 rounds, 3 personas)
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --top-k 10 \
  --rerank-top-k 10 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type multi_debate \
  --agent-personas literal_grounding,holistic_semantic,devils_advocate \
  --debate-rounds 2 \
  --aggregation mean \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/multi_debate
```

## 8. Cost / time guard rails (advisory)

Approximate (200 queries x 10 candidates = 2,000 (q, c) pairs per method):

| Method        | API calls per (q, c) | Total calls (500 q) | Order-of-magnitude time on `gpt-4o-mini` |
|---------------|----------------------|---------------------|------------------------------------------|
| single        | 1                    | 5,000               | ~30-40 min serial                        |
| multi_vote    | 3                    | 15,000              | ~1.5-2 hours serial                      |
| multi_debate  | 3 * rounds (=6)      | 30,000              | ~3-4 hours serial                        |

If wall-clock becomes the bottleneck, drop `--debug-max-queries` to 200 and
re-run all four; do NOT mix sample sizes across methods.

## 9. Reproducibility checklist

- [ ] All four runs use the same `--debug-max-queries`
- [ ] All four runs use the same `--top-k` and `--rerank-top-k`
- [ ] All four runs use the same `--reranker-model` (when applicable)
- [ ] `MMEMBED_INSTRUCTIONS` (or the bundled path) points to the same
      `instructions.json` across runs
- [ ] Each run's `metrics.json` is committed alongside the report
