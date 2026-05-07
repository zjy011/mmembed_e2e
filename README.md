# MM-Embed E2E

This repository implements the first-stage end-to-end baseline for our project:

1. load one M-BEIR task
2. retrieve top-k candidates with MM-Embed
3. rerank top-k candidates with a single API-based agent
4. save per-query outputs and ranking metrics

The current default path is a single-task debug pipeline, which is enough to reproduce the first-stage workflow and provides a clean interface for future multi-agent voting or debate rerankers.

## Repository layout

- `src/data`: dataset schema, instruction loading, and M-BEIR task loader
- `src/retrieval`: MM-Embed wrapper and retrieval index
- `src/rerank`: paper-style pairwise reranker prompts and API client
- `src/eval`: pipeline runner and metrics
- `src/io`: result writers
- `scripts`: thin CLI entry points

## Environment setup

Python `3.10+` is recommended.

Install dependencies from the project root:

```bash
pip install -e .
```

Or install the main packages manually:

```bash
pip install datasets numpy pillow torch transformers
```

To use the Hugging Face CLI download commands below, make sure `huggingface_hub` is available:

```bash
pip install -U "huggingface_hub[cli]"
```

Then log in once:

```bash
hf auth login
```

## Storage planning

Before downloading, make sure the target disk is large enough.

- Full `MM-Embed` model weights: about `16.4 GB`
- Full `M-BEIR` dataset repo: about `176 GB`
- `M-BEIR` image archive parts alone: about `169.3 GB`
- Image extraction needs extra free space beyond the downloaded archive parts

Example storage layout:

- model path: `/path/to/hf_models/MM-Embed`
- dataset path: `/path/to/dataset/M-BEIR`

You can change these paths if your machine uses a different storage layout.

## Download MM-Embed model

Important: an initial `MM-Embed` git clone may only contain Git LFS pointer files. The pipeline needs the real weights, not the pointer files.

Recommended download command:

```bash
mkdir -p /path/to/hf_models/MM-Embed

hf download nvidia/MM-Embed \
  --local-dir /path/to/hf_models/MM-Embed
```

After the download finishes, the directory should contain all four real weight shards:

- `model-00001-of-00004.safetensors`
- `model-00002-of-00004.safetensors`
- `model-00003-of-00004.safetensors`
- `model-00004-of-00004.safetensors`

You can verify the directory size:

```bash
du -sh /path/to/hf_models/MM-Embed
```

It should be around `16G`.

## Download M-BEIR dataset

Recommended full download command:

```bash
mkdir -p /path/to/dataset/M-BEIR

hf download TIGER-Lab/M-BEIR \
  --repo-type dataset \
  --local-dir /path/to/dataset/M-BEIR
```

This downloads:

- `query/`
- `cand_pool/`
- `qrels/`
- `instructions/`
- image archive parts:
  - `mbeir_images.tar.gz.part-00`
  - `mbeir_images.tar.gz.part-01`
  - `mbeir_images.tar.gz.part-02`
  - `mbeir_images.tar.gz.part-03`

You can check the downloaded size with:

```bash
du -sh /path/to/dataset/M-BEIR
```

## Extract M-BEIR images

After all archive parts are downloaded, merge and extract them:

```bash
cd /path/to/dataset/M-BEIR

cat mbeir_images.tar.gz.part-00 \
    mbeir_images.tar.gz.part-01 \
    mbeir_images.tar.gz.part-02 \
    mbeir_images.tar.gz.part-03 > mbeir_images.tar.gz

tar -xzf mbeir_images.tar.gz
```

This should create the extracted image directory tree under the dataset root. Keep in mind that this step can temporarily require a lot of extra space because the archive parts, merged archive, and extracted files may coexist.

If disk space is tight, do not keep unnecessary duplicates after extraction.

## Default first-stage task

The current default is:

- `--task-name mscoco`
- `--split val`
- small debug subset through `--debug-max-queries`

If a task substring matches multiple files, the loader will stop and ask for more specific inputs. In that case, pass explicit paths:

- `--query-file`
- `--candidate-file`
- `--qrels-file`

## How to run

All commands below assume you are in the project root:

```bash
cd /path/to/mmembed_e2e
```

### 1. Retrieval-only baseline

```bash
python scripts/run_retrieval.py \
  --dataset-root /path/to/dataset/M-BEIR \
  --task-name mscoco \
  --split val \
  --debug-max-queries 100 \
  --mmembed-model-path /path/to/hf_models/MM-Embed
```

### 2. Retrieval + single-agent rerank

Set your API key first:

```bash
export OPENAI_API_KEY=YOUR_KEY_HERE
```

Then run:

```bash
python scripts/run_pipeline.py \
  --dataset-root /path/to/dataset/M-BEIR \
  --task-name mscoco \
  --split val \
  --debug-max-queries 100 \
  --mmembed-model-path /path/to/hf_models/MM-Embed \
  --reranker-model gpt-4o-mini
```

### 3. Build candidate embeddings only

```bash
python scripts/build_index.py \
  --dataset-root /path/to/dataset/M-BEIR \
  --task-name mscoco \
  --split val \
  --debug-max-queries 100 \
  --mmembed-model-path /path/to/hf_models/MM-Embed
```

### 4. Run reranking entry point directly

```bash
export OPENAI_API_KEY=YOUR_KEY_HERE

python scripts/run_rerank.py \
  --dataset-root /path/to/dataset/M-BEIR \
  --task-name mscoco \
  --split val \
  --debug-max-queries 100 \
  --mmembed-model-path /path/to/hf_models/MM-Embed \
  --reranker-model gpt-4o-mini
```

## Reranker types

Both `scripts/run_pipeline.py` and `scripts/run_rerank.py` accept a
`--reranker-type` switch with three options. The retriever stage is identical
across all three; only the reranker differs.

| `--reranker-type` | What it does | Extra flags |
|---|---|---|
| `single` (default) | Original paper-style single-agent reranker. One API call per (query, candidate). | none |
| `multi_vote` | Each persona scores the pair independently; per-agent scores are aggregated. | `--agent-personas`, `--aggregation`, optional `--agent-weights` |
| `multi_debate` | Round 1 = independent scoring; rounds 2..N = each persona sees the previous round's verdicts and may revise. | `--agent-personas`, `--aggregation`, `--debate-rounds` |

Default personas come from `src/rerank/agent_personas.py`:

- `literal_grounding` &mdash; verifies the literal objects/attributes/counts/relations from the query are visible in the candidate.
- `holistic_semantic` &mdash; judges overall scene/intent alignment, tolerant to incidental detail mismatches.
- `devils_advocate` &mdash; actively looks for reasons the candidate is wrong; only votes True if no concrete objection survives.

Aggregation strategies (in `src/rerank/aggregator.py`):

- `mean` &mdash; arithmetic mean of per-agent scores.
- `weighted_mean` &mdash; weighted average; weights come from `--agent-weights` (or the persona's default weight).
- `majority` &mdash; majority vote on True/False label, then mean score within the winning bucket.

### Reranker example commands

These mirror [configs/eval_mscoco_task0_val_v1.md](configs/eval_mscoco_task0_val_v1.md), which is the frozen evaluation contract for the `mscoco_task0_val` baseline study.

```bash
# A) Retriever-only baseline
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --mmembed-model-path /path/to/MM-Embed \
  --disable-rerank \
  --output-dir outputs/retrieval_only

# B) Single-agent reranker
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type single \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/single_agent

# C) Multi-agent voting
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type multi_vote \
  --agent-personas literal_grounding,holistic_semantic,devils_advocate \
  --aggregation mean \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/multi_vote

# D) Multi-agent debate
python scripts/run_pipeline.py \
  --dataset-root data/mscoco_task0_val_full \
  --task-name mscoco_task0 \
  --split val \
  --debug-max-queries 500 \
  --mmembed-model-path /path/to/MM-Embed \
  --reranker-type multi_debate \
  --agent-personas literal_grounding,holistic_semantic,devils_advocate \
  --debate-rounds 2 \
  --aggregation mean \
  --reranker-model gpt-4o-mini \
  --output-dir outputs/multi_debate
```

The per-query rerank metadata in `per_query_results.jsonl` includes:

- `metadata.per_agent` for `multi_vote` (each agent's label / score / reason).
- `metadata.debate_trace` for `multi_debate` (full per-round per-agent transcript), useful for case studies.

### MM-Embed instructions file

The query loader uses MM-Embed's `instructions.json` for the recommended
per-task query prefix. The loader resolves the file with a strict contract
(no silent fallback):

1. An explicit `path` argument passed to `resolve_instruction(...)` /
   `load_instruction_catalog(...)`. If set, the file MUST exist or the loader
   raises.
2. Otherwise the `MMEMBED_INSTRUCTIONS` environment variable is consulted:
   - Values `none` / `disabled` / empty string mean **explicit opt-out**: the
     catalog is treated as empty and every query instruction resolves to
     `None`. Use this only when you know you do not need instructions
     (e.g. a rerank-only run on `mscoco`, whose prompt template does not
     reference `{instruction}`).
   - Any other value is treated as a filesystem path and MUST exist.
3. If neither is provided, the loader raises `InstructionsConfigError`. There
   is no hard-coded path.

To get the file:

```bash
hf download nvidia/MM-Embed instructions.json --local-dir /path/to/MM-Embed
export MMEMBED_INSTRUCTIONS=/path/to/MM-Embed/instructions.json
```

For a local rerank-only run on `mscoco_task0_val` you can opt out with:

```bash
export MMEMBED_INSTRUCTIONS=none
```

## Output artifacts

Each run writes outputs under:

```text
outputs/<task_name>/<split>/
```

Files:

- `config.json`
- `dataset_bundle.json`
- `metrics.json`
- `per_query_results.jsonl`

## Common issues

### 1. MM-Embed still points to Git LFS files

If retrieval crashes with a message saying MM-Embed weights are still Git LFS pointers, it means the model path does not contain real `.safetensors` files. Re-download the model with `hf download` and make sure you pass the correct `--mmembed-model-path`.

### 2. Missing Hugging Face authentication

If a model or dataset download fails because of permissions, run:

```bash
hf auth whoami
hf auth login
```

### 3. Reranker API key is missing

If reranking is enabled, you must set an API key, for example:

```bash
export OPENAI_API_KEY=YOUR_KEY_HERE
```

If you use a different OpenAI-compatible endpoint, also pass:

```bash
--reranker-base-url YOUR_BASE_URL
```

### 4. Multiple task files match the same substring

For example, `mscoco` may map to multiple validation or test files. In that case, pass explicit files:

```bash
python scripts/run_pipeline.py \
  --dataset-root /path/to/dataset/M-BEIR \
  --query-file /path/to/query.jsonl \
  --candidate-file /path/to/cand_pool.jsonl \
  --qrels-file /path/to/qrels.tsv \
  --mmembed-model-path /path/to/hf_models/MM-Embed \
  --reranker-model gpt-4o-mini
```

### 5. Google Colab: `LlavaNextConfig is already used by a Transformers model`

Colab's default `transformers` is too new for MM-Embed's remote code. Pin the version [recommended by NVIDIA](https://huggingface.co/nvidia/MM-Embed#troubleshooting):

```bash
pip install transformers==4.42.4
rm -rf ~/.cache/huggingface/modules/transformers_modules/MM_hyphen_Embed
```

Then restart the Python process (or restart the runtime) and run the pipeline again.

## Notes for teammates

- The current code is intentionally built around a single-task debug pipeline first.
- The reranker interface is already separated from the retriever and evaluator so we can later add:
  - multi-agent voting
  - multi-agent debate
- If you reproduce on a different machine, only these paths usually need to change:
  - dataset root
  - MM-Embed model path
  - API key and reranker base URL

## Current Progress

As of the current prototype stage, we have already verified the following:

- The `MM-Embed` retriever can be loaded successfully in a dedicated environment with compatible versions of `torch`, `transformers`, and `peft`.
- A retrieval-only end-to-end smoke test has been run successfully on `M-BEIR -> MSCOCO task0 val`.
- The single-agent reranking pipeline has also been run successfully end-to-end on a small debug setup, including API calls, result parsing, metrics computation, and output writing.
- The reranker client now includes:
  - more robust parsing for imperfect JSON outputs
  - rate-limit mitigation through request throttling
  - automatic retry and exponential backoff for `429` and transient server-side failures

The current retrieval-only baseline that is large enough to be informative is:

- dataset/task: `M-BEIR / MSCOCO task0 val`
- setup: `100 queries`, `1000 shared candidates`
- observed retrieval metrics:
  - `Recall@10 = 0.99`
  - `MRR = 0.8547`
  - `nDCG@10 = 0.8879`

This is the first setting where the retriever is no longer trivially perfect, so it is the recommended starting point for comparing:

- `retriever-only`
- `retriever + single-agent reranker`
- later, `retriever + multi-agent reranker`

## Current Dataset Usage

At the moment, we are **not** using the fully extracted image set for all of M-BEIR. Instead, we are using a smaller and more practical subset strategy for development:

- benchmark source: `M-BEIR`
- active task: `MSCOCO task0 val`
- task type: `text -> image retrieval`
- current debug workflow:
  - load a subset of validation queries
  - load a shared subset of the local candidate pool
  - extract only the images needed for the active sub-dataset instead of unpacking the entire image archive

For the current `mscoco_task0_val` experiments, we generated a file list for the required candidate images and extracted only those files from `mbeir_images.tar.gz`. This makes iterative testing much more practical than fully unpacking the entire `M-BEIR` image archive.

In addition, this repository now includes a repo-local copy of the full sampled `mscoco_task0_val` task for teammate sharing and reproducible experiments:

- path: `data/mscoco_task0_val_full`
- contents:
  - full `mbeir_mscoco_task0_val.jsonl`
  - full `mbeir_mscoco_task0_val_cand_pool.jsonl`
  - full `mbeir_mscoco_task0_val_qrels.txt`
  - all corresponding `5000` MSCOCO candidate images
- size: about `90 MB`

This subset is intended for:

- quick retrieval-only verification
- quick single-agent reranking verification
- sharing a reproducible development task with teammates

Example command using the repo-local subset:

```bash
cd /path/to/mmembed_e2e

python scripts/run_retrieval.py \
  --dataset-root /path/to/mmembed_e2e/data/mscoco_task0_val_full \
  --query-file /path/to/mmembed_e2e/data/mscoco_task0_val_full/query/val/mbeir_mscoco_task0_val.jsonl \
  --candidate-file /path/to/mmembed_e2e/data/mscoco_task0_val_full/cand_pool/local/mbeir_mscoco_task0_val_cand_pool.jsonl \
  --qrels-file /path/to/mmembed_e2e/data/mscoco_task0_val_full/qrels/val/mbeir_mscoco_task0_val_qrels.txt \
  --debug-max-queries 20 \
  --debug-max-candidates 200 \
  --mmembed-model-path /path/to/hf_models/MM-Embed
```

## Recommended Comparison Setup

For the next stage of experiments, the recommended comparison setting is:

- same query subset
- same shared candidate subset
- same retriever outputs
- compare only the reranking method

Suggested first comparison:

- baseline: `retriever-only`
- model under test: `retriever + single-agent reranker`
- metrics to compare:
  - `Recall@5`
  - `Recall@10`
  - `MRR`
  - `nDCG@10`

`Recall@5` is especially useful because the current reranker only reorders the retriever's top-k results, so its main effect is to move relevant items closer to the top of the ranked list rather than to introduce completely new candidates.
