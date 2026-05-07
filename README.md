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
