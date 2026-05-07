from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.data.instructions import resolve_dataset_name, resolve_instruction
from src.data.schema import CandidateSample, QrelRecord, QuerySample, TaskBundle, normalize_modality


class MissingQrelsError(FileNotFoundError):
    """Raised when qrels are required (the default) but cannot be located."""


@dataclass(slots=True)
class MBEIRTaskSpec:
    dataset_root: Path
    task_name: str = "mscoco"
    split: str = "val"
    pool_scope: str = "local"
    instruction_index: int = 0
    debug_max_queries: int | None = 100
    debug_max_candidates: int | None = None
    query_file: Path | None = None
    candidate_file: Path | None = None
    qrels_file: Path | None = None
    require_qrels: bool = True

    @property
    def dataset_name(self) -> str:
        return resolve_dataset_name(self.task_name)


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _resolve_image_path(dataset_root: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    image_path = Path(raw_path)
    if image_path.is_absolute():
        return image_path
    return dataset_root / image_path


def _decode_src_content(raw: str | None) -> dict | str | None:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return raw


def _normalize_id_list(raw_items: list[object] | None) -> list[str]:
    if not raw_items:
        return []
    normalized: list[str] = []
    for item in raw_items:
        if isinstance(item, str):
            normalized.append(item)
        elif isinstance(item, dict) and "did" in item:
            normalized.append(str(item["did"]))
    return normalized


def _discover_single_file(candidates: list[Path], label: str, task_name: str) -> Path:
    if not candidates:
        raise FileNotFoundError(f"Could not discover {label} file for task substring '{task_name}'.")
    if len(candidates) > 1:
        joined = "\n".join(str(path) for path in candidates)
        raise FileExistsError(
            f"Found multiple {label} files for task substring '{task_name}'. "
            f"Please pass an explicit path.\n{joined}"
        )
    return candidates[0]


def discover_task_files(spec: MBEIRTaskSpec) -> tuple[Path, Path, Path | None]:
    query_file = spec.query_file
    if query_file is None:
        query_matches = sorted((spec.dataset_root / "query" / spec.split).glob(f"*{spec.task_name}*.jsonl"))
        query_file = _discover_single_file(query_matches, "query", spec.task_name)

    candidate_file = spec.candidate_file
    if candidate_file is None:
        candidate_matches = sorted(
            (spec.dataset_root / "cand_pool" / spec.pool_scope).glob(f"*{spec.task_name}*.jsonl")
        )
        candidate_file = _discover_single_file(candidate_matches, "candidate", spec.task_name)

    qrels_file = spec.qrels_file
    if qrels_file is None:
        qrels_dir = spec.dataset_root / "qrels"
        qrels_matches = sorted(qrels_dir.rglob(f"*{spec.task_name}*"))
        if qrels_matches:
            qrels_file = _discover_single_file(qrels_matches, "qrels", spec.task_name)
        elif spec.require_qrels:
            raise MissingQrelsError(
                f"No qrels file found under {qrels_dir} matching task '{spec.task_name}'. "
                "Without qrels every evaluation metric collapses to 0; this is almost "
                "always a misconfiguration. Pass --qrels-file explicitly, place a "
                f"file matching '*{spec.task_name}*' under {qrels_dir}, or set "
                "require_qrels=False on the task spec to opt out intentionally."
            )

    if qrels_file is not None and not qrels_file.exists():
        raise MissingQrelsError(
            f"Qrels file does not exist: {qrels_file}. Fix the path or set "
            "require_qrels=False on the task spec to opt out intentionally."
        )

    return query_file, candidate_file, qrels_file


def _load_queries(spec: MBEIRTaskSpec, query_file: Path) -> list[QuerySample]:
    queries: list[QuerySample] = []
    default_instruction = resolve_instruction(spec.task_name, spec.dataset_name, spec.instruction_index)
    for row in _read_jsonl(query_file):
        query = QuerySample(
            qid=row["qid"],
            task_name=spec.task_name,
            dataset_name=spec.dataset_name,
            split=spec.split,
            instruction=default_instruction,
            text=row.get("query_txt"),
            image_path=_resolve_image_path(spec.dataset_root, row.get("query_img_path")),
            modality=normalize_modality(row.get("query_modality")),
            src_content=_decode_src_content(row.get("query_src_content")),
            positive_ids=_normalize_id_list(row.get("pos_cand_list")),
            negative_ids=_normalize_id_list(row.get("neg_cand_list")),
        )
        queries.append(query)

    if spec.debug_max_queries is not None:
        queries = queries[: spec.debug_max_queries]
    return queries


def _load_candidates(spec: MBEIRTaskSpec, candidate_file: Path, allowed_ids: set[str] | None = None) -> list[CandidateSample]:
    candidates: list[CandidateSample] = []
    for row in _read_jsonl(candidate_file):
        did = row["did"]
        if allowed_ids is not None and did not in allowed_ids:
            continue
        candidate = CandidateSample(
            did=did,
            task_name=spec.task_name,
            dataset_name=spec.dataset_name,
            text=row.get("txt"),
            image_path=_resolve_image_path(spec.dataset_root, row.get("img_path")),
            modality=normalize_modality(row.get("modality")),
            src_content=_decode_src_content(row.get("src_content")),
        )
        candidates.append(candidate)
        if spec.debug_max_candidates is not None and len(candidates) >= spec.debug_max_candidates:
            break
    return candidates


def _load_qrels(qrels_file: Path | None, allowed_qids: set[str] | None = None) -> list[QrelRecord]:
    if qrels_file is None:
        return []

    qrels: list[QrelRecord] = []
    with qrels_file.open("r", encoding="utf-8") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        dialect = csv.excel_tab if "\t" in sample else csv.excel
        reader = csv.reader(handle, dialect=dialect, delimiter="\t" if "\t" in sample else " ")
        for row in reader:
            row = [cell for cell in row if cell]
            if not row:
                continue
            if row[0].startswith("query-id") or row[0].startswith("qid"):
                continue
            if len(row) >= 4:
                qid, _, did, label = row[:4]
            elif len(row) == 3:
                qid, did, label = row
            else:
                continue
            if allowed_qids is not None and qid not in allowed_qids:
                continue
            qrels.append(QrelRecord(qid=qid, did=did, label=int(label)))
    return qrels


def load_single_task_bundle(spec: MBEIRTaskSpec) -> TaskBundle:
    query_file, candidate_file, qrels_file = discover_task_files(spec)
    queries = _load_queries(spec, query_file)
    allowed_qids = {query.qid for query in queries}
    candidates = _load_candidates(spec, candidate_file)
    qrels = _load_qrels(qrels_file, allowed_qids)

    return TaskBundle(
        task_name=spec.task_name,
        dataset_name=spec.dataset_name,
        split=spec.split,
        query_file=query_file,
        candidate_file=candidate_file,
        qrels_file=qrels_file,
        queries=queries,
        candidates=candidates,
        qrels=qrels,
    )
