from __future__ import annotations

import json
from pathlib import Path

DEFAULT_MM_EMBED_INSTRUCTION_PATH = Path("/u/wzhan/MM-Embed/instructions.json")


def _normalize_key(value: str) -> str:
    return value.strip().lower().replace("-", "").replace("_", "")


def load_instruction_catalog(path: Path = DEFAULT_MM_EMBED_INSTRUCTION_PATH) -> dict[str, dict[str, object]]:
    catalog: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        for dataset_name, payload in record.items():
            catalog[_normalize_key(dataset_name)] = {
                "dataset_name": dataset_name,
                "query_instruction": payload.get("query_instruction", []),
                "query_modality": payload.get("query_modality"),
                "candidate_modality": payload.get("candidate_modality"),
            }
    return catalog


def resolve_instruction(
    task_name: str,
    dataset_name: str | None = None,
    instruction_index: int = 0,
    path: Path = DEFAULT_MM_EMBED_INSTRUCTION_PATH,
) -> str | None:
    catalog = load_instruction_catalog(path)
    lookup_candidates = [task_name]
    if dataset_name:
        lookup_candidates.insert(0, dataset_name)

    for candidate in lookup_candidates:
        payload = catalog.get(_normalize_key(candidate))
        if not payload:
            continue
        instructions = payload.get("query_instruction", [])
        if not instructions:
            return None
        index = max(0, min(instruction_index, len(instructions) - 1))
        return str(instructions[index])
    return None


def resolve_dataset_name(task_name: str) -> str:
    normalized = _normalize_key(task_name)
    for suffix in ("task0", "task1", "task2", "task3", "task4", "task5", "task6", "task7"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized
