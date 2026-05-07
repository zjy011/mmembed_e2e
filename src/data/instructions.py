"""MM-Embed instruction catalog loader.

The MM-Embed model ships with an ``instructions.json`` (one JSON object per
line) that maps each ``<dataset>_<task>`` to the recommended natural-language
prompt prefix for query encoding (and for the fallback rerank prompt).

This module resolves where that file lives at runtime. The contract is
intentionally strict:

1. If a ``path`` argument is passed, it MUST point to an existing file; we do
   not silently fall back to anything else.
2. Otherwise the ``MMEMBED_INSTRUCTIONS`` environment variable is consulted:
   - Values ``"none"`` / ``"disabled"`` / empty string are an explicit opt-out
     and cause the loader to return an empty catalog (so query instructions
     resolve to ``None``). Use this only when you know you do not need
     instructions, e.g. a rerank-only run on ``mscoco`` whose prompt template
     does not reference ``{instruction}``.
   - Any other value is treated as a path that MUST exist.
3. If neither is provided we raise ``FileNotFoundError`` with a message
   describing how to fix it. We do NOT fall back to any hard-coded path.

The point is to fail loudly the moment instructions are missing, instead of
silently degrading and producing numbers that do not match the paper.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

INSTRUCTIONS_ENV_VAR = "MMEMBED_INSTRUCTIONS"
_OPT_OUT_VALUES = frozenset({"", "none", "disabled", "off", "0", "false"})


class InstructionsConfigError(RuntimeError):
    """Raised when the MM-Embed instruction catalog cannot be resolved."""


def _explain_how_to_fix() -> str:
    return (
        "MM-Embed instructions.json is required. Resolve it via one of:\n"
        f"  - export {INSTRUCTIONS_ENV_VAR}=/abs/path/to/MM-Embed/instructions.json\n"
        f"  - export {INSTRUCTIONS_ENV_VAR}=none   # explicit opt-out (rerank-only flows)\n"
        "  - pass an explicit path argument to resolve_instruction(...)/load_instruction_catalog(...)\n"
        "Get the file with: hf download nvidia/MM-Embed instructions.json --local-dir <dir>"
    )


def _normalize_key(value: str) -> str:
    return value.strip().lower().replace("-", "").replace("_", "")


def _resolve_path(explicit: Path | str | None) -> Path | None:
    """Resolve which ``instructions.json`` to read, or signal explicit opt-out.

    Returns:
        - A concrete ``Path`` to read, or
        - ``None`` to mean "opt out, behave as if there is no catalog".

    Raises:
        InstructionsConfigError: when neither an explicit path nor the env var
            is set, or when a path is set but does not point to an existing
            file.
    """
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise InstructionsConfigError(
                f"Explicit instructions path does not exist: {path}\n{_explain_how_to_fix()}"
            )
        return path

    raw = os.environ.get(INSTRUCTIONS_ENV_VAR)
    if raw is None:
        raise InstructionsConfigError(
            f"{INSTRUCTIONS_ENV_VAR} is not set.\n{_explain_how_to_fix()}"
        )

    if raw.strip().lower() in _OPT_OUT_VALUES:
        return None

    path = Path(raw)
    if not path.is_file():
        raise InstructionsConfigError(
            f"{INSTRUCTIONS_ENV_VAR}={raw!r} but the file does not exist.\n{_explain_how_to_fix()}"
        )
    return path


def load_instruction_catalog(path: Path | str | None = None) -> dict[str, dict[str, object]]:
    """Load the MM-Embed instruction catalog.

    Returns an empty dict only when the caller has explicitly opted out via
    ``MMEMBED_INSTRUCTIONS=none``. Any other failure mode raises.
    """
    resolved = _resolve_path(path)
    if resolved is None:
        return {}

    catalog: dict[str, dict[str, object]] = {}
    for line in resolved.read_text(encoding="utf-8").splitlines():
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
    path: Path | str | None = None,
) -> str | None:
    """Look up a single instruction string for a task.

    Returns ``None`` only when the catalog is empty (explicit opt-out) or when
    the requested task is genuinely absent from the catalog. Missing-file
    scenarios raise via :func:`load_instruction_catalog`.
    """
    catalog = load_instruction_catalog(path)
    if not catalog:
        return None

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
