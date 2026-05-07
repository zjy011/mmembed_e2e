from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

from src.data.schema import CandidateSample, QuerySample


def _ensure_mm_embed_pip_deps() -> None:
    """MM-Embed pins ``transformers==4.42.4``; ``peft>=0.14`` imports symbols not present in 4.42.x.
    Use ``peft==0.13.2``. Install via ``sys.executable -m pip`` (same interpreter as ``run_pipeline``).
    Set ``MMEMBED_SKIP_AUTO_PIP=1`` to disable.
    """
    if os.environ.get("MMEMBED_SKIP_AUTO_PIP") == "1":
        return

    def _pinned_install() -> None:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "peft==0.13.2",
                "accelerate",
                "transformers==4.42.4",
            ],
        )

    def _clear_peft_modules() -> None:
        for mod in list(sys.modules):
            if mod == "peft" or mod.startswith("peft."):
                del sys.modules[mod]

    deps_ok = False
    try:
        import accelerate  # noqa: F401
        import peft

        from packaging.version import Version

        deps_ok = Version(peft.__version__) < Version("0.14.0")
    except ImportError:
        deps_ok = False

    if not deps_ok:
        _clear_peft_modules()
        _pinned_install()
        _clear_peft_modules()

    try:
        import accelerate  # noqa: F401
        import peft  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "Install MM-Embed pins: pip install peft==0.13.2 accelerate transformers==4.42.4 "
            "(peft>=0.14 needs newer transformers than 4.42.x)."
        ) from e


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass(slots=True)
class MMEmbedConfig:
    model_name_or_path: str = "/u/wzhan/MM-Embed"
    device: str = _default_device()
    batch_size: int = 8
    max_length: int = 4096
    query_prefix: str = "Query: "
    trust_remote_code: bool = True


class MMEmbedRetriever:
    def __init__(self, config: MMEmbedConfig):
        self.config = config
        _ensure_mm_embed_pip_deps()
        self._validate_weight_files(Path(config.model_name_or_path))
        self.model = AutoModel.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
        )
        self.model = self.model.to(config.device)
        self.model.eval()

    @staticmethod
    def _validate_weight_files(model_path: Path) -> None:
        weight_files = sorted(model_path.glob("model-*.safetensors"))
        if not weight_files:
            return
        first_lines = weight_files[0].read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
        if first_lines and first_lines[0].startswith("version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(
                "MM-Embed weights are still Git LFS pointer files. "
                "Download the real weights and authenticate with Hugging Face before running retrieval."
            )

    def _iter_batches(self, items: Sequence[QuerySample | CandidateSample]) -> Iterable[Sequence[QuerySample | CandidateSample]]:
        batch_size = max(1, self.config.batch_size)
        for start in range(0, len(items), batch_size):
            yield items[start : start + batch_size]

    def _prepare_payload(self, sample: QuerySample | CandidateSample) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if sample.text:
            payload["txt"] = sample.text
        if sample.image_path:
            image = Image.open(sample.image_path).convert("RGB")
            payload["img"] = image
        return payload

    def _encode_batch(
        self,
        samples: Sequence[QuerySample | CandidateSample],
        is_query: bool,
    ) -> np.ndarray:
        payloads = [self._prepare_payload(sample) for sample in samples]
        instruction = samples[0].instruction if is_query and samples else None
        with torch.no_grad():
            outputs = self.model.encode(
                payloads,
                is_query=is_query,
                instruction=instruction,
                max_length=self.config.max_length,
                query_prefix=self.config.query_prefix,
            )
        hidden_states = outputs["hidden_states"] if isinstance(outputs, dict) else outputs.hidden_states
        return hidden_states.detach().float().cpu().numpy()

    def encode_queries(self, queries: Sequence[QuerySample]) -> np.ndarray:
        chunks = [self._encode_batch(batch, is_query=True) for batch in self._iter_batches(list(queries))]
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)

    def encode_candidates(self, candidates: Sequence[CandidateSample]) -> np.ndarray:
        chunks = [self._encode_batch(batch, is_query=False) for batch in self._iter_batches(list(candidates))]
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
