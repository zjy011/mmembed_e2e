from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.schema import CandidateSample, QuerySample, RerankResult
from src.rerank.base import BaseReranker
from src.rerank.prompts import build_pairwise_prompt, build_structured_scoring_prompt


def _to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return text


def _extract_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def build_chat_messages(
    query: QuerySample,
    candidate: CandidateSample,
    *,
    system_prompt_override: str | None = None,
    structured: bool = True,
    extra_user_text: str | None = None,
) -> list[dict[str, Any]]:
    """Build the OpenAI-compatible ``messages`` list for one (query, candidate) pair.

    ``system_prompt_override`` lets multi-agent rerankers swap the system message
    for a persona-specific one without reimplementing the image-encoding logic.
    ``extra_user_text`` is appended after the standard user prompt and is the
    natural place for debate to inject "Other agents said: ..." context.
    """
    prompt = (
        build_structured_scoring_prompt(query, candidate)
        if structured
        else build_pairwise_prompt(query, candidate)
    )
    system_prompt = system_prompt_override if system_prompt_override else prompt.system_prompt

    user_text = prompt.user_prompt
    if extra_user_text:
        user_text = f"{user_text}\n\n{extra_user_text}"

    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for image_path in prompt.image_paths:
        user_content.append({"type": "image_url", "image_url": {"url": _to_data_url(image_path)}})

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


class RerankerParseError(RuntimeError):
    """Raised when a reranker LLM response cannot be parsed at all."""


def _coerce_structured_payload(payload: dict[str, Any]) -> tuple[str, float, str]:
    label = str(payload.get("label", "False")).strip()
    score_raw = payload.get("score", 0.0)
    try:
        score = float(score_raw)
    except (TypeError, ValueError):
        score = 0.0
    score = min(max(score, 0.0), 1.0)
    reason = str(payload.get("reason", ""))
    return label, score, reason


def parse_structured_response(response: dict[str, Any]) -> tuple[str, float, str, str]:
    """Parse an OpenAI-style chat completion expecting JSON ``{label, score, reason}``.

    Returns ``(label, score, reason, parse_method)`` where ``parse_method`` is
    one of:

    - ``"json"`` -- the response was strict JSON and parsed cleanly.
    - ``"json_extracted"`` -- a JSON object was extracted from surrounding
      prose and parsed.
    - ``"regex_label_and_score"`` -- both the label and the score were
      recovered from free-form text via regex.
    - ``"regex_label_only"`` -- only the label was recovered; the score is a
      best-effort 0/1 derived from the label.

    If neither a JSON object nor a label can be recovered, a
    :class:`RerankerParseError` is raised. Callers MUST surface this error
    rather than swallowing it; otherwise downstream metrics will silently
    treat parse failures as the model voting "False" with score 0.
    """
    choices = response.get("choices", [])
    if not choices:
        raise RerankerParseError("Reranker API returned no choices.")
    content = choices[0].get("message", {}).get("content", "")
    text = _strip_code_fence(content)

    try:
        payload = json.loads(text)
        label, score, reason = _coerce_structured_payload(payload)
        return label, score, reason, "json"
    except json.JSONDecodeError:
        pass

    json_candidate = _extract_json_object(text)
    if json_candidate is not None:
        try:
            payload = json.loads(json_candidate)
            label, score, reason = _coerce_structured_payload(payload)
            return label, score, reason, "json_extracted"
        except json.JSONDecodeError:
            pass

    label_match = re.search(r"\b(true|false)\b", text, flags=re.IGNORECASE)
    score_match = re.search(r'"?score"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text, flags=re.IGNORECASE)

    if label_match is None:
        raise RerankerParseError(
            "Could not extract any True/False label from reranker response. "
            f"Raw text (truncated): {text[:500]!r}"
        )

    label = label_match.group(1).title()
    if score_match is not None:
        score = min(max(float(score_match.group(1)), 0.0), 1.0)
        return label, score, text, "regex_label_and_score"
    score = 1.0 if label.lower() == "true" else 0.0
    return label, score, text, "regex_label_only"


def parse_true_probability(response: dict[str, Any]) -> float | None:
    """Extract Pr(True) from a logprobs-enabled chat completion, when available."""
    choices = response.get("choices", [])
    if not choices:
        return None
    logprobs = choices[0].get("logprobs", {}) or {}
    content = logprobs.get("content") or []
    if not content:
        return None
    top_logprobs = content[0].get("top_logprobs") or []
    score_map: dict[str, float] = {}
    for entry in top_logprobs:
        token = str(entry.get("token", "")).strip().lower()
        score_map[token] = float(entry.get("logprob", -100.0))
    if "true" not in score_map and "false" not in score_map:
        return None
    true_logprob = score_map.get("true", -100.0)
    false_logprob = score_map.get("false", -100.0)
    max_logprob = max(true_logprob, false_logprob)
    true_prob = pow(2.718281828459045, true_logprob - max_logprob)
    false_prob = pow(2.718281828459045, false_logprob - max_logprob)
    total = true_prob + false_prob
    return true_prob / total if total else None


@dataclass(slots=True)
class OpenAICompatibleConfig:
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.0
    timeout_seconds: int = 120
    supports_logprobs: bool = False
    max_tokens: int = 32
    max_retries: int = 8
    min_request_interval_seconds: float = 0.4
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 20.0

    @property
    def api_key(self) -> str:
        value = os.getenv(self.api_key_env)
        if not value:
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")
        return value


class OpenAICompatibleClient:
    def __init__(self, config: OpenAICompatibleConfig):
        self.config = config
        self._last_request_monotonic = 0.0

    @staticmethod
    def _parse_retry_after_seconds(exc: urllib.error.HTTPError, body: str) -> float | None:
        header_value = exc.headers.get("Retry-After") if exc.headers else None
        if header_value:
            try:
                return float(header_value)
            except ValueError:
                pass

        match = re.search(r"try again in ([0-9]+)ms", body, flags=re.IGNORECASE)
        if match:
            return max(float(match.group(1)) / 1000.0, 0.0)

        match = re.search(r"try again in ([0-9]*\.?[0-9]+)s", body, flags=re.IGNORECASE)
        if match:
            return max(float(match.group(1)), 0.0)

        return None

    def _throttle(self) -> None:
        min_interval = max(self.config.min_request_interval_seconds, 0.0)
        if min_interval == 0:
            return
        now = time.monotonic()
        wait_seconds = min_interval - (now - self._last_request_monotonic)
        if wait_seconds > 0:
            time.sleep(wait_seconds)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        logprobs: bool = False,
        response_format: dict | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5
        if response_format is not None:
            payload["response_format"] = response_format

        request = urllib.request.Request(
            url=f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        for attempt in range(self.config.max_retries + 1):
            self._throttle()
            self._last_request_monotonic = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")
                retryable_statuses = {429, 500, 502, 503, 504}
                if exc.code in retryable_statuses and attempt < self.config.max_retries:
                    retry_after = self._parse_retry_after_seconds(exc, body)
                    backoff = self.config.initial_backoff_seconds * (2**attempt)
                    wait_seconds = retry_after if retry_after is not None else backoff
                    wait_seconds = min(max(wait_seconds, self.config.min_request_interval_seconds), self.config.max_backoff_seconds)
                    time.sleep(wait_seconds)
                    continue
                raise RuntimeError(f"API request failed with status {exc.code}: {body}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.config.max_retries:
                    backoff = min(
                        self.config.initial_backoff_seconds * (2**attempt),
                        self.config.max_backoff_seconds,
                    )
                    time.sleep(backoff)
                    continue
                raise RuntimeError(f"API request failed with network error: {exc}") from exc

        raise RuntimeError("API request failed after exhausting retries.")


class SingleAgentAPIReranker(BaseReranker):
    def __init__(self, client: OpenAICompatibleClient):
        self.client = client

    def score_candidate(self, query: QuerySample, candidate: CandidateSample, retrieval_score: float) -> RerankResult:
        if self.client.config.supports_logprobs:
            messages = build_chat_messages(query, candidate, structured=False)
            response = self.client.chat(messages, logprobs=True)
            true_probability = parse_true_probability(response)
            if true_probability is not None:
                return RerankResult(
                    did=candidate.did,
                    retrieval_score=retrieval_score,
                    rerank_score=true_probability,
                    final_score=true_probability,
                    rank=0,
                    metadata={"mode": "logprobs"},
                )

        messages = build_chat_messages(query, candidate, structured=True)
        response = self.client.chat(messages, response_format={"type": "json_object"})
        label, score, reason, parse_method = parse_structured_response(response)
        final_score = score if label.lower() == "true" else min(score, 0.49)
        return RerankResult(
            did=candidate.did,
            retrieval_score=retrieval_score,
            rerank_score=score,
            final_score=final_score,
            rank=0,
            metadata={
                "mode": "json",
                "label": label,
                "reason": reason,
                "parse_method": parse_method,
            },
        )
