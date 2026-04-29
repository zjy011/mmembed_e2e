from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.data.instructions import resolve_dataset_name
from src.data.schema import CandidateSample, QuerySample


@dataclass(slots=True)
class PairwisePrompt:
    system_prompt: str
    user_prompt: str
    image_paths: list[Path]


PAPER_STYLE_SUFFIX = "Respond with True or False only."


def _dataset_template(dataset_name: str, query: QuerySample, candidate: CandidateSample) -> str:
    dataset_name = resolve_dataset_name(dataset_name)
    if dataset_name == "mscoco":
        if "image" in query.modality and "text" not in query.modality:
            return "Caption:\n{candidate_text}\nDoes the above daily-life image match the caption? True or False"
        return "Caption:\n{query_text}\nDoes the above daily-life image match the caption? True or False"
    if dataset_name == "visualnews":
        if "image" in query.modality and "text" not in query.modality:
            return "News:\n{candidate_text}\nDoes the above News image match the News story? True or False"
        return "News:\n{query_text}\nDoes the above News image match the News story? True or False"
    if dataset_name == "fashion200k":
        if "image" in query.modality and "text" not in query.modality:
            return "Description:\n{candidate_text}\nDoes the above image match the cloth style description? True or False"
        return "Description:\n{query_text}\nDoes the above image match the cloth style description? True or False"
    if dataset_name in {"webqa", "oven", "infoseek", "edis"}:
        question = query.text or ""
        answer = candidate.text or ""
        return (
            "Question:\n{question}\n"
            "Answer:\n{answer}\n"
            "Does the answer correctly answer the question? True or False"
        ).format(question=question, answer=answer)
    if dataset_name == "nights":
        return "Do the above two images have the same scene? True or False"
    if dataset_name in {"fashioniq", "cirr"}:
        return "Caption:\n{query_text}\nDoes the above caption describe the modification of the image? True or False"
    return (
        "Task instruction:\n{instruction}\n\n"
        "Query text:\n{query_text}\n\n"
        "Candidate text:\n{candidate_text}\n\n"
        "Does the candidate satisfy the query? True or False"
    )


def build_pairwise_prompt(query: QuerySample, candidate: CandidateSample) -> PairwisePrompt:
    system_prompt = (
        "You are a careful multimodal reranker. Judge whether the retrieved candidate satisfies "
        "the user query and task instruction."
    )
    template = _dataset_template(query.dataset_name, query, candidate)
    user_prompt = template.format(
        instruction=query.instruction or "",
        query_text=query.text or "",
        candidate_text=candidate.text or "",
    )

    image_paths: list[Path] = []
    if query.image_path:
        image_paths.append(query.image_path)
    if candidate.image_path:
        image_paths.append(candidate.image_path)

    return PairwisePrompt(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=image_paths,
    )


def build_structured_scoring_prompt(query: QuerySample, candidate: CandidateSample) -> PairwisePrompt:
    pairwise = build_pairwise_prompt(query, candidate)
    structured_prompt = (
        f"{pairwise.user_prompt}\n\n"
        "If your API cannot expose token logprobs, return strict JSON with keys "
        '"label", "score", and "reason". "label" must be "True" or "False". '
        '"score" must be a float between 0 and 1 where 1 means highly relevant.'
    )
    return PairwisePrompt(
        system_prompt=pairwise.system_prompt,
        user_prompt=structured_prompt,
        image_paths=pairwise.image_paths,
    )
