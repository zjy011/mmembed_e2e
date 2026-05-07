"""Agent persona registry for multi-agent reranking.

Each persona is a small bundle of (name, system_prompt, weight) used to bias the
same backbone model toward a particular reranking perspective. Multi-agent
rerankers build one chat call per persona and then aggregate the scores.

Personas are intentionally module-level constants so they can be swapped or
extended without touching the rerankers themselves.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class AgentPersona:
    name: str
    system_prompt: str
    weight: float = 1.0


_LITERAL_GROUNDING_PROMPT = (
    "You are a strict visual grounding judge for multimodal retrieval. "
    "Decide whether the retrieved candidate is relevant to the query by checking "
    "literal evidence only: the specific objects, attributes, counts, colors, "
    "and spatial relations mentioned in the query must be verifiable in the "
    "candidate. Treat ambiguous or unverifiable details as evidence against "
    "relevance. Be conservative: if a key detail cannot be confirmed, label False."
)

_HOLISTIC_SEMANTIC_PROMPT = (
    "You are a holistic semantic judge for multimodal retrieval. "
    "Decide whether the retrieved candidate satisfies the overall scene, intent, "
    "and context described by the query. Allow minor differences in incidental "
    "details as long as the gist, mood, and high-level setting clearly match. "
    "Penalize only when the overall meaning is wrong, not when a single attribute "
    "is missing."
)

_DEVILS_ADVOCATE_PROMPT = (
    "You are the devil's advocate for multimodal retrieval. "
    "Your job is to actively look for concrete reasons the candidate could be a "
    "wrong answer to the query: missing entities, conflicting attributes, "
    "alternative interpretations of the query that the candidate fails, or "
    "spurious surface similarity. Only label True if you genuinely cannot find "
    "any specific objection after this adversarial check."
)


DEFAULT_PERSONAS: dict[str, AgentPersona] = {
    "literal_grounding": AgentPersona(
        name="literal_grounding",
        system_prompt=_LITERAL_GROUNDING_PROMPT,
        weight=1.0,
    ),
    "holistic_semantic": AgentPersona(
        name="holistic_semantic",
        system_prompt=_HOLISTIC_SEMANTIC_PROMPT,
        weight=1.0,
    ),
    "devils_advocate": AgentPersona(
        name="devils_advocate",
        system_prompt=_DEVILS_ADVOCATE_PROMPT,
        weight=1.0,
    ),
}


DEFAULT_PERSONA_NAMES: list[str] = list(DEFAULT_PERSONAS.keys())


def resolve_personas(
    names: list[str] | None,
    *,
    weights: list[float] | None = None,
) -> list[AgentPersona]:
    """Resolve a list of persona names against the registry.

    If ``names`` is None or empty, the default trio is returned. ``weights`` (if
    provided) overrides each persona's default weight in order; its length must
    match ``names``.
    """
    selected_names = list(names) if names else DEFAULT_PERSONA_NAMES

    resolved: list[AgentPersona] = []
    for index, raw_name in enumerate(selected_names):
        name = raw_name.strip()
        if name not in DEFAULT_PERSONAS:
            available = ", ".join(sorted(DEFAULT_PERSONAS.keys()))
            raise KeyError(
                f"Unknown agent persona '{name}'. Available personas: {available}"
            )
        base = DEFAULT_PERSONAS[name]
        weight = base.weight
        if weights is not None:
            if len(weights) != len(selected_names):
                raise ValueError(
                    f"Number of weights ({len(weights)}) must match number of "
                    f"personas ({len(selected_names)})."
                )
            weight = float(weights[index])
        resolved.append(AgentPersona(name=base.name, system_prompt=base.system_prompt, weight=weight))
    return resolved
