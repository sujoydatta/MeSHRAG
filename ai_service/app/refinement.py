import json
import re
from .llm import ollama_generate
from .guardrails import sanitize_refined_terms

REFINE_SYSTEM = """You are helping select MeSH terms.
You must choose only from the provided candidate MeSH terms.
Do not invent new MeSH terms.
Return ONLY valid JSON.
Do not use markdown.
Do not explain outside the JSON."""

REFINE_PROMPT = """Given the biomedical paper below, the extracted concept set, and a shortlist of candidate MeSH terms, choose the most likely MeSH terms.

Return JSON with exactly this structure:
{{
  "selected_mesh_terms": [
    {{
      "preferred_term": "",
      "score": 0.0,
      "matched_concepts": [],
      "supporting_sections": [],
      "reason": ""
    }}
  ]
}}

Rules:
- Select only candidates strongly supported by the paper.
- Prefer terms supported by multiple concepts or sections.
- Use title, abstract, and methods as evidence.
- Prefer specific relevant terms over vague broad terms when justified.
- If a term is weakly supported, exclude it.

PAPER

TITLE:
{title}

ABSTRACT:
{abstract}

METHODS:
{methods}

EXTRACTED CONCEPTS
{concept_json}

CANDIDATE MESH TERMS
{candidate_json}
"""


def _extract_json_block(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def refine_candidates_with_llm(title: str, abstract: str, methods: str, extracted_concepts: dict, candidate_terms: list[dict]) -> dict:
    prompt = REFINE_PROMPT.format(
        title=(title or "")[:3000],
        abstract=(abstract or "")[:10000],
        methods=(methods or "")[:10000],
        concept_json=json.dumps(extracted_concepts, ensure_ascii=False, indent=2),
        candidate_json=json.dumps(candidate_terms, ensure_ascii=False, indent=2),
    )

    raw = ollama_generate(prompt=prompt, system=REFINE_SYSTEM, temperature=0.0, num_predict=900)
    parsed = _extract_json_block(raw)

    if not isinstance(parsed, dict):
        return {"selected_mesh_terms": []}

    selected = parsed.get("selected_mesh_terms", [])
    if not isinstance(selected, list):
        selected = []

    allowed_terms = {c["preferred_term"] for c in candidate_terms}
    cleaned = sanitize_refined_terms(selected, allowed_terms)

    return {"selected_mesh_terms": cleaned}
