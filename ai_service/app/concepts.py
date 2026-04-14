import json
import re

from .errors import ConceptExtractionError
from .llm import ollama_generate

CONCEPT_SYSTEM = """You extract important biomedical phrases for MeSH indexing.
Return ONLY valid JSON.
Do not use markdown.
Do not explain outside JSON."""

CONCEPT_PROMPT = """Goal:
Extract the most important phrases from the text that would help a downstream system assign MeSH index terms.

Rules:
- Keep phrases exactly as written in the text.
- Do not rewrite or normalize.
- A phrase can be one word or multiple words.
- Prefer but not limited to phrases that signal:
  1. disease or condition
  2. intervention or exposure
  3. patient population
  4. study design
  5. biomedical abbreviation
- Rank phrases by usefulness for indexing.
- Avoid unnecessary generic terms unless they are part of an important phrase.
- Return only JSON.

Format:
{{
  "keywords": [
    {{
      "phrase": "...",
      "importance": 0.0,
      "reason": "..."
    }}
  ]
}}

TITLE:
{title}

ABSTRACT:
{abstract}

METHODS:
{methods}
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


def _sanitize_keyword_item(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None

    phrase = item.get("phrase")
    reason = item.get("reason")
    importance = item.get("importance", 0.0)

    if not isinstance(phrase, str) or not phrase.strip():
        return None
    if not isinstance(reason, str) or not reason.strip():
        reason = "Useful phrase for MeSH indexing."

    try:
        importance = float(importance)
    except Exception:
        importance = 0.0

    importance = max(0.0, min(1.0, importance))

    return {
        "phrase": phrase.strip(),
        "importance": importance,
        "reason": reason.strip(),
    }


def extract_concepts(title: str = "", abstract: str = "", methods: str = "") -> dict:
    prompt = CONCEPT_PROMPT.format(title=title or "", abstract=abstract or "", methods=methods or "")
    raw = ollama_generate(prompt=prompt, system=CONCEPT_SYSTEM, temperature=0.0, num_predict=700)
    parsed = _extract_json_block(raw)

    if not isinstance(parsed, dict):
        raise ConceptExtractionError(message="The LLM did not return valid JSON for concept extraction.")

    keywords = parsed.get("keywords", [])
    if not isinstance(keywords, list):
        raise ConceptExtractionError(message="The concept extraction response is missing a valid 'keywords' list.")

    cleaned = []
    seen = set()
    for item in keywords:
        keyword_item = _sanitize_keyword_item(item)
        if not keyword_item:
            continue
        phrase_key = keyword_item["phrase"].casefold()
        if phrase_key in seen:
            continue
        seen.add(phrase_key)
        cleaned.append(keyword_item)

    if not cleaned:
        raise ConceptExtractionError(message="No valid keywords were extracted from the text.")

    cleaned.sort(key=lambda x: x["importance"], reverse=True)
    return {"keywords": cleaned}
