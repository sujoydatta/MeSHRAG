GENERIC_CONCEPTS = {
    "study", "trial", "patient", "patients", "children", "child",
    "methods", "results", "background", "conclusions", "group",
    "treatment", "intervention", "measurement", "analysis"
}

ALLOWED_SECTION_NAMES = {"title", "abstract", "methods"}

MAX_CONCEPTS_PER_CATEGORY = 6
MAX_REASON_LENGTH = 300


def normalize_phrase(text: str) -> str:
    return " ".join(text.strip().lower().split())


def clean_concept_list(values):
    seen = set()
    cleaned = []

    for value in values:
        if not isinstance(value, str):
            continue

        phrase = normalize_phrase(value)

        if not phrase:
            continue
        if phrase in GENERIC_CONCEPTS:
            continue
        if len(phrase) < 3:
            continue

        if phrase not in seen:
            seen.add(phrase)
            cleaned.append(phrase)

    return cleaned[:MAX_CONCEPTS_PER_CATEGORY]


def sanitize_concept_output(concepts: dict) -> dict:
    expected_keys = [
        "diseases_conditions",
        "interventions_treatments",
        "chemicals_drugs_biomarkers",
        "population",
        "study_design",
        "methods_procedures",
        "other_key_concepts",
    ]

    sanitized = {}

    for key in expected_keys:
        values = concepts.get(key, [])
        if not isinstance(values, list):
            values = []
        sanitized[key] = clean_concept_list(values)

    return sanitized


def sanitize_supporting_sections(sections):
    if not isinstance(sections, list):
        return []

    cleaned = []
    for s in sections:
        if not isinstance(s, str):
            continue
        s = s.strip().lower()
        if s in ALLOWED_SECTION_NAMES and s not in cleaned:
            cleaned.append(s)

    return cleaned


def sanitize_reason(reason: str) -> str:
    if not isinstance(reason, str):
        return ""
    reason = " ".join(reason.strip().split())
    return reason[:MAX_REASON_LENGTH]


def sanitize_refined_terms(selected_terms: list, allowed_terms: set[str]) -> list[dict]:
    cleaned = []

    for item in selected_terms:
        if not isinstance(item, dict):
            continue

        preferred_term = item.get("preferred_term", "")
        if not isinstance(preferred_term, str):
            continue

        preferred_term = preferred_term.strip()
        if not preferred_term:
            continue
        if preferred_term not in allowed_terms:
            continue

        try:
            score = float(item.get("score", 0.0))
        except Exception:
            score = 0.0

        matched_concepts = item.get("matched_concepts", [])
        if not isinstance(matched_concepts, list):
            matched_concepts = []
        matched_concepts = clean_concept_list(matched_concepts)

        supporting_sections = sanitize_supporting_sections(item.get("supporting_sections", []))
        reason = sanitize_reason(item.get("reason", ""))

        cleaned.append({
            "preferred_term": preferred_term,
            "score": score,
            "matched_concepts": matched_concepts,
            "supporting_sections": supporting_sections,
            "reason": reason,
        })

    return cleaned
