from .config import MIN_FINAL_SCORE, RELATIVE_SCORE_RATIO, MIN_HITS, MIN_SECTIONS


def apply_confidence_thresholds(results: list[dict]) -> list[dict]:
    if not results:
        return []

    top_score = max(r.get("score", 0.0) for r in results)
    min_relative_score = top_score * RELATIVE_SCORE_RATIO

    filtered = []
    for r in results:
        score = float(r.get("score", 0.0))
        hits = int(r.get("hits", 1))
        supporting_sections = r.get("supporting_sections", [])
        num_sections = len(supporting_sections) if isinstance(supporting_sections, list) else 0

        if score < MIN_FINAL_SCORE:
            continue
        if score < min_relative_score:
            continue
        if hits < MIN_HITS:
            continue
        if num_sections < MIN_SECTIONS:
            continue

        filtered.append(r)

    return filtered


def confidence_label(score: float, top_score: float) -> str:
    if top_score <= 0:
        return "low"

    ratio = score / top_score

    if ratio >= 0.85:
        return "high"
    elif ratio >= 0.65:
        return "medium"
    return "low"
