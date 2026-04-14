from .chroma_store import get_collection
from .embeddings import ollama_embed
from .config import RETURN_TOPK, CONCEPT_MAX_QUERIES_PER_SECTION, CANDIDATE_SHORTLIST_SIZE
from .concepts import build_section_queries
from .refinement import refine_candidates_with_llm
from .confidence import apply_confidence_thresholds, confidence_label
from collections import defaultdict

SECTION_WEIGHTS = {
    "title": 0.35,
    "abstract": 0.40,
    "methods": 0.25,
}


def keyword_boost(query: str, term: str, description: str) -> float:
    q_words = set(query.lower().split())
    text_words = set((term + " " + description).lower().split())
    overlap = len(q_words.intersection(text_words))
    return min(overlap * 0.05, 0.25)

def distance_to_score(dist: str):
    return 1.0 / (1.0 + float(dist))


def direct_lookup(term: str):
    collection = get_collection()

    results = collection.get(
        where={"preferred_term_lower": term.lower()},
        include=["metadatas", "documents"]
    )

    if not results["ids"]:
        return None

    return {
        "preferred_term": results["metadatas"][0]["preferred_term"],
        "scope_note": results["documents"][0]
    }


def hybrid_search(query: str):
    collection = get_collection()
    query_embedding = ollama_embed(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=RETURN_TOPK,
        include=["metadatas", "documents", "distances"]
    )

    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    min_dist = min(distances)
    max_dist = max(distances)

    final_results = []

    for mesh_id, doc, meta, dist in zip(ids, docs, metas, distances):
        vec_score = distance_to_score(dist)
        boost = keyword_boost(query, meta["preferred_term"], doc)
        final_score = vec_score + boost

        final_results.append({
            "id": mesh_id,
            "preferred_term": meta["preferred_term"],
            "scope_note": doc,
            "vec_score": vec_score,
            "keyword_boost": boost,
            "hybrid_score": final_score,
        })

    final_results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    return {
        "query": query,
        "results": final_results[:RETURN_TOPK]
    }

def _retrieve_candidates(title="", abstract="", methods="", per_query_topk=8):
    collection = get_collection()
    extracted_concepts = build_section_queries(title=title, abstract=abstract, methods=methods)

    aggregated = defaultdict(lambda: {
        "preferred_term": None,
        "scope_note": None,
        "score": 0.0,
        "supporting_sections": set(),
        "matched_queries": [],
        "section_scores": defaultdict(float),
        "hits": 0,
    })

    for concept in extracted_concepts.items():
        # section_weight = SECTION_WEIGHTS.get(section_name, 0.33)
        # queries = queries[:CONCEPT_MAX_QUERIES_PER_SECTION]

        concept_embedding = ollama_embed(concept)

        results = collection.query(
            query_embeddings=[concept_embedding],
            n_results=per_query_topk,
            include=["metadatas", "documents", "distances"]
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for mesh_id, doc, meta, dist in zip(ids, docs, metas, distances):
            vec_score = distance_to_score(dist)
            boost = keyword_boost(query, meta["preferred_term"], doc)
            score = (vec_score + boost) * section_weight

            row = aggregated[mesh_id]
            row["preferred_term"] = meta["preferred_term"]
            row["scope_note"] = doc
            row["score"] += score
            row["supporting_sections"].add(section_name)
            row["matched_queries"].append(query)
            row["section_scores"][section_name] += score
            row["hits"] += 1

    candidates = []

    for mesh_id, row in aggregated.items():
        multi_hit_bonus = min(0.05 * row["hits"], 0.30)
        multi_section_bonus = 0.08 * len(row["supporting_sections"])
        final_score = row["score"] + multi_hit_bonus + multi_section_bonus

        candidates.append({
            "id": mesh_id,
            "preferred_term": row["preferred_term"],
            "scope_note": row["scope_note"],
            "retrieval_score": final_score,
            "supporting_sections": sorted(list(row["supporting_sections"])),
            "section_scores": dict(row["section_scores"]),
            "matched_queries": list(dict.fromkeys(row["matched_queries"]))[:10],
            "hits": row["hits"],
        })

    candidates.sort(key=lambda x: x["retrieval_score"], reverse=True)
    candidates = candidates[:CANDIDATE_SHORTLIST_SIZE]

    return candidates, extracted_concepts


def recommend_mesh_terms(title="", abstract="", methods="", per_query_topk=8):
    # 1. retrieve concept
    candidates, extracted_concepts = _retrieve_candidates(
        title=title,
        abstract=abstract,
        methods=methods,
        per_query_topk=per_query_topk,
    )

    shortlist_for_llm = [
        {
            "preferred_term": c["preferred_term"],
            "scope_note": c["scope_note"],
            "retrieval_score": c["retrieval_score"],
            "supporting_sections": c["supporting_sections"],
            "matched_queries": c["matched_queries"],
        }
        for c in candidates
    ]

    refined = refine_candidates_with_llm(
        title=title,
        abstract=abstract,
        methods=methods,
        extracted_concepts=extracted_concepts,
        candidate_terms=shortlist_for_llm,
    )

    retrieval_map = {c["preferred_term"]: c for c in candidates}

    final_results = []
    for item in refined.get("selected_mesh_terms", []):
        preferred_term = item["preferred_term"]
        retrieval_item = retrieval_map.get(preferred_term)

        if retrieval_item:
            final_score = 0.6 * retrieval_item["retrieval_score"] + 0.4 * item["score"]
            final_results.append({
                "preferred_term": preferred_term,
                "score": final_score,
                "llm_score": item["score"],
                "retrieval_score": retrieval_item["retrieval_score"],
                "matched_concepts": item["matched_concepts"],
                "supporting_sections": sorted(list(set(item["supporting_sections"] + retrieval_item["supporting_sections"]))),
                "reason": item["reason"],
                "scope_note": retrieval_item["scope_note"],
                "matched_queries": retrieval_item["matched_queries"],
                "section_scores": retrieval_item["section_scores"],
                "hits": retrieval_item["hits"],
            })

    if not final_results:
        final_results = [
            {
                "preferred_term": c["preferred_term"],
                "score": c["retrieval_score"],
                "llm_score": None,
                "retrieval_score": c["retrieval_score"],
                "matched_concepts": [],
                "supporting_sections": c["supporting_sections"],
                "reason": "Retrieval-based fallback result.",
                "scope_note": c["scope_note"],
                "matched_queries": c["matched_queries"],
                "section_scores": c["section_scores"],
                "hits": c["hits"],
            }
            for c in candidates[:RETURN_TOPK]
        ]

    final_results.sort(key=lambda x: x["score"], reverse=True)

    if final_results:
        top_score = final_results[0]["score"]
        for r in final_results:
            r["confidence"] = confidence_label(r["score"], top_score)

    thresholded_results = apply_confidence_thresholds(final_results)

    if not thresholded_results:
        thresholded_results = final_results[:3]

    return {
        "input": {
            "title": title,
            "abstract": abstract,
            "methods": methods,
        },
        "extracted_concepts": extracted_concepts,
        "candidate_shortlist": shortlist_for_llm[:10],
        "results": thresholded_results[:RETURN_TOPK]
    }
