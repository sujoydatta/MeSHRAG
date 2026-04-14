from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..concepts import extract_concepts
from ..confidence import apply_confidence_thresholds, confidence_label
from ..config import CANDIDATE_SHORTLIST_SIZE, RETURN_TOPK
from ..errors import BadRequestError, RecommendationError
from ..refinement import refine_candidates_with_llm
from .fetch_service import MeshFetchService

import logging
logger = logging.getLogger(__name__)


class RecommendationService:
    def __init__(self, fetch_service: MeshFetchService):
        self.fetch_service = fetch_service

    @staticmethod
    def _validate_input(title: str = "", abstract: str = "", methods: str = "") -> None:
        if not (title.strip() or abstract.strip() or methods.strip()):
            raise BadRequestError(
                message="At least one of title, abstract, or methods must be provided.",
                details={"fields": ["title", "abstract", "methods"]},
            )

    def _retrieve_candidates(self, title: str = "", abstract: str = "", methods: str = "", per_query_topk: int = 8):
        extracted_concepts = extract_concepts(title=title, abstract=abstract, methods=methods)
        keywords = extracted_concepts.get("keywords", [])

        aggregated = defaultdict(
            lambda: {
                "preferred_term": None,
                "scope_note": None,
                "score": 0.0,
                "matched_queries": [],
                "matched_concepts": [],
                "hits": 0,
            }
        )

        for item in keywords:
            concept_phrase = item["phrase"]
            concept_importance = float(item.get("importance", 0.0))
            concept_results = self.fetch_service.search_by_concept(
                concept_phrase=concept_phrase,
                concept_importance=concept_importance,
                per_query_topk=per_query_topk,
            )

            for result in concept_results:
                row = aggregated[result["id"]]
                row["preferred_term"] = result["preferred_term"]
                row["scope_note"] = result["scope_note"]
                row["score"] += result["score"]
                row["matched_queries"].append(concept_phrase)
                row["matched_concepts"].append(
                    {
                        "phrase": concept_phrase,
                        "importance": concept_importance,
                    }
                )
                row["hits"] += 1

        candidates = []
        for mesh_id, row in aggregated.items():
            multi_hit_bonus = min(0.05 * row["hits"], 0.30)
            final_score = row["score"] + multi_hit_bonus
            candidates.append(
                {
                    "id": mesh_id,
                    "preferred_term": row["preferred_term"],
                    "scope_note": row["scope_note"],
                    "retrieval_score": final_score,
                    "matched_queries": list(dict.fromkeys(row["matched_queries"]))[:10],
                    "matched_concepts": row["matched_concepts"],
                    "hits": row["hits"],
                }
            )

        candidates.sort(key=lambda x: x["retrieval_score"], reverse=True)
        return candidates[:CANDIDATE_SHORTLIST_SIZE], extracted_concepts

    def recommend(self, title: str = "", abstract: str = "", methods: str = "", per_query_topk: int = 8) -> dict[str, Any]:
        self._validate_input(title=title, abstract=abstract, methods=methods)

        try:
            candidates, extracted_concepts = self._retrieve_candidates(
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
                    "matched_queries": c["matched_queries"],
                    "hits": c["hits"],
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
                if not retrieval_item:
                    continue

                final_score = 0.6 * retrieval_item["retrieval_score"] + 0.4 * item["score"]
                final_results.append(
                    {
                        "preferred_term": preferred_term,
                        "score": final_score,
                        "llm_score": item["score"],
                        "retrieval_score": retrieval_item["retrieval_score"],
                        "matched_concepts": item.get("matched_concepts", []),
                        "reason": item.get("reason", ""),
                        "scope_note": retrieval_item["scope_note"],
                        "matched_queries": retrieval_item["matched_queries"],
                        "hits": retrieval_item["hits"],
                    }
                )

            if not final_results:
                final_results = [
                    {
                        "preferred_term": c["preferred_term"],
                        "score": c["retrieval_score"],
                        "llm_score": None,
                        "retrieval_score": c["retrieval_score"],
                        "matched_concepts": [],
                        "reason": "Retrieval-based fallback result.",
                        "scope_note": c["scope_note"],
                        "matched_queries": c["matched_queries"],
                        "hits": c["hits"],
                    }
                    for c in candidates[:RETURN_TOPK]
                ]

            final_results.sort(key=lambda x: x["score"], reverse=True)
            if final_results:
                top_score = final_results[0]["score"]
                for item in final_results:
                    item["confidence"] = confidence_label(item["score"], top_score)

            thresholded_results = apply_confidence_thresholds(final_results)
            if not thresholded_results:
                thresholded_results = final_results[:3]

            return {
                "input": {"title": title, "abstract": abstract, "methods": methods},
                "extracted_concepts": extracted_concepts.get("keywords", []),
                "candidate_shortlist": shortlist_for_llm[:10],
                "results": thresholded_results[:RETURN_TOPK],
            }
        except Exception as exc:
            if isinstance(exc, BadRequestError):
                raise
            logger.exception("Recommendation pipeline failed")
            raise RecommendationError(details={"reason": str(exc)}) from exc
