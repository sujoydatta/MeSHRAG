from __future__ import annotations

from typing import Any

from requests import RequestException

from ..chroma_store import get_collection
from ..config import RETURN_TOPK
from ..embeddings import ollama_embed
from ..errors import ChromaServiceError, EmbeddingServiceError, NotFoundError


class MeshFetchService:
    def __init__(self, return_topk: int = RETURN_TOPK):
        self.return_topk = return_topk

    @staticmethod
    def distance_to_score(distance: float | int) -> float:
        return 1.0 / (1.0 + float(distance))

    @staticmethod
    def keyword_boost(query: str, term: str, description: str) -> float:
        q_words = set(query.lower().split())
        text_words = set(f"{term} {description}".lower().split())
        overlap = len(q_words.intersection(text_words))
        return min(overlap * 0.05, 0.25)

    def _get_collection(self):
        try:
            return get_collection()
        except Exception as exc:
            raise ChromaServiceError(details={"operation": "get_collection", "reason": str(exc)}) from exc

    def embed_text(self, text: str) -> list[float]:
        try:
            return ollama_embed(text)
        except RequestException as exc:
            raise EmbeddingServiceError(details={"reason": str(exc)}) from exc
        except Exception as exc:
            raise EmbeddingServiceError(details={"reason": str(exc)}) from exc

    def direct_lookup(self, term: str) -> dict[str, Any]:
        collection = self._get_collection()
        try:
            results = collection.get(
                where={"preferred_term_lower": term.lower()},
                include=["metadatas", "documents"],
            )
        except Exception as exc:
            raise ChromaServiceError(details={"operation": "direct_lookup", "reason": str(exc)}) from exc

        if not results.get("ids"):
            raise NotFoundError(message=f"No MeSH term found for '{term}'.", details={"term": term})

        return {
            "preferred_term": results["metadatas"][0]["preferred_term"],
            "scope_note": results["documents"][0],
        }

    def hybrid_search(self, query: str, n_results: int | None = None) -> dict[str, Any]:
        collection = self._get_collection()
        query_embedding = self.embed_text(query)

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results or self.return_topk,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:
            raise ChromaServiceError(details={"operation": "hybrid_search", "reason": str(exc)}) from exc

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        final_results = []
        for mesh_id, doc, meta, dist in zip(ids, docs, metas, distances):
            vec_score = self.distance_to_score(dist)
            boost = self.keyword_boost(query, meta["preferred_term"], doc)
            final_results.append(
                {
                    "id": mesh_id,
                    "preferred_term": meta["preferred_term"],
                    "scope_note": doc,
                    "vec_score": vec_score,
                    "keyword_boost": boost,
                    "hybrid_score": vec_score + boost,
                }
            )

        final_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return {"query": query, "results": final_results[: self.return_topk]}

    def search_by_concept(self, concept_phrase: str, concept_importance: float, per_query_topk: int) -> list[dict[str, Any]]:
        collection = self._get_collection()
        concept_embedding = self.embed_text(concept_phrase)

        try:
            results = collection.query(
                query_embeddings=[concept_embedding],
                n_results=per_query_topk,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:
            raise ChromaServiceError(details={"operation": "search_by_concept", "reason": str(exc)}) from exc

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        concept_results = []
        for mesh_id, doc, meta, dist in zip(ids, docs, metas, distances):
            vec_score = self.distance_to_score(dist)
            boost = self.keyword_boost(concept_phrase, meta["preferred_term"], doc)
            concept_results.append(
                {
                    "id": mesh_id,
                    "preferred_term": meta["preferred_term"],
                    "scope_note": doc,
                    "concept_phrase": concept_phrase,
                    "concept_importance": concept_importance,
                    "vec_score": vec_score,
                    "keyword_boost": boost,
                    "score": (vec_score + boost) * concept_importance,
                }
            )
        return concept_results
