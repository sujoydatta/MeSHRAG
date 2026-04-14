from typing import Any, Dict, List
import numpy as np

from .config import BM25_TOPK, VEC_TOPK, HYBRID_ALPHA, RETURN_TOPK
from .database import get_conn
from .embeddings import ollama_embed


def get_term_by_name(term: str) -> Dict[str, Any] | None:
    sql = """
    SELECT preferred_term, scope_note
    FROM mesh_terms
    WHERE lower(preferred_term) = lower(%s)
    LIMIT 1;
    """

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (term,))
            row = cur.fetchone()

    return dict(row) if row else None


def hybrid_search(query: str) -> Dict[str, Any]:
    q_embedding = ollama_embed(query)

    bm25_sql = """
    WITH q AS (
      SELECT websearch_to_tsquery('english', %s) AS tsq
    )
    SELECT
      id,
      preferred_term,
      scope_note,
      ts_rank_cd(search_tsv, (SELECT tsq FROM q)) AS bm25_score,
      0.0::float AS vec_score
    FROM mesh_terms
    WHERE search_tsv @@ (SELECT tsq FROM q)
    ORDER BY bm25_score DESC
    LIMIT %s;
    """

    vec_sql = """
    SELECT
      id,
      preferred_term,
      scope_note,
      0.0::float AS bm25_score,
      (1 - (embedding <=> %s)) AS vec_score
    FROM mesh_terms
    ORDER BY embedding <=> %s
    LIMIT %s;
    """

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(bm25_sql, (query, BM25_TOPK))
            bm25_rows = cur.fetchall()

            cur.execute(vec_sql, (q_embedding, q_embedding, VEC_TOPK))
            vec_rows = cur.fetchall()

    merged: Dict[int, Dict[str, Any]] = {}

    for row in bm25_rows:
        merged[row["id"]] = dict(row)

    for row in vec_rows:
        if row["id"] in merged:
            merged[row["id"]]["vec_score"] = float(row["vec_score"])
        else:
            merged[row["id"]] = dict(row)

    candidates: List[Dict[str, Any]] = list(merged.values())

    if not candidates:
        return {"query": query, "results": []}

    bm25_scores = np.array([float(c["bm25_score"]) for c in candidates], dtype=np.float32)
    vec_scores = np.array([float(c["vec_score"]) for c in candidates], dtype=np.float32)

    bm25_max = float(bm25_scores.max()) if bm25_scores.size > 0 else 0.0
    bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else np.zeros_like(bm25_scores)

    vec_min = float(vec_scores.min()) if vec_scores.size > 0 else 0.0
    vec_max = float(vec_scores.max()) if vec_scores.size > 0 else 0.0

    if vec_max - vec_min > 1e-8:
        vec_norm = (vec_scores - vec_min) / (vec_max - vec_min)
    else:
        vec_norm = np.zeros_like(vec_scores)

    hybrid_scores = HYBRID_ALPHA * vec_norm + (1.0 - HYBRID_ALPHA) * bm25_norm

    for i, candidate in enumerate(candidates):
        candidate["hybrid_score"] = float(hybrid_scores[i])

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    final_results = candidates[:RETURN_TOPK]

    return {
        "query": query,
        "results": [
            {
                "preferred_term": row["preferred_term"],
                "scope_note": row["scope_note"],
                "bm25_score": float(row["bm25_score"]),
                "vec_score": float(row["vec_score"]),
                "hybrid_score": float(row["hybrid_score"]),
            }
            for row in final_results
        ],
    }
