import os

# DATABASE_URL = os.getenv("DATABASE_URL")
OLLAMA_URL = os.getenv("OLLAMA_URL")
EMBED_MODEL = os.getenv("EMBED_MODEL")
CHROMA_BATCH_SIZE = int(os.getenv("CHROMA_BATCH_SIZE", "5000"))

CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "mesh_terms")

BM25_TOPK = int(os.getenv("BM25_TOPK", "20"))
VEC_TOPK = int(os.getenv("VEC_TOPK", "20"))
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.55"))
RETURN_TOPK = int(os.getenv("RETURN_TOPK", "10"))

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
CONCEPT_MAX_QUERIES_PER_SECTION = int(os.getenv("CONCEPT_MAX_QUERIES_PER_SECTION", "12"))
CANDIDATE_SHORTLIST_SIZE = int(os.getenv("CANDIDATE_SHORTLIST_SIZE", "40"))

MIN_FINAL_SCORE = float(os.getenv("MIN_FINAL_SCORE", "0.35"))
RELATIVE_SCORE_RATIO = float(os.getenv("RELATIVE_SCORE_RATIO", "0.60"))
MIN_HITS = int(os.getenv("MIN_HITS", "1"))
MIN_SECTIONS = int(os.getenv("MIN_SECTIONS", "1"))
