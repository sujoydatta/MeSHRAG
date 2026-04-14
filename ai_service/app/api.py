from fastapi import FastAPI, Query
from pydantic import BaseModel, Field
import logging

from .logging_config import configure_logging
from .handlers import register_exception_handlers
from .services.fetch_service import MeshFetchService
from .services.recommendation_service import RecommendationService

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="MeSH Chroma + Ollama Search")
register_exception_handlers(app)

fetch_service = MeshFetchService()
recommendation_service = RecommendationService(fetch_service=fetch_service)


class RecommendRequest(BaseModel):
    title: str = Field(default="", description="Paper title")
    abstract: str = Field(default="", description="Paper abstract")
    methods: str = Field(default="", description="Methods section")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/mesh/search")
def search_mesh(q: str = Query(..., min_length=2)):
    return fetch_service.hybrid_search(q)


@app.get("/mesh/{term}")
def get_term(term: str):
    return fetch_service.direct_lookup(term)


@app.post("/mesh/recommend")
def recommend(payload: RecommendRequest):
    return recommendation_service.recommend(
        title=payload.title,
        abstract=payload.abstract,
        methods=payload.methods,
    )
