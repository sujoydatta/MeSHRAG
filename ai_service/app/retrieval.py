from .services.fetch_service import MeshFetchService
from .services.recommendation_service import RecommendationService

_fetch_service = MeshFetchService()
_recommendation_service = RecommendationService(fetch_service=_fetch_service)


def direct_lookup(term: str):
    return _fetch_service.direct_lookup(term)


def hybrid_search(query: str):
    return _fetch_service.hybrid_search(query)


def recommend_mesh_terms(title="", abstract="", methods="", per_query_topk=8):
    return _recommendation_service.recommend(
        title=title,
        abstract=abstract,
        methods=methods,
        per_query_topk=per_query_topk,
    )
