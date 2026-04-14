from fastapi import status


class AppError(Exception):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "internal_error"
    message = "An unexpected error occurred."

    def __init__(self, message: str | None = None, *, error_code: str | None = None, details: dict | None = None):
        self.message = message or self.message
        self.error_code = error_code or self.error_code
        self.details = details or {}
        super().__init__(self.message)


class BadRequestError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "bad_request"
    message = "The request is invalid."


class UpstreamServiceError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "upstream_service_error"
    message = "An upstream service returned an invalid response."


class EmbeddingServiceError(UpstreamServiceError):
    error_code = "embedding_service_error"
    message = "Failed to generate embeddings from the embedding service."


class LLMServiceError(UpstreamServiceError):
    error_code = "llm_service_error"
    message = "Failed to generate a response from the language model."


class ChromaServiceError(UpstreamServiceError):
    error_code = "vector_store_error"
    message = "Failed to fetch data from the vector store."


class ConceptExtractionError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    error_code = "concept_extraction_error"
    message = "The model did not return a valid concept extraction response."


class RecommendationError(AppError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "recommendation_error"
    message = "Failed to generate MeSH recommendations."


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "not_found"
    message = "The requested resource was not found."
