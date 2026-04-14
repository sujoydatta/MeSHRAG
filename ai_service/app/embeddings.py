import requests
from requests import RequestException

from .config import EMBED_MODEL, OLLAMA_URL
from .errors import EmbeddingServiceError


def ollama_embed(text: str) -> list[float]:
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
    except RequestException as exc:
        raise EmbeddingServiceError(details={"reason": str(exc), "model": EMBED_MODEL}) from exc
    except ValueError as exc:
        raise EmbeddingServiceError(message="The embedding service returned non-JSON HTTP content.", details={"reason": str(exc)}) from exc

    if "embedding" not in data:
        raise EmbeddingServiceError(message="Unexpected embedding response.", details={"response": data})

    return data["embedding"]
