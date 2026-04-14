import requests
from requests import RequestException

from .config import LLM_MODEL, OLLAMA_URL
from .errors import LLMServiceError


def ollama_generate(prompt: str, system: str = "", temperature: float = 0.1, num_predict: int = 800) -> str:
    full_prompt = f"{system}\n\n{prompt}" if system else prompt

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": num_predict,
                },
            },
            timeout=240,
        )
        response.raise_for_status()
        data = response.json()
    except RequestException as exc:
        raise LLMServiceError(details={"reason": str(exc), "model": LLM_MODEL}) from exc
    except ValueError as exc:
        raise LLMServiceError(message="The LLM returned non-JSON HTTP content.", details={"reason": str(exc)}) from exc

    if "response" not in data:
        raise LLMServiceError(message="Unexpected Ollama generate response.", details={"response": data})

    return data["response"].strip()
