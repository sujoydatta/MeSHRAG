import json
from typing import Dict

from app.database import get_conn
from app.embeddings import ollama_embed


JSON_PATH = "/data/mesh_descriptions.json"


def build_search_text(term: str, description: str) -> str:
    return f"Term: {term}. Description: {description}"


def load_json(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Expected JSON as {term: description}")

    cleaned: Dict[str, str] = {}
    for term, description in data.items():
        if not term or not description:
            continue
        cleaned[str(term).strip()] = str(description).strip()

    return cleaned


def main() -> None:
    records = load_json(JSON_PATH)
    print(f"Loaded {len(records)} MeSH descriptions from JSON")

    with get_conn() as conn:
        with conn.cursor() as cur:
            for idx, (term, description) in enumerate(records.items(), start=1):
                search_text = build_search_text(term, description)
                embedding = ollama_embed(search_text)

                cur.execute(
                    """
                    INSERT INTO mesh_terms (preferred_term, scope_note, search_text, embedding)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (preferred_term) DO UPDATE SET
                      scope_note = EXCLUDED.scope_note,
                      search_text = EXCLUDED.search_text,
                      embedding = EXCLUDED.embedding
                    """,
                    (term, description, search_text, embedding),
                )

                if idx % 100 == 0:
                    print(f"Processed {idx} terms...")

        conn.commit()

    print("Finished loading MeSH data.")


if __name__ == "__main__":
    main()
