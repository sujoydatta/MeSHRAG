import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from app.chroma_store import get_client
from app.embeddings import ollama_embed
from app.config import CHROMA_COLLECTION, CHROMA_BATCH_SIZE

JSON_PATH = "/app/data/mesh_terms_to_descriptions.json"


def build_search_text(term: str, description: str) -> str:
    return f"Term: {term}. Description: {description}"


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Expected JSON format: {term: description}")

    client = get_client()

    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=CHROMA_COLLECTION)

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for idx, (term, description) in enumerate(data.items(), start=1):
        if not term or not description:
            continue

        term = str(term).strip()
        description = str(description).strip()
        search_text = build_search_text(term, description)
        emb = ollama_embed(search_text)

        ids.append(term.lower().replace(" ", "_"))
        documents.append(description)
        metadatas.append({
            "preferred_term": term,
            "preferred_term_lower": term.lower(),
            "search_text": search_text,
        })
        embeddings.append(emb)

        if idx % 100 == 0:
            print(f"Prepared {idx} terms...")

    total = len(ids)
    print(f"Starting batch insert of {total} terms...")

    for start in range(0, total, CHROMA_BATCH_SIZE):
        end = min(start + CHROMA_BATCH_SIZE, total)

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end]
        )

        print(f"Inserted batch {start} to {end} / {total}")

    print(f"Loaded {total} MeSH terms into Chroma.")


if __name__ == "__main__":
    main()
