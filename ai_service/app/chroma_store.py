import chromadb
from .config import CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION

_client = None
_collection = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(name=CHROMA_COLLECTION)#, metadata={"hnsw:space": "cosine"})
    return _collection
