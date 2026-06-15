import logging
import chromadb
from src.ingestion.embedder import embed_texts, get_chroma_client
from config import cfg

logger = logging.getLogger(__name__)


def dense_retrieve(query: str, collection_name: str = None, top_k: int = None, filters: dict = None) -> list[dict]:
    collection_name = collection_name or cfg.child_collection
    top_k = top_k or cfg.dense_top_k

    client = get_chroma_client()
    collection = client.get_collection(collection_name)
    query_embedding = embed_texts([query])[0]

    where = None
    if filters:
        items = list(filters.items())
        if len(items) == 1:
            k, v = items[0]
            where = {k: {"$eq": v}}
        else:
            where = {"$and": [{k: {"$eq": v}} for k, v in items]}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "id": results["ids"][0][i],
            "text": doc,
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],
            "source": "dense",
        })

    logger.debug(f"Dense retrieval returned {len(chunks)} chunks for: {query[:60]}")
    return chunks
