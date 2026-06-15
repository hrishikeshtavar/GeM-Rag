import logging
from src.ingestion.embedder import load_bm25
from config import cfg

logger = logging.getLogger(__name__)

_bm25_index = None
_bm25_chunks = None


def load_index():
    global _bm25_index, _bm25_chunks
    if _bm25_index is None:
        _bm25_index, _bm25_chunks = load_bm25(cfg.bm25_index_path)
        logger.info(f"Loaded BM25 index with {len(_bm25_chunks)} chunks")


def sparse_retrieve(query: str, top_k: int = None) -> list[dict]:
    """
    Returns top_k chunks using BM25 keyword search.
    """
    top_k = top_k or cfg.bm25_top_k
    load_index()

    tokenised_query = query.lower().split()
    scores = _bm25_index.get_scores(tokenised_query)

    # Get top_k indices sorted by score descending
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    chunks = []
    for idx in top_indices:
        if scores[idx] > 0:
            chunk = _bm25_chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            chunk["source"] = "sparse"
            chunks.append(chunk)

    logger.debug(f"Sparse retrieval returned {len(chunks)} chunks for query: {query[:60]}")
    return chunks
