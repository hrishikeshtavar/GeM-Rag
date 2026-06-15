import logging
from sentence_transformers import CrossEncoder
from config import cfg

logger = logging.getLogger(__name__)

_rerank_model = None


def get_rerank_model() -> CrossEncoder:
    global _rerank_model
    if _rerank_model is None:
        logger.info("Loading cross-encoder re-ranker...")
        _rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _rerank_model


def rerank(query: str, chunks: list[dict], top_k: int = None) -> list[dict]:
    """
    Re-ranks candidates using a cross-encoder that scores
    (query, chunk) pairs jointly — far more accurate than
    bi-encoder scores alone.
    """
    top_k = top_k or cfg.rerank_top_k
    if not chunks:
        return []

    model = get_rerank_model()
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)

    logger.debug(f"Re-ranked {len(chunks)} chunks, returning top {top_k}")
    return reranked[:top_k]
