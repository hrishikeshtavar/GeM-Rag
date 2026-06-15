import logging
from src.retrieval.dense_retriever import dense_retrieve
from src.retrieval.sparse_retriever import sparse_retrieve
from config import cfg

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}
    for result_list in result_lists:
        for rank, chunk in enumerate(result_list, start=1):
            chunk_id = chunk["id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunk_map[chunk_id] = chunk
    merged = sorted(chunk_map.values(), key=lambda c: scores[c["id"]], reverse=True)
    for chunk in merged:
        chunk["rrf_score"] = scores[chunk["id"]]
    return merged


def hybrid_retrieve(query: str, top_k: int = 30, filters: dict = None) -> list[dict]:
    dense_results = dense_retrieve(query, top_k=cfg.dense_top_k, filters=filters)
    sparse_results = sparse_retrieve(query, top_k=cfg.bm25_top_k)
    fused = reciprocal_rank_fusion([dense_results, sparse_results], k=cfg.rrf_k)
    top = fused[:top_k]
    logger.debug(f"Hybrid: {len(dense_results)} dense + {len(sparse_results)} sparse -> {len(top)} fused")
    return top
