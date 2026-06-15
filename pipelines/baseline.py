import logging
from src.retrieval.dense_retriever import dense_retrieve
from src.generation.generator import generate_baseline
from config import cfg
import groq as _groq
from config import cfg

logger = logging.getLogger(__name__)


def run_baseline(query: str) -> dict:
    """
    Baseline pipeline:
    1. Simple dense retrieval (top-5)
    2. Vanilla generation prompt
    No query rewriting, no BM25, no re-ranking.
    """
    chunks = dense_retrieve(query, top_k=cfg.rerank_top_k)
    result = generate_baseline(query, chunks)
    logger.info(f"Baseline answer generated for: {query[:60]}")
    return result


def run_baseline_batch(queries: list) -> list:
    results = []
    for item in queries:
        query = item["query"] if isinstance(item, dict) else item
        result = run_baseline(query)
        if isinstance(item, dict):
            result["ground_truth"] = item.get("ground_truth", "")
            result["query_type"] = item.get("type", "")
        results.append(result)
    return results
