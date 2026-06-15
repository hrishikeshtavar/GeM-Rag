import logging
from src.retrieval.query_rewriter import rewrite_query
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.retrieval.hyde import hyde_retrieve
from src.retrieval.reranker import rerank
from src.ingestion.chunker import load_docstore
from src.generation.generator import generate_enhanced
from config import cfg

logger = logging.getLogger(__name__)

_docstore = None

def get_docstore() -> dict:
    global _docstore
    if _docstore is None:
        _docstore = load_docstore(cfg.docstore_path)
    return _docstore


def fetch_parent_context(chunks: list) -> list:
    """
    Swap each child chunk for its parent chunk to give the LLM
    more complete context at generation time.
    """
    docstore = get_docstore()
    seen, enriched = set(), []
    for chunk in chunks:
        parent_id = chunk.get("metadata", {}).get("parent_id")
        if parent_id and parent_id not in seen and parent_id in docstore:
            parent = docstore[parent_id].copy()
            parent["rerank_score"] = chunk.get("rerank_score", 0)
            enriched.append(parent)
            seen.add(parent_id)
        elif chunk["id"] not in seen:
            enriched.append(chunk)
            seen.add(chunk["id"])
    return enriched


def run_enhanced(query: str) -> dict:
    """
    Enhanced pipeline with 5 advanced RAG techniques:
    1. LLM query rewriting   — expands GeM-specific terminology
    2. HyDE                  — hypothetical document embedding
    3. Hybrid retrieval      — BM25 + dense via RRF fusion
    4. Cross-encoder rerank  — scores (query, chunk) pairs jointly
    5. Parent context fetch  — expands child chunks to full parent
    """
    # Step 1: Query rewriting
    rewritten = rewrite_query(query)
    expanded_query = rewritten.get("rewritten_query", query)
    filters = rewritten.get("metadata_filters") or None

    # Step 2: HyDE retrieval (dense with hypothetical passage)
    hyde_chunks = hyde_retrieve(expanded_query, top_k=15)

    # Step 3: Hybrid retrieval (BM25 + dense via RRF)
    hybrid_chunks = hybrid_retrieve(expanded_query, top_k=30, filters=filters)

    # Merge HyDE + hybrid, deduplicate by id
    seen_ids, all_candidates = set(), []
    for chunk in hyde_chunks + hybrid_chunks:
        if chunk["id"] not in seen_ids:
            all_candidates.append(chunk)
            seen_ids.add(chunk["id"])

    # Step 4: Cross-encoder re-ranking
    reranked = rerank(query, all_candidates, top_k=cfg.rerank_top_k)

    # Step 5: Expand to parent context
    final_chunks = fetch_parent_context(reranked)

    result = generate_enhanced(query, final_chunks)
    result["expanded_query"] = expanded_query
    result["sub_queries"] = rewritten.get("sub_queries", [])
    result["filters_applied"] = filters

    logger.info(f"Enhanced answer generated for: {query[:60]}")
    return result


def run_enhanced_batch(queries: list) -> list:
    results = []
    for item in queries:
        query = item["query"] if isinstance(item, dict) else item
        result = run_enhanced(query)
        if isinstance(item, dict):
            result["ground_truth"] = item.get("ground_truth", "")
            result["query_type"] = item.get("type", "")
        results.append(result)
    return results
