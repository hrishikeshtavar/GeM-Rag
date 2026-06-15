import re
import json
import logging
import pandas as pd
from pathlib import Path
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from datasets import Dataset
from config import cfg

logger = logging.getLogger(__name__)


def get_ragas_llm():
    return ChatGroq(model="llama-3.1-8b-instant", groq_api_key=cfg.groq_api_key, temperature=0)


def get_ragas_embeddings():
    return HuggingFaceEmbeddings(model_name=cfg.embed_model)


def evaluate_retrieval(results: list[dict]) -> dict:
    """
    Computes Precision@k, Recall@k, MRR for retrieval results.
    Each result must have: query, retrieved_chunks, relevant_chunk_ids
    """
    precision_scores, recall_scores, mrr_scores = [], [], []

    for r in results:
        retrieved_ids = [c["id"] for c in r["retrieved_chunks"]]
        relevant_ids = set(r.get("relevant_chunk_ids", []))
        if not relevant_ids:
            continue

        hits = [1 if rid in relevant_ids else 0 for rid in retrieved_ids]
        k = len(retrieved_ids)

        precision_scores.append(sum(hits) / k if k > 0 else 0)
        recall_scores.append(sum(hits) / len(relevant_ids))

        mrr = 0.0
        for rank, hit in enumerate(hits, 1):
            if hit:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)

    return {
        "precision_at_k": round(sum(precision_scores) / len(precision_scores), 4) if precision_scores else 0,
        "recall_at_k":    round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0,
        "mrr":            round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 0,
    }


def evaluate_generation(results: list[dict]) -> dict:
    """
    Runs RAGAS evaluation on generation results.
    Each result must have: query, answer, contexts (list of strings), ground_truth
    """
    data = {
        "question":   [r["query"] for r in results],
        "answer":     [r["answer"] for r in results],
        "contexts":   [[c["text"] for c in r["chunks_used"]] for r in results],
        "ground_truth": [r.get("ground_truth", "") for r in results],
    }
    dataset = Dataset.from_dict(data)

    ragas_result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=get_ragas_llm(),
        embeddings=get_ragas_embeddings(),
    )

    return {
        "faithfulness":       round(ragas_result["faithfulness"], 4),
        "answer_relevancy":   round(ragas_result["answer_relevancy"], 4),
        "context_recall":     round(ragas_result["context_recall"], 4),
        "context_precision":  round(ragas_result["context_precision"], 4),
    }


def save_results(metrics: dict, path: str, label: str = "") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"pipeline": label, **metrics}])
    df.to_csv(path, index=False)
    logger.info(f"Saved results to {path}")
    print(df.to_string(index=False))

def evaluate_retrieval_proxy(results: list) -> dict:
    """
    Proxy retrieval evaluation: checks whether ground truth keywords
    appear in the retrieved chunks (hit = relevant chunk retrieved).
    """
    precision_scores, recall_scores, mrr_scores = [], [], []
    for r in results:
        if r.get("query_type") == "out_of_scope":
            continue
        gt = r.get("ground_truth", "").lower()
        if not gt or gt == "insufficient information in the retrieved documents.":
            continue
        gt_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", gt))
        chunks = r.get("chunks_used", [])
        hits = []
        for chunk in chunks:
            chunk_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", chunk.get("text","").lower()))
            hits.append(1 if len(gt_tokens & chunk_tokens) / max(len(gt_tokens),1) > 0.15 else 0)
        k = len(hits)
        if k == 0:
            continue
        precision_scores.append(sum(hits) / k)
        recall_scores.append(min(sum(hits), 1))
        mrr = next((1.0/(i+1) for i,h in enumerate(hits) if h), 0.0)
        mrr_scores.append(mrr)
    return {
        "precision_at_k": round(sum(precision_scores)/max(len(precision_scores),1), 4),
        "recall_at_k":    round(sum(recall_scores)/max(len(recall_scores),1), 4),
        "mrr":            round(sum(mrr_scores)/max(len(mrr_scores),1), 4),
    }
