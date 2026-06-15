import logging
from groq import Groq
from src.ingestion.embedder import embed_texts
from config import cfg

logger = logging.getLogger(__name__)

HYDE_PROMPT = """You are a Government of India procurement officer writing GeM tender clauses.
Write a 3-sentence passage from a software development tender document that would directly answer:

"{query}"

Use formal procurement language. Include specific numbers, eligibility criteria, or technical
requirements if relevant. Do not answer the question directly — write as if you are the tender document."""


def generate_hypothetical_passage(query: str) -> str:
    """Generate a hypothetical tender passage that would answer the query."""
    client = Groq(api_key=cfg.groq_api_key)
    response = client.chat.completions.create(
        model=cfg.baseline_model,
        messages=[{"role": "user", "content": HYDE_PROMPT.format(query=query)}],
        max_tokens=200,
        temperature=0.7,
    )
    passage = response.choices[0].message.content.strip()
    logger.debug(f"HyDE passage: {passage[:100]}...")
    return passage


def hyde_retrieve(query: str, top_k: int = 20) -> list[dict]:
    """
    HyDE: embed a hypothetical tender passage instead of the raw query.
    Hypothetical passages share vocabulary with real tender docs,
    improving dense retrieval recall significantly.
    """
    import chromadb
    hypothetical = generate_hypothetical_passage(query)
    hyde_embedding = embed_texts([hypothetical])[0]

    client = chromadb.PersistentClient(path=cfg.chroma_dir)
    collection = client.get_collection(cfg.child_collection)

    results = collection.query(
        query_embeddings=[hyde_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "id": results["ids"][0][i],
            "text": doc,
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],
            "source": "hyde",
        })

    logger.debug(f"HyDE retrieval returned {len(chunks)} chunks")
    return chunks
