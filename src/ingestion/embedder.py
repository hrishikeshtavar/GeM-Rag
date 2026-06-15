import logging
import chromadb
import pickle
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from config import cfg

logger = logging.getLogger(__name__)

_embed_model = None

def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        logger.info(f"Loading embedding model: {cfg.embed_model}")
        _embed_model = SentenceTransformer(cfg.embed_model)
    return _embed_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embed_model()
    instructed = [cfg.embed_instruction + t for t in texts]
    embeddings = model.encode(
        instructed,
        batch_size=cfg.embed_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return embeddings.tolist()


def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=cfg.chroma_dir)


def index_to_chroma(chunks: list[dict], collection_name: str) -> None:
    client = get_chroma_client()

    # Reset collection if it exists
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    logger.info(f"Embedding {len(texts)} chunks for collection '{collection_name}'")
    embeddings = embed_texts(texts)

    # Upsert in batches of 500
    batch_size = 500
    for i in tqdm(range(0, len(chunks), batch_size), desc="Indexing to ChromaDB"):
        collection.upsert(
            ids=ids[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            documents=texts[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
        )

    logger.info(f"Indexed {len(chunks)} chunks into '{collection_name}'")


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    logger.info("Building BM25 index...")
    tokenised = [c["text"].lower().split() for c in chunks]
    index = BM25Okapi(tokenised)
    return index


def save_bm25(index: BM25Okapi, chunks: list[dict], path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump({"index": index, "chunks": chunks}, f)
    logger.info(f"Saved BM25 index to {path}")


def load_bm25(path: str) -> tuple[BM25Okapi, list[dict]]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["index"], data["chunks"]
