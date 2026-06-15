from pathlib import Path
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

@dataclass
class Config:
    # LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_model: str = "llama-3.3-70b-versatile"
    baseline_model: str = "llama-3.1-8b-instant"

    # Embeddings (local, free)
    embed_model: str = "BAAI/bge-large-en-v1.5"
    embed_batch_size: int = 32
    embed_instruction: str = "Represent this Government procurement document for retrieval: "

    # Chunking
    parent_chunk_size: int = 1024
    child_chunk_size: int = 256
    chunk_overlap: int = 32

    # Retrieval
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 5

    # ChromaDB
    chroma_dir: str = str(DATA_DIR / "chroma_db")
    child_collection: str = "gem_children"
    parent_collection: str = "gem_parents"

    # Generation
    max_tokens: int = 1024
    temperature: float = 0.1

    # Paths
    bm25_index_path: str = str(DATA_DIR / "bm25_index.pkl")
    docstore_path: str = str(DATA_DIR / "docstore.json")
    processed_dir: str = str(DATA_DIR / "processed")
    raw_dir: str = str(DATA_DIR / "raw")
    test_set_path: str = str(BASE_DIR / "src" / "evaluation" / "test_set.json")
    results_dir: str = str(BASE_DIR / "results")

cfg = Config()
