"""
Run this after placing PDF files in data/raw/
Parses all PDFs, chunks them, builds ChromaDB + BM25 index.
Usage: python scripts/02_build_index.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.parser import parse_directory
from src.ingestion.chunker import chunk_documents, save_docstore
from src.ingestion.embedder import index_to_chroma, build_bm25_index, save_bm25
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    raw_dir = Path(cfg.raw_dir)
    pdfs = list(raw_dir.glob("*.pdf"))

    if not pdfs:
        logger.error(f"No PDFs found in {raw_dir}. Add tender PDFs and retry.")
        sys.exit(1)

    logger.info(f"Found {len(pdfs)} PDFs — starting pipeline")

    # Step 1: Parse
    logger.info("Step 1/4: Parsing PDFs...")
    docs = parse_directory(raw_dir)
    logger.info(f"Parsed {len(docs)} documents")

    # Step 2: Chunk
    logger.info("Step 2/4: Chunking documents...")
    parent_chunks, child_chunks, docstore = chunk_documents(
        docs,
        parent_size=cfg.parent_chunk_size,
        child_size=cfg.child_chunk_size,
        overlap=cfg.chunk_overlap,
    )

    # Step 3: Save docstore
    logger.info("Step 3/4: Saving docstore and building indexes...")
    save_docstore(docstore, cfg.docstore_path)

    # Step 4: Index to ChromaDB (child chunks for retrieval)
    index_to_chroma(child_chunks, cfg.child_collection)

    # Step 5: Build BM25 (child chunks)
    bm25_index = build_bm25_index(child_chunks)
    save_bm25(bm25_index, child_chunks, cfg.bm25_index_path)

    logger.info("Index build complete.")
    logger.info(f"  Parent chunks : {len(parent_chunks)}")
    logger.info(f"  Child chunks  : {len(child_chunks)}")
    logger.info(f"  Docstore size : {len(docstore)}")
    logger.info("Ready to run pipelines.")


if __name__ == "__main__":
    main()
