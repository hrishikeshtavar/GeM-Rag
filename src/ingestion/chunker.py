import json
import uuid
import logging
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion.parser import ParsedDocument

logger = logging.getLogger(__name__)


def make_splitter(chunk_size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(
    docs: list[ParsedDocument],
    parent_size: int = 1024,
    child_size: int = 256,
    overlap: int = 32,
) -> tuple[list[dict], list[dict], dict]:
    """
    Returns:
        parent_chunks  — large chunks for generation context
        child_chunks   — small chunks for retrieval (each linked to a parent)
        docstore       — {parent_id: parent_chunk} for fast lookup at generation time
    """
    parent_splitter = make_splitter(parent_size, overlap)
    child_splitter = make_splitter(child_size, overlap)

    parent_chunks, child_chunks, docstore = [], [], {}

    for doc in docs:
        meta = doc.metadata.model_dump()

        # Split each section separately to preserve section context
        for section_name, section_text in doc.sections.items():
            if len(section_text.strip()) < 50:
                continue

            parents = parent_splitter.split_text(section_text)

            for parent_text in parents:
                parent_id = str(uuid.uuid4())
                parent_meta = {**meta, "section": section_name, "chunk_type": "parent"}

                parent_chunk = {
                    "id": parent_id,
                    "text": parent_text,
                    "metadata": parent_meta,
                }
                parent_chunks.append(parent_chunk)
                docstore[parent_id] = parent_chunk

                # Each parent splits into multiple children
                children = child_splitter.split_text(parent_text)
                for i, child_text in enumerate(children):
                    child_id = str(uuid.uuid4())
                    child_chunk = {
                        "id": child_id,
                        "text": child_text,
                        "metadata": {
                            **parent_meta,
                            "chunk_type": "child",
                            "parent_id": parent_id,
                            "child_index": i,
                            "section_prefix": f"[{section_name}] ",
                        },
                    }
                    child_chunks.append(child_chunk)

    logger.info(f"Created {len(parent_chunks)} parent chunks and {len(child_chunks)} child chunks")
    return parent_chunks, child_chunks, docstore


def save_docstore(docstore: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(docstore, f)
    logger.info(f"Saved docstore with {len(docstore)} entries to {path}")


def load_docstore(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
