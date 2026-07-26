"""
ingestor.py
-----------
Orchestrates the full PDF ingestion pipeline:
  1. Extract text from PDF pages via PDFExtractor
  2. Chunk pages via TextChunker
  3. Generate embeddings for each chunk via Embedder
  4. Bulk-insert enriched documents into MongoDB with a doc_id

Each ingestion run is tagged with a `doc_id` (caller-supplied or auto-generated UUID).
This allows downstream retrieval to be filtered by document.
"""

from __future__ import annotations

import datetime
import uuid
from pathlib import Path

from tqdm import tqdm

from app.utils.common.text_utils import PDFExtractor, TextChunker, TextChunk
from app.utils.db.mongo_client import MongoClientManager
from app.utils.llm.embedder import Embedder
from app.utils.logger import get_logger

logger = get_logger(__name__)


class IngestionResult:
    """Holds the outcome of a single PDF ingestion run."""

    def __init__(self, source_file: str, chunks_stored: int, doc_id: str) -> None:
        self.source_file = source_file
        self.chunks_stored = chunks_stored
        self.doc_id = doc_id

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "chunks_stored": self.chunks_stored,
        }


class Ingestor:
    """
    Coordinates extract → chunk → embed → store for a single PDF file.

    Each Ingestor instance owns its own Embedder and MongoDB collection
    handle to avoid sharing state across requests.
    """

    def __init__(self) -> None:
        self._chunker = TextChunker()
        self._embedder = Embedder()
        self._collection = MongoClientManager.get_collection()

    def ingest(self, pdf_path: Path, doc_id: str | None = None) -> IngestionResult:
        """
        Run the full ingestion pipeline for one PDF file.

        Args:
            pdf_path: Absolute path to the PDF on disk.
            doc_id:   Optional caller-supplied document identifier.
                      If not provided, a UUID is auto-generated.
                      All chunks from this PDF share the same doc_id,
                      enabling filtered retrieval later.

        Returns:
            IngestionResult with doc_id, source filename, and stored chunk count.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            RuntimeError: On embedding or DB insertion failure.
        """
        # Assign or generate doc_id
        resolved_doc_id = doc_id.strip() if doc_id and doc_id.strip() else str(uuid.uuid4())
        source_file = pdf_path.name

        logger.info(
            "Starting ingestion for: '%s' | doc_id: %s", source_file, resolved_doc_id
        )

        # Step 1 — Extract
        pages = PDFExtractor.extract(pdf_path)

        # Step 2 — Chunk
        chunks: list[TextChunk] = self._chunker.chunk_pages(pages, source_file)
        if not chunks:
            raise ValueError(
                f"No text could be extracted from '{source_file}'. "
                "The PDF may be scanned/image-based (OCR required) or completely empty. "
                "Check the ingestion logs for per-page warnings."
            )

        # Step 3 — Embed (batch for efficiency)
        texts = [chunk.text for chunk in chunks]
        try:
            embeddings = self._embedder.embed_batch(texts)
        except Exception as exc:
            raise RuntimeError(
                f"Embedding generation failed for '{source_file}': {exc}"
            ) from exc

        # Step 4 — Build MongoDB documents (each tagged with doc_id)
        now_iso = datetime.datetime.utcnow().isoformat() + "Z"
        documents = []
        for chunk, embedding in tqdm(
            zip(chunks, embeddings),
            total=len(chunks),
            desc=f"Preparing docs [{source_file}]",
            leave=False,
        ):
            documents.append(
                {
                    "doc_id": resolved_doc_id,
                    "source_file": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "embedding": embedding,
                    "metadata": {
                        "page": chunk.page_number,
                        "source": chunk.source_file,
                        "char_count": len(chunk.text),
                        "ingested_at": now_iso,
                    },
                }
            )

        # Step 5 — Bulk insert
        try:
            result = self._collection.insert_many(documents, ordered=False)
        except Exception as exc:
            raise RuntimeError(
                f"MongoDB bulk insert failed for '{source_file}': {exc}"
            ) from exc

        stored_count = len(result.inserted_ids)
        logger.info(
            "Ingestion complete for '%s': %d chunk(s) stored | doc_id: %s",
            source_file,
            stored_count,
            resolved_doc_id,
        )
        return IngestionResult(
            source_file=source_file,
            chunks_stored=stored_count,
            doc_id=resolved_doc_id,
        )
