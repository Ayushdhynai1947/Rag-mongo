"""
rag_handler.py
--------------
Orchestrates the query pipeline.

Phase 1: Delegates to Retriever and returns raw chunks directly.
Phase 2: Will pass retrieved chunks to generator.py for LLM synthesis.
"""

from __future__ import annotations

from app.resources.query.retriever import Retriever, RetrievedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RAGHandler:
    """
    Entry point for the query pipeline.
    Coordinates retrieval (and in Phase 2, answer generation).
    """

    def __init__(self, top_k: int = 5) -> None:
        self._retriever = Retriever(top_k=top_k)

    def query(self, question: str, doc_id: str | None = None) -> dict:
        """
        Process a user question and return the most relevant chunks.

        Args:
            question: Natural language question from the user.
            doc_id:   Optional document ID to restrict retrieval scope.

        Returns:
            Dict containing 'chunks' list, total 'count', and active 'doc_id' filter.

        Raises:
            ValueError: If question is empty.
            RuntimeError: On retrieval pipeline failure.
        """
        if not question or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        logger.info(
            "RAGHandler processing question: '%s' | doc_id filter: %s",
            question[:100],
            doc_id or "none",
        )

        chunks: list[RetrievedChunk] = self._retriever.retrieve(question, doc_id=doc_id)

        return {
            "count": len(chunks),
            "doc_id_filter": doc_id,
            "chunks": [chunk.to_dict() for chunk in chunks],
            # Phase 2 slot: "answer": generator.generate(question, chunks)
        }
