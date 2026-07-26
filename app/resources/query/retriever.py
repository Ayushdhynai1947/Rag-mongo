"""
retriever.py
------------
Retrieves the top-K most relevant document chunks for a given query.

Strategy (automatic):
  1. Attempts MongoDB $vectorSearch (requires Atlas or AtlasCLI local deployment).
  2. If Atlas search is not available (SearchNotEnabled / code 31082),
     falls back to an in-process cosine similarity search using NumPy.
     This works with any standard local MongoDB instance.

Optional doc_id filter:
  Pass doc_id to restrict retrieval to chunks from a specific ingested document.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from pymongo.errors import OperationFailure

from app.utils.config.settings import settings
from app.utils.db.mongo_client import MongoClientManager
from app.utils.llm.embedder import Embedder
from app.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_TOP_K = 5
# MongoDB error codes that indicate Atlas-only $vectorSearch support is unavailable.
_ATLAS_VECTORSEARCH_ERROR_CODES = {31082, 6047401}


@dataclass
class RetrievedChunk:
    """Represents a single chunk retrieved from vector search."""

    text: str
    source_file: str
    doc_id: str
    page: int
    chunk_index: int
    score: float

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source_file,
            "doc_id": self.doc_id,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 6),
        }


class Retriever:
    """
    Embeds a query string and retrieves the top-K nearest chunks from MongoDB.

    Automatically falls back from $vectorSearch to in-process cosine similarity
    when running against a standard (non-Atlas) MongoDB instance.
    Supports optional doc_id filtering in both search modes.
    """

    def __init__(self, top_k: int = DEFAULT_TOP_K) -> None:
        self._top_k = top_k
        self._embedder = Embedder()
        self._collection = MongoClientManager.get_collection()

    def retrieve(
        self, query: str, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        """
        Embed the query and retrieve the most relevant chunks.

        Args:
            query:  Natural language query string from the user.
            doc_id: Optional document ID to restrict search scope.
                    If provided, only chunks from that document are considered.

        Returns:
            List of RetrievedChunk objects ordered by descending similarity.

        Raises:
            ValueError: If the query string is empty.
            RuntimeError: On unrecoverable retrieval failure.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        logger.info(
            "Retrieving top-%d chunks | query: '%s' | doc_id filter: %s",
            self._top_k,
            query[:80],
            doc_id or "none",
        )

        # Embed the query
        try:
            query_vector = self._embedder.embed_text(query)
        except Exception as exc:
            raise RuntimeError(f"Failed to embed query: {exc}") from exc

        # Try Atlas $vectorSearch first, fall back to cosine if unavailable
        try:
            return self._atlas_search(query_vector, doc_id)
        except OperationFailure as exc:
            if exc.code in _ATLAS_VECTORSEARCH_ERROR_CODES:
                logger.warning(
                    "Atlas $vectorSearch not available (code %d). "
                    "Falling back to in-process cosine similarity search.",
                    exc.code,
                )
                return self._cosine_fallback(query_vector, doc_id)
            raise RuntimeError(
                f"$vectorSearch pipeline failed unexpectedly: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Retrieval failed unexpectedly: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Private: Atlas $vectorSearch (requires Atlas / AtlasCLI)
    # ------------------------------------------------------------------

    def _atlas_search(
        self, query_vector: list[float], doc_id: str | None
    ) -> list[RetrievedChunk]:
        """Run $vectorSearch pipeline with optional doc_id pre-filter."""

        vector_search_stage: dict = {
            "$vectorSearch": {
                "index": settings.VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": self._top_k * 10,
                "limit": self._top_k,
            }
        }

        # Add pre-filter when doc_id is provided
        if doc_id:
            vector_search_stage["$vectorSearch"]["filter"] = {"doc_id": {"$eq": doc_id}}

        pipeline = [
            vector_search_stage,
            {
                "$project": {
                    "_id": 0,
                    "text": 1,
                    "source_file": 1,
                    "doc_id": 1,
                    "chunk_index": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]

        results = list(self._collection.aggregate(pipeline))
        logger.info("Atlas $vectorSearch returned %d result(s).", len(results))
        return self._map_results(results)

    # ------------------------------------------------------------------
    # Private: In-process cosine similarity fallback
    # ------------------------------------------------------------------

    def _cosine_fallback(
        self, query_vector: list[float], doc_id: str | None
    ) -> list[RetrievedChunk]:
        """
        Fetch all (or filtered) documents from MongoDB and compute
        cosine similarity in-process using NumPy.

        This is suitable for local development and small-to-medium corpora.
        For production scale, switch to Atlas with proper vector indexing.
        """
        mongo_filter: dict = {}
        if doc_id:
            mongo_filter["doc_id"] = doc_id

        projection = {
            "_id": 0,
            "text": 1,
            "source_file": 1,
            "doc_id": 1,
            "chunk_index": 1,
            "metadata": 1,
            "embedding": 1,
        }

        docs = list(self._collection.find(mongo_filter, projection))
        if not docs:
            logger.warning(
                "Cosine fallback: no documents found%s.",
                f" for doc_id='{doc_id}'" if doc_id else "",
            )
            return []

        logger.info(
            "Cosine fallback: computing similarity over %d document(s).", len(docs)
        )

        # Build matrix of all stored embeddings
        q = np.array(query_vector, dtype=np.float32)
        matrix = np.array([doc["embedding"] for doc in docs], dtype=np.float32)

        # Cosine similarity: dot product of L2-normalised vectors
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
        matrix_norm = matrix / norms
        scores = matrix_norm @ q_norm  # shape: (N,)

        # Pick top-K by descending score
        top_indices = np.argsort(scores)[::-1][: self._top_k]

        results = []
        for idx in top_indices:
            doc = docs[int(idx)]
            doc["score"] = float(scores[idx])
            results.append(doc)

        logger.info("Cosine fallback returned %d result(s).", len(results))
        return self._map_results(results)

    # ------------------------------------------------------------------
    # Private: Map raw Mongo docs → RetrievedChunk dataclasses
    # ------------------------------------------------------------------

    @staticmethod
    def _map_results(docs: list[dict]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                text=doc.get("text", ""),
                source_file=doc.get("source_file", "unknown"),
                doc_id=doc.get("doc_id", ""),
                page=doc.get("metadata", {}).get("page", 0),
                chunk_index=doc.get("chunk_index", 0),
                score=doc.get("score", 0.0),
            )
            for doc in docs
        ]
