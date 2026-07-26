"""
embedder.py
-----------
Local embedding wrapper using sentence-transformers.

The SentenceTransformer model is held as a class-level singleton so it is
loaded exactly once for the lifetime of the process, regardless of how many
Embedder instances are created across requests.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from app.utils.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    # ------------------------------------------------------------------ #
    # Class-level singleton — shared across ALL Embedder instances        #
    # ------------------------------------------------------------------ #
    _model: SentenceTransformer | None = None
    _loaded_model_name: str | None = None

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.EMBEDDING_MODEL
        self._expected_dim = settings.EMBEDDING_DIM
        # Eagerly load the model when the first Embedder is created
        self._ensure_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> list[float]:
        """Embed a single string and return the vector."""
        if not text or not text.strip():
            raise ValueError("Cannot embed an empty or whitespace-only string.")
        vector = Embedder._model.encode(text, show_progress_bar=False).tolist()
        self._validate_dimensions(vector)
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of strings and return a list of vectors.
        The returned list has the same length as the input — empty strings
        are replaced with a zero vector so indices stay aligned with chunks.
        """
        if not texts:
            raise ValueError("texts list must not be empty.")

        valid_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        skipped = len(texts) - len(valid_indices)

        if skipped:
            logger.warning(
                "%d empty/whitespace string(s) skipped during batch embedding.",
                skipped,
            )
        if not valid_indices:
            raise ValueError("All provided texts are empty. Nothing to embed.")

        valid_texts = [texts[i] for i in valid_indices]
        raw_vectors = Embedder._model.encode(
            valid_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        # Re-assemble full-length list, filling skipped positions with zeros
        zero = [0.0] * self._expected_dim
        result: list[list[float]] = [zero] * len(texts)
        for list_pos, original_idx in enumerate(valid_indices):
            vec = raw_vectors[list_pos]
            self._validate_dimensions(vec)
            result[original_idx] = vec

        logger.debug("Batch embedded %d text(s) (%d skipped).", len(valid_indices), skipped)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """Load the model into the class-level singleton if not already loaded."""
        if Embedder._model is not None and Embedder._loaded_model_name == self._model_name:
            return
        try:
            logger.info("Loading local embedding model: %s", self._model_name)
            Embedder._model = SentenceTransformer(self._model_name)
            Embedder._loaded_model_name = self._model_name
            logger.info("Embedding model loaded successfully.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc

    def _validate_dimensions(self, vector: list[float]) -> None:
        actual_dim = len(vector)
        if actual_dim != self._expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._expected_dim}, "
                f"got {actual_dim}. Check EMBEDDING_MODEL and EMBEDDING_DIM in .env."
            )
