"""
embedder.py
-----------
Sentence-Transformers embedding wrapper.

Loads the configured model once at class instantiation and exposes
methods to embed individual strings or batches. Validates output
dimensions against the configured EMBEDDING_DIM to catch
model/config mismatches early.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sentence_transformers import SentenceTransformer

from app.utils.config.settings import settings
from app.utils.logger import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)


class Embedder:
    """
    Wraps a SentenceTransformer model and provides typed embedding methods.

    The model is loaded once on first instantiation and reused for all
    subsequent calls — avoiding expensive repeated disk/network loads.
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialise the embedder and load the model.

        Args:
            model_name: HuggingFace model identifier. Defaults to
                        EMBEDDING_MODEL from settings.

        Raises:
            RuntimeError: If the model fails to load.
        """
        self._model_name = model_name or settings.EMBEDDING_MODEL
        self._expected_dim = settings.EMBEDDING_DIM

        try:
            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded successfully.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc

    def embed_text(self, text: str) -> list[float]:
        """
        Embed a single string.

        Args:
            text: Input string to embed.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            ValueError: If output dimension does not match EMBEDDING_DIM.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed an empty or whitespace-only string.")

        vector: list[float] = self._model.encode(text, show_progress_bar=False).tolist()
        self._validate_dimensions(vector)
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of strings efficiently.

        Args:
            texts: List of input strings. Empty strings are skipped
                   and a warning is logged for each.

        Returns:
            List of embedding vectors in the same order as valid inputs.

        Raises:
            ValueError: If texts is empty after filtering.
        """
        valid_texts = [t for t in texts if t and t.strip()]
        skipped = len(texts) - len(valid_texts)

        if skipped:
            logger.warning(
                "%d empty/whitespace string(s) were skipped during batch embedding.",
                skipped,
            )
        if not valid_texts:
            raise ValueError("All provided texts are empty. Nothing to embed.")

        vectors = self._model.encode(
            valid_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        for vec in vectors:
            self._validate_dimensions(vec)

        logger.debug("Batch embedded %d text(s).", len(valid_texts))
        return vectors

    def _validate_dimensions(self, vector: list[float]) -> None:
        """
        Assert the embedding vector matches the configured dimension.

        Raises:
            ValueError: On dimension mismatch.
        """
        actual_dim = len(vector)
        if actual_dim != self._expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._expected_dim}, "
                f"got {actual_dim}. Check EMBEDDING_MODEL and EMBEDDING_DIM in .env."
            )
