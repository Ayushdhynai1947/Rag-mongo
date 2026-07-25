"""
settings.py
-----------
Centralised environment configuration loader.
Loads .env once at import time and exposes typed constants
consumed across the entire application.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Immutable application-wide configuration resolved from environment variables."""

    # --- Application ---
    ENV: str = os.getenv("ENV", "development")
    PORT: int = int(os.getenv("PORT", "5000"))
    DEBUG: bool = ENV == "development"

    # --- MongoDB ---
    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "rag_db")
    MONGO_COLLECTION: str = os.getenv("MONGO_COLLECTION", "documents")
    VECTOR_INDEX_NAME: str = os.getenv("VECTOR_INDEX_NAME", "vector_index")

    # --- Embedding ---
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))

    def __init__(self) -> None:
        raise TypeError("Settings is a static configuration class and cannot be instantiated.")


# Single shared instance used across the app
settings = Settings
