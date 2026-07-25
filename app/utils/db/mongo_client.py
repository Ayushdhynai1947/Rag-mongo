"""
mongo_client.py
---------------
Singleton MongoDB connection manager.
Provides thread-safe access to the target database and collection
used for all vector and document operations.
"""

from __future__ import annotations

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ConfigurationError

from app.utils.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class MongoClientManager:
    """
    Manages a single shared MongoClient instance across the application lifecycle.
    Uses lazy initialisation — connection is only attempted on first access.
    """

    _client: MongoClient | None = None

    @classmethod
    def _get_client(cls) -> MongoClient:
        """Lazily initialise and return the MongoClient singleton."""
        if cls._client is None:
            try:
                cls._client = MongoClient(
                    settings.MONGO_URI,
                    serverSelectionTimeoutMS=5000,
                    connectTimeoutMS=5000,
                )
                # Force a connection check immediately
                cls._client.admin.command("ping")
                logger.info("MongoDB connection established successfully.")
            except (ConnectionFailure, ConfigurationError) as exc:
                logger.error("Failed to connect to MongoDB: %s", exc)
                raise
        return cls._client

    @classmethod
    def get_database(cls) -> Database:
        """Return the configured application database."""
        return cls._get_client()[settings.MONGO_DB_NAME]

    @classmethod
    def get_collection(cls) -> Collection:
        """Return the primary documents collection for vector storage."""
        return cls.get_database()[settings.MONGO_COLLECTION]

    @classmethod
    def ping(cls) -> bool:
        """
        Check if the MongoDB connection is alive.

        Returns:
            True if ping succeeds, False otherwise.
        """
        try:
            cls._get_client().admin.command("ping")
            return True
        except Exception as exc:
            logger.warning("MongoDB ping failed: %s", exc)
            return False

    @classmethod
    def close(cls) -> None:
        """Explicitly close the client connection (e.g., on app teardown)."""
        if cls._client is not None:
            cls._client.close()
            cls._client = None
            logger.info("MongoDB connection closed.")
