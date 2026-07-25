"""
health_handler.py
-----------------
System health check handler.
Verifies application liveness and MongoDB connectivity.
"""

from __future__ import annotations

from app.utils.db.mongo_client import MongoClientManager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class HealthHandler:
    """Performs system-level health diagnostics."""

    @staticmethod
    def check() -> dict:
        """
        Run all health checks and return a status report.

        Returns:
            Dict with 'status' (healthy/degraded) and per-component checks.
        """
        mongo_ok = MongoClientManager.ping()

        report = {
            "status": "healthy" if mongo_ok else "degraded",
            "components": {
                "mongodb": "connected" if mongo_ok else "unreachable",
            },
        }

        if not mongo_ok:
            logger.warning("Health check: MongoDB is unreachable.")

        return report
