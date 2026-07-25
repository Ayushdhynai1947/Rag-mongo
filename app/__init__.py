"""
app/__init__.py
---------------
Flask application factory.

Creates and configures the Flask app, registers all blueprints,
and attaches teardown hooks for clean resource disposal.
"""

from __future__ import annotations

from dotenv import load_dotenv
from flask import Flask

from app.utils.logger import get_logger

# Load .env before any other app module imports
load_dotenv()

logger = get_logger(__name__)


def create_app() -> Flask:
    """
    Application factory — instantiate and configure the Flask app.

    Returns:
        Fully configured Flask application instance.
    """
    app = Flask(__name__)

    # --- Register blueprints ---
    from app.routes import api  # noqa: PLC0415 (import inside function is intentional)
    app.register_blueprint(api)
    logger.info("Blueprint 'api' registered.")

    # --- Teardown: close MongoDB connection on app context exit ---
    from app.utils.db.mongo_client import MongoClientManager

    @app.teardown_appcontext
    def close_mongo(_exception: BaseException | None) -> None:  # noqa: ANN001
        MongoClientManager.close()

    logger.info("Flask application created. Environment: %s", app.config.get("ENV", "development"))
    return app
