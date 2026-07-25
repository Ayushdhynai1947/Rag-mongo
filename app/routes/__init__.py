"""
routes/__init__.py
------------------
Single unified Blueprint containing all API endpoints.

Endpoints:
    GET  /health          — Service liveness and MongoDB connectivity check
    POST /api/ingest      — Upload and ingest a PDF file
    POST /api/query       — Submit a question and retrieve top-K chunks

Error handling policy:
    - 400 Bad Request     : Caller error (missing field, invalid file type, empty query)
    - 422 Unprocessable   : Semantic/validation failure (empty PDF, dim mismatch)
    - 500 Internal Error  : Unexpected server-side failure
    All error responses follow the shape: { "error": "<message>" }
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request
from werkzeug.exceptions import BadRequest

from app.resources.health.health_handler import HealthHandler
from app.resources.ingestion.file_loader import FileLoader
from app.resources.ingestion.ingestor import Ingestor
from app.resources.query.rag_handler import RAGHandler
from app.utils.logger import get_logger

logger = get_logger(__name__)

api = Blueprint("api", __name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _error(message: str, status: int) -> tuple:
    """Return a uniform JSON error response."""
    logger.warning("Returning %d: %s", status, message)
    return jsonify({"error": message}), status


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@api.get("/health")
def health_check():
    """
    GET /health
    Service liveness and MongoDB connectivity check.
    """
    try:
        report = HealthHandler.check()
        status_code = 200 if report["status"] == "healthy" else 503
        return jsonify(report), status_code
    except Exception as exc:
        return _error(f"Health check failed unexpectedly: {exc}", 500)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

@api.post("/api/ingest")
def ingest_pdf():
    """
    POST /api/ingest
    Accepts a multipart/form-data PDF upload, runs the full ingestion
    pipeline, and returns the number of chunks stored.

    Request:
        Content-Type: multipart/form-data
        Body field:   file=<pdf_file>

    Response 200:
        { "status": "success", "source": "doc.pdf", "chunks_stored": 42 }
    """
    if "file" not in request.files:
        return _error("No 'file' field found in the request. Send a PDF via multipart/form-data.", 400)

    uploaded_file = request.files["file"]

    # Optional caller-supplied document identifier
    doc_id: str | None = request.form.get("doc_id") or None

    # --- Save to disk ---
    try:
        saved_path = FileLoader.save(uploaded_file)
    except ValueError as exc:
        return _error(str(exc), 400)
    except OSError as exc:
        return _error(str(exc), 500)

    # --- Run ingestion pipeline ---
    try:
        result = Ingestor().ingest(saved_path, doc_id=doc_id)
    except FileNotFoundError as exc:
        return _error(str(exc), 400)
    except ValueError as exc:
        return _error(str(exc), 422)
    except RuntimeError as exc:
        return _error(str(exc), 500)
    except Exception as exc:
        logger.exception("Unexpected error during ingestion of '%s'", saved_path.name)
        return _error(f"Unexpected ingestion error: {exc}", 500)

    return jsonify({
        "status": "success",
        "doc_id": result.doc_id,
        "source": result.source_file,
        "chunks_stored": result.chunks_stored,
    }), 200


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

@api.post("/api/query")
def query_chunks():
    """
    POST /api/query
    Accepts a JSON body with a 'question' field and returns the top-K
    most relevant chunks from the document collection.

    Request:
        Content-Type: application/json
        Body: { "question": "What is the refund policy?", "top_k": 5 }

    Response 200:
        {
            "count": 3,
            "chunks": [
                { "text": "...", "source": "doc.pdf", "page": 2,
                  "chunk_index": 7, "score": 0.912 }
            ]
        }
    """
    try:
        body = request.get_json(force=True, silent=True)
    except BadRequest:
        body = None

    if not body:
        return _error("Request body must be valid JSON with a 'question' field.", 400)

    question: str = body.get("question", "").strip()
    if not question:
        return _error("'question' field is required and must not be empty.", 400)

    top_k: int = int(body.get("top_k", 5))
    if top_k < 1 or top_k > 20:
        return _error("'top_k' must be an integer between 1 and 20.", 400)

    # Optional: restrict retrieval to a specific ingested document
    doc_id: str | None = body.get("doc_id") or None

    try:
        result = RAGHandler(top_k=top_k).query(question, doc_id=doc_id)
    except ValueError as exc:
        return _error(str(exc), 400)
    except RuntimeError as exc:
        return _error(str(exc), 500)
    except Exception as exc:
        logger.exception("Unexpected error during query: '%s'", question[:80])
        return _error(f"Unexpected query error: {exc}", 500)

    return jsonify(result), 200
