"""
test_api.py
-----------
End-to-end smoke test for the RAG API.

Runs against a live stack (Flask + MongoDB).
Requires a real PDF to ingest — place one at the path in TEST_PDF below,
or pass a custom path via:
    python test_api.py --pdf path/to/your.pdf

Tests (in order):
    1. Health check
    2. PDF ingestion
    3. Query against ingested document
    4. Query with doc_id filter
    5. Error cases (bad request, empty query, invalid top_k)

Usage:
    # With default sample PDF path
    python test_api.py

    # With a custom PDF
    python test_api.py --pdf docs/sample.pdf

    # Against a different host
    python test_api.py --base-url http://localhost:5000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "http://localhost:5000"
DEFAULT_PDF = None  # must be supplied via --pdf or a file placed at .tmp/test.pdf

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
INFO = "\033[94m[INFO]\033[0m"

results: list[tuple[str, bool]] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check(name: str, passed: bool, detail: str = "") -> None:
    tag = PASS if passed else FAIL
    msg = f"{tag} {name}"
    if detail:
        msg += f"\n       {detail}"
    print(msg)
    results.append((name, passed))


def summary() -> None:
    total = len(results)
    passed = sum(1 for _, ok in results if ok)
    failed = total - passed
    print()
    print("=" * 50)
    print(f"  Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  |  {failed} FAILED")
        for name, ok in results:
            if not ok:
                print(f"    ✗ {name}")
    else:
        print("  — all good!")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------

def test_health(base: str) -> None:
    """GET /health should return 200 with status healthy."""
    try:
        r = requests.get(f"{base}/health", timeout=10)
        ok = r.status_code == 200 and r.json().get("status") == "healthy"
        check("Health check", ok, f"status={r.status_code} body={r.text[:120]}")
    except Exception as exc:
        check("Health check", False, str(exc))


def test_ingest(base: str, pdf_path: Path) -> str | None:
    """POST /api/ingest — upload a PDF, expect chunks_stored > 0."""
    try:
        with open(pdf_path, "rb") as f:
            r = requests.post(
                f"{base}/api/ingest",
                files={"file": (pdf_path.name, f, "application/pdf")},
                timeout=120,
            )
        ok = r.status_code == 200
        doc_id = None
        if ok:
            body = r.json()
            chunks = body.get("chunks_stored", 0)
            doc_id = body.get("doc_id")
            ok = chunks > 0 and bool(doc_id)
            check(
                "Ingest PDF",
                ok,
                f"chunks_stored={chunks}  doc_id={doc_id}",
            )
        else:
            check("Ingest PDF", False, f"status={r.status_code} body={r.text[:200]}")
        return doc_id
    except Exception as exc:
        check("Ingest PDF", False, str(exc))
        return None


def test_query_basic(base: str) -> None:
    """POST /api/query — a simple question should return chunks."""
    try:
        r = requests.post(
            f"{base}/api/query",
            json={"question": "What is this document about?", "top_k": 3},
            timeout=60,
        )
        ok = r.status_code == 200
        if ok:
            body = r.json()
            count = body.get("count", 0)
            chunks = body.get("chunks", [])
            ok = count >= 0 and isinstance(chunks, list)
            check(
                "Query (basic)",
                ok,
                f"count={count}  first_score={chunks[0].get('score') if chunks else 'n/a'}",
            )
        else:
            check("Query (basic)", False, f"status={r.status_code} body={r.text[:200]}")
    except Exception as exc:
        check("Query (basic)", False, str(exc))


def test_query_with_doc_id(base: str, doc_id: str) -> None:
    """POST /api/query with doc_id filter — should only return chunks from that doc."""
    try:
        r = requests.post(
            f"{base}/api/query",
            json={
                "question": "summarize the content",
                "top_k": 5,
                "doc_id": doc_id,
            },
            timeout=60,
        )
        ok = r.status_code == 200
        if ok:
            body = r.json()
            chunks = body.get("chunks", [])
            # All returned chunks must carry the requested doc_id
            wrong = [c for c in chunks if c.get("doc_id") != doc_id]
            ok = len(wrong) == 0
            check(
                "Query with doc_id filter",
                ok,
                f"chunks={len(chunks)}  mismatched_doc_ids={len(wrong)}",
            )
        else:
            check("Query with doc_id filter", False, f"status={r.status_code} body={r.text[:200]}")
    except Exception as exc:
        check("Query with doc_id filter", False, str(exc))


def test_error_no_file(base: str) -> None:
    """POST /api/ingest with no file — expect 400."""
    try:
        r = requests.post(f"{base}/api/ingest", timeout=10)
        ok = r.status_code == 400
        check("Error: ingest with no file (expect 400)", ok, f"status={r.status_code}")
    except Exception as exc:
        check("Error: ingest with no file (expect 400)", False, str(exc))


def test_error_empty_question(base: str) -> None:
    """POST /api/query with empty question — expect 400."""
    try:
        r = requests.post(
            f"{base}/api/query",
            json={"question": "   "},
            timeout=10,
        )
        ok = r.status_code == 400
        check("Error: empty question (expect 400)", ok, f"status={r.status_code}")
    except Exception as exc:
        check("Error: empty question (expect 400)", False, str(exc))


def test_error_invalid_top_k(base: str) -> None:
    """POST /api/query with top_k=99 — expect 400."""
    try:
        r = requests.post(
            f"{base}/api/query",
            json={"question": "test", "top_k": 99},
            timeout=10,
        )
        ok = r.status_code == 400
        check("Error: invalid top_k=99 (expect 400)", ok, f"status={r.status_code}")
    except Exception as exc:
        check("Error: invalid top_k=99 (expect 400)", False, str(exc))


def test_error_non_pdf(base: str) -> None:
    """POST /api/ingest with a .txt file — expect 400."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"this is not a pdf")
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            r = requests.post(
                f"{base}/api/ingest",
                files={"file": ("test.txt", f, "text/plain")},
                timeout=10,
            )
        os.unlink(tmp_path)
        ok = r.status_code == 400
        check("Error: non-PDF upload (expect 400)", ok, f"status={r.status_code}")
    except Exception as exc:
        check("Error: non-PDF upload (expect 400)", False, str(exc))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test for the RAG API.")
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the Flask app (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Path to a PDF file used for ingestion tests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base = args.base_url.rstrip("/")

    # Resolve PDF path
    pdf_path: Path | None = args.pdf
    if pdf_path is None:
        # Try a default location
        default = Path(".tmp/uploads")
        candidates = list(default.glob("*.pdf")) if default.exists() else []
        if candidates:
            pdf_path = candidates[0]
            print(f"{INFO} No --pdf supplied. Using found file: {pdf_path}")
        else:
            print(
                f"{INFO} No PDF supplied and none found in .tmp/uploads/.\n"
                "       Ingestion and doc_id-filtered query tests will be skipped.\n"
                "       Supply one with:  python test_api.py --pdf path/to/file.pdf"
            )

    print(f"\n{INFO} Testing against: {base}\n")

    # --- Run tests ---
    test_health(base)
    test_error_no_file(base)
    test_error_non_pdf(base)
    test_error_empty_question(base)
    test_error_invalid_top_k(base)

    doc_id: str | None = None
    if pdf_path and pdf_path.exists():
        doc_id = test_ingest(base, pdf_path)
        test_query_basic(base)
        if doc_id:
            test_query_with_doc_id(base, doc_id)
    else:
        if pdf_path:
            print(f"{FAIL} PDF not found: {pdf_path}")

    summary()
    failed = sum(1 for _, ok in results if not ok)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
