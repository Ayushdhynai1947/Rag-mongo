"""
ingest_pdfs.py
--------------
CLI script for bulk-ingesting a directory of PDF files.

Usage:
    python execution/ingest_pdfs.py --dir .tmp/uploads/
    python execution/ingest_pdfs.py --dir .tmp/uploads/ --top-k 10

Options:
    --dir   Path to the directory containing PDF files (required)

The script processes each .pdf found in the directory in order,
prints a summary per file, and exits with code 1 if any file fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from app.resources.ingestion.ingestor import Ingestor  # noqa: E402
from app.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bulk-ingest PDF files into the RAG MongoDB collection."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        required=True,
        metavar="DIRECTORY",
        help="Path to directory containing .pdf files.",
    )
    return parser.parse_args()


def main() -> int:
    """
    Entry point for the CLI ingestion script.

    Returns:
        Exit code — 0 on full success, 1 if any file failed.
    """
    args = parse_args()
    target_dir: Path = args.dir.resolve()

    if not target_dir.exists():
        logger.error("Directory not found: %s", target_dir)
        return 1

    pdf_files = sorted(target_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No .pdf files found in: %s", target_dir)
        return 0

    logger.info("Found %d PDF file(s) to ingest in '%s'.", len(pdf_files), target_dir)

    ingestor = Ingestor()
    failed: list[str] = []

    for pdf_path in pdf_files:
        try:
            result = ingestor.ingest(pdf_path)
            print(
                f"  ✓  {result.source_file}  →  {result.chunks_stored} chunk(s) stored"
            )
        except Exception as exc:
            logger.error("Failed to ingest '%s': %s", pdf_path.name, exc)
            failed.append(pdf_path.name)

    print(f"\n{'='*50}")
    print(f"  Total:  {len(pdf_files)} file(s)")
    print(f"  OK:     {len(pdf_files) - len(failed)}")
    print(f"  Failed: {len(failed)}")
    if failed:
        print(f"  Failed files: {', '.join(failed)}")
    print(f"{'='*50}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
