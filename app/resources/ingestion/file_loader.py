"""
file_loader.py
--------------
Handles PDF file validation and safe persistence to the .tmp/uploads directory.
Acts as the gatekeeper before the ingestion pipeline begins processing.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from werkzeug.datastructures import FileStorage

from app.utils.logger import get_logger

logger = get_logger(__name__)

UPLOAD_DIR = Path(__file__).resolve().parents[4] / ".tmp" / "uploads"
ALLOWED_EXTENSION = ".pdf"
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class FileLoader:
    """
    Validates and persists an uploaded PDF file to the local upload directory.
    """

    @staticmethod
    def _ensure_upload_dir() -> None:
        """Create the upload directory if it does not exist."""
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate(file: FileStorage) -> None:
        """
        Validate the uploaded file against allowed type and size constraints.

        Args:
            file: Werkzeug FileStorage object from the Flask request.

        Raises:
            ValueError: If the file is missing, not a PDF, or exceeds max size.
        """
        if not file or not file.filename:
            raise ValueError("No file was provided in the request.")

        suffix = Path(file.filename).suffix.lower()
        if suffix != ALLOWED_EXTENSION:
            raise ValueError(
                f"Invalid file type '{suffix}'. Only .pdf files are accepted."
            )

        # Seek to end to measure size without full read
        file.stream.seek(0, os.SEEK_END)
        size = file.stream.tell()
        file.stream.seek(0)

        if size > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File size ({size / (1024*1024):.1f} MB) exceeds the "
                f"{MAX_FILE_SIZE_MB} MB limit."
            )

    @staticmethod
    def save(file: FileStorage) -> Path:
        """
        Validate and save the uploaded PDF to the upload directory.

        A UUID prefix is prepended to the original filename to prevent
        collisions when the same file is uploaded multiple times.

        Args:
            file: Werkzeug FileStorage from the Flask request.

        Returns:
            Absolute Path to the saved file.

        Raises:
            ValueError: On validation failure.
            OSError: If saving fails due to filesystem issues.
        """
        FileLoader._validate(file)
        FileLoader._ensure_upload_dir()

        original_name = Path(file.filename).name
        unique_name = f"{uuid.uuid4().hex}_{original_name}"
        destination = UPLOAD_DIR / unique_name

        try:
            file.save(str(destination))
        except OSError as exc:
            raise OSError(f"Failed to save file to '{destination}': {exc}") from exc

        logger.info("File saved: %s (%s)", original_name, destination)
        return destination
