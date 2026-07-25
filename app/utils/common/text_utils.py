"""
text_utils.py
-------------
PDF text extraction and text chunking utilities.

Responsibilities:
- Extract raw text from PDF files page by page using PyMuPDF.
- Warn when a page yields no text (likely scanned/image-based).
- Split extracted text into overlapping chunks via LangChain's
  RecursiveCharacterTextSplitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Default chunking parameters
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


@dataclass
class PageContent:
    """Represents extracted text content from a single PDF page."""

    page_number: int
    text: str
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.text.strip())

    @property
    def is_empty(self) -> bool:
        return self.char_count == 0


@dataclass
class TextChunk:
    """Represents a single text chunk produced from a page."""

    text: str
    page_number: int
    chunk_index: int
    source_file: str


class PDFExtractor:
    """
    Handles text extraction from PDF files using PyMuPDF (fitz).
    Emits a warning for pages that appear to be image-based or empty.
    """

    @staticmethod
    def extract(pdf_path: str | Path) -> list[PageContent]:
        """
        Extract text from every page of the given PDF.

        Args:
            pdf_path: Absolute or relative path to the PDF file.

        Returns:
            List of PageContent objects, one per page.

        Raises:
            FileNotFoundError: If the PDF path does not exist.
            RuntimeError: If PyMuPDF fails to open the document.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found at path: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

        pages: list[PageContent] = []

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise RuntimeError(f"PyMuPDF failed to open '{path}': {exc}") from exc

        with doc:
            for page_num in range(len(doc)):
                page = doc[page_num]
                raw_text = page.get_text("text") or ""
                content = PageContent(page_number=page_num + 1, text=raw_text.strip())

                if content.is_empty:
                    logger.warning(
                        "Page %d of '%s' yielded no text. "
                        "It may be scanned or image-based (OCR required).",
                        page_num + 1,
                        path.name,
                    )

                pages.append(content)

        logger.info(
            "Extracted %d pages from '%s' (%d non-empty).",
            len(pages),
            path.name,
            sum(1 for p in pages if not p.is_empty),
        )
        return pages


class TextChunker:
    """
    Splits page text into overlapping fixed-size chunks using
    LangChain's RecursiveCharacterTextSplitter.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def chunk_pages(
        self, pages: list[PageContent], source_file: str
    ) -> list[TextChunk]:
        """
        Chunk all non-empty pages from a PDF into TextChunk objects.

        Args:
            pages: Extracted page content from PDFExtractor.
            source_file: Filename of the original PDF (for metadata).

        Returns:
            Ordered list of TextChunk objects with page and index metadata.
        """
        chunks: list[TextChunk] = []
        global_index = 0

        for page in pages:
            if page.is_empty:
                continue

            split_texts = self._splitter.split_text(page.text)
            for split in split_texts:
                chunks.append(
                    TextChunk(
                        text=split,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        source_file=source_file,
                    )
                )
                global_index += 1

        logger.info(
            "Produced %d chunks from '%s'.", len(chunks), source_file
        )
        return chunks
