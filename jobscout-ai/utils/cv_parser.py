"""
CV file parser supporting PDF (.pdf) and Word (.docx) formats.

parse_cv() is the single public entry point. It dispatches to the
appropriate parser based on the filename extension, cleans the
extracted text, and returns a single normalized string.
"""

import io
import re

import pdfplumber
from docx import Document
from fastapi import HTTPException


def parse_cv(file_bytes: bytes, filename: str) -> str:
    """
    Parse a CV file and return the full extracted text.

    Supports PDF and DOCX formats. Strips excessive whitespace and
    normalises newlines before returning.

    Args:
        file_bytes: Raw bytes of the uploaded CV file.
        filename: Original filename used to determine the file type.

    Returns:
        A clean, full-text string extracted from the document.

    Raises:
        HTTPException(400): If the file extension is not .pdf or .docx.
    """
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        return _parse_pdf(file_bytes)

    if filename_lower.endswith(".docx"):
        return _parse_docx(file_bytes)

    raise HTTPException(
        status_code=400,
        detail=(
            f"Unsupported file type '{filename}'. "
            "Please upload a PDF (.pdf) or Word document (.docx)."
        ),
    )


def _parse_pdf(file_bytes: bytes) -> str:
    """
    Extract text from every page of a PDF using pdfplumber.

    Args:
        file_bytes: Raw bytes of the PDF file.

    Returns:
        Cleaned text joined from all pages.
    """
    text_parts: list = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    return _clean_text("\n".join(text_parts))


def _parse_docx(file_bytes: bytes) -> str:
    """
    Extract text from all paragraphs of a DOCX file using python-docx.

    Args:
        file_bytes: Raw bytes of the DOCX file.

    Returns:
        Cleaned text joined from all non-empty paragraphs.
    """
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    return _clean_text("\n".join(paragraphs))


def _clean_text(text: str) -> str:
    """
    Normalise whitespace in extracted text.

    - Collapses multiple consecutive spaces into a single space.
    - Collapses runs of more than two newlines into two newlines.
    - Strips leading and trailing whitespace.

    Args:
        text: Raw extracted text string.

    Returns:
        Cleaned text string.
    """
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
