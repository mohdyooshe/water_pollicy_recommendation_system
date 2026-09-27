"""
OCR Module for Water Policy NLP Pipeline.
Provides robust optical character recognition for scanned PDFs using PyMuPDF page rendering + pytesseract,
with fallback and configuration for OCR languages.
"""

import os
from pathlib import Path
from typing import Optional, Tuple
import pymupdf
from PIL import Image
import pytesseract

from config import TESSERACT_CMD, DEFAULT_OCR_LANGUAGE, OCR_DPI, find_tesseract_binary


def get_configured_pytesseract():
    """Ensure pytesseract points to the correct binary if available."""
    cmd = find_tesseract_binary()
    if os.path.isabs(cmd) and os.path.exists(cmd):
        pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def is_tesseract_available() -> bool:
    """Check if Tesseract binary is accessible and executable."""
    try:
        tess = get_configured_pytesseract()
        ver = tess.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_page_pixmap(page: pymupdf.Page, lang: str = DEFAULT_OCR_LANGUAGE, dpi: int = OCR_DPI) -> str:
    """
    Render a PyMuPDF PDF page into a high-DPI image and extract text via Tesseract OCR.
    Rendering via PyMuPDF avoids requiring poppler-utils on Windows.
    """
    tess = get_configured_pytesseract()
    # Render page to pixmap at specified DPI
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    text = tess.image_to_string(img, lang=lang)
    return text


def ocr_pdf_document(pdf_path: str, lang: str = DEFAULT_OCR_LANGUAGE, max_pages: Optional[int] = None) -> Tuple[str, dict]:
    """
    Performs full document OCR on a scanned PDF file.
    Returns extracted text string and extraction metadata dictionary.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not is_tesseract_available():
        error_msg = (
            f"Tesseract OCR is not accessible at '{TESSERACT_CMD}'. "
            "Please ensure Tesseract is installed and its binary is on PATH."
        )
        return "", {"status": "FAILED", "error": error_msg, "extraction_method": "OCR", "pages": 0}

    extracted_pages = []
    doc = pymupdf.open(str(path))
    total_pages = len(doc)
    pages_to_process = min(total_pages, max_pages) if max_pages else total_pages

    for page_num in range(pages_to_process):
        page = doc[page_num]
        try:
            page_text = ocr_page_pixmap(page, lang=lang)
            if page_text.strip():
                extracted_pages.append(page_text)
        except Exception as e:
            extracted_pages.append(f"[OCR Error on page {page_num+1}: {e}]")

    doc.close()
    full_text = "\n\n".join(extracted_pages)
    metadata = {
        "status": "SUCCESS" if full_text.strip() else "EMPTY_OUTPUT",
        "extraction_method": "OCR",
        "pages_processed": pages_to_process,
        "total_pages": total_pages,
        "language": lang
    }
    return full_text, metadata
