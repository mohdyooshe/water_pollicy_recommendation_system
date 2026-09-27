"""
Text Cleaner Module for Water Policy NLP Pipeline.
Implements conservative text cleaning that preserves policy terms, legal citations,
dates, numbers, and grammatical sentence flow while removing scanner noise, page numbers,
and header/footer boilerplate.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

from config import EXTRACTED_DIR, CLEANED_DIR, PRESERVED_WATER_TERMS


# Boilerplate recurring headers and disclaimers to remove conservatively
BOILERPLATE_PATTERNS = [
    r"DISCLAIMER:\s*This document is being furnished to you for your information.*?PRS Legislative Research\.",
    r"This paper can be downloaded in PDF format from IELRC’s website at http:\/\/www\.ielrc\.org\/[^\s]+",
    r"\(For Office Use Only\)",
]

# Patterns for page number lines
PAGE_NUMBER_PATTERNS = [
    r"(?m)^\s*(?:Page\s+)?(?:\[?\d+\]?|\d+\s+of\s+\d+)\s*$",
    r"(?m)^\s*[-—–]\s*\d+\s*[-—–]\s*$",
    r"(?m)^\s*\|\s*Page\s+\d+\s*\|?\s*$",
]


def fix_hyphenated_linebreaks(text: str) -> str:
    """
    Rejoins words split across linebreaks with hyphens.
    E.g. 'distri-\nbution' -> 'distribution', 'alloca-\ntion' -> 'allocation'.
    Preserves negative numbers and hyphenated compounds like 'inter-state'.
    """
    # If lowercase followed by hyphen and newline, then lowercase word continuation
    return re.sub(r"([a-zA-Z]{2,})-\s*\n\s*([a-zA-Z]{2,})", r"\1\2", text)


def remove_page_number_artifacts(text: str) -> str:
    """Removes standalone page numbers and 'Page X of Y' markers."""
    cleaned = text
    for pat in PAGE_NUMBER_PATTERNS:
        cleaned = re.sub(pat, "", cleaned)
    return cleaned


def remove_boilerplate(text: str) -> str:
    """Removes known non-policy boilerplate disclaimers (e.g. download headers)."""
    cleaned = text
    for pat in BOILERPLATE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return cleaned


def remove_ocr_noise_symbols(text: str) -> str:
    """
    Cleans isolated OCR artifact glyphs (e.g. standalone ¬, §, ¢, ~, |, ¬)
    without removing legitimate legal section symbols (§ 4), percentages (%), or quotes.
    """
    # Remove lines containing only punctuation or isolated noise symbols
    cleaned = re.sub(r"(?m)^\s*[\W_]{1,3}\s*$", "", text)
    # Remove non-ASCII control characters except newline and tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    # Fix corrupted ligature / spacing artifacts (e.g., duplicate tabs)
    cleaned = re.sub(r"\t+", " ", cleaned)
    return cleaned


def normalize_whitespace_and_breaks(text: str) -> str:
    """
    Normalizes multiple spaces into a single space and caps consecutive line breaks
    at two (preserving paragraph breaks while collapsing empty lines).
    """
    # Replace sequences of 3 or more newlines with double newline (paragraph break)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    # Replace multiple spaces/tabs with single space within lines
    text = re.sub(r"[^\S\r\n]+", " ", text)
    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_text(text: str) -> str:
    """
    Primary conservative cleaning function.
    Preserves:
      - Policy terminology (water, allocation, entitlement, drought, etc.)
      - Numbers, percentages (e.g., 75%, 10.5 MLD), dates (e.g., 2019, 15/04/2015)
      - Legal references (e.g., Section 16(a), O.A. 361/2018)
      - Meaningful sentences and paragraph layout.
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = remove_boilerplate(text)
    cleaned = fix_hyphenated_linebreaks(cleaned)
    cleaned = remove_page_number_artifacts(cleaned)
    cleaned = remove_ocr_noise_symbols(cleaned)
    cleaned = normalize_whitespace_and_breaks(cleaned)
    return cleaned


def clean_and_save_document(extracted_file: Path, cleaned_dir: Path = CLEANED_DIR) -> Dict[str, Any]:
    """
    Reads an extracted text file, cleans it conservatively, and saves the cleaned text
    in data/cleaned/.
    """
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    with open(extracted_file, "r", encoding="utf-8") as f:
        raw = f.read()

    cleaned = clean_text(raw)
    out_file = cleaned_dir / extracted_file.name

    with open(out_file, "w", encoding="utf-8") as out:
        out.write(cleaned)

    return {
        "document_id": extracted_file.stem,
        "filename": extracted_file.name,
        "raw_chars": len(raw),
        "raw_words": len(raw.split()),
        "cleaned_chars": len(cleaned),
        "cleaned_words": len(cleaned.split()),
        "saved_path": str(out_file),
        "raw_sample": raw[:500],
        "cleaned_sample": cleaned[:500]
    }


def clean_all_extracted_documents(
    extracted_dir: Path = EXTRACTED_DIR, 
    cleaned_dir: Path = CLEANED_DIR
) -> List[Dict[str, Any]]:
    """Cleans all extracted documents and persists them in data/cleaned/."""
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    extracted_files = sorted(list(extracted_dir.glob("*.txt")))
    
    results = []
    for ef in extracted_files:
        res = clean_and_save_document(ef, cleaned_dir=cleaned_dir)
        results.append(res)
    return results
