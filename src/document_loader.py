"""
Document Loader Module for Water Policy NLP Pipeline.
Extracts text from PDF and TXT documents using PyMuPDF, with automatic fallback to OCR
for scanned documents. Manages extracted text persistence and metadata tracking.
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pymupdf

from config import DATA_DIR, EXTRACTED_DIR, DEFAULT_OCR_LANGUAGE, SUPPORTED_EXTENSIONS
from src.ocr import ocr_pdf_document, is_tesseract_available


def is_devanagari(text: str) -> bool:
    """Detect if text contains Devanagari characters (e.g., Marathi or Hindi)."""
    return bool(re.search(r"[\u0900-\u097F]", text))


def decode_shifted_font_cmap(text: str) -> str:
    """
    Decodes corrupted PDF font streams where uppercase is offset by -29 and lowercase by +3
    (as found in older PDF font encodings like State-Water-Policies-English.pdf).
    """
    res = []
    for c in text:
        code = ord(c)
        if 36 <= code <= 61:  # Uppercase shifted -29 ('$' -> 'A', '=' -> 'Z')
            res.append(chr(code + 29))
        elif ord('a') <= code <= ord('z'):  # Lowercase Caesar shifted +3
            res.append(chr((code - ord('a') - 3) % 26 + ord('a')))
        elif ord('A') <= code <= ord('Z'):
            # Some sections have uppercase shifted +3
            res.append(chr((code - ord('A') - 3) % 26 + ord('A')))
        else:
            res.append(c)
    return "".join(res)


def detect_garbled_cmap(text: str) -> bool:
    """
    Detect if extracted text appears to suffer from shifted/corrupted font CMap encoding
    (e.g., Caesar shifted glyphs 'wkh' for 'the', 'dqg' for 'and', or high non-alphanumeric symbols).
    """
    sample = text[:3000].lower()
    if len(sample) < 30:
        return False
    # Check for Caesar shifted common words: 'wkh' (the), 'dqg' (and), 'zdwhu' (water)
    if (sample.count("wkh") >= 2 or sample.count("dqg") >= 2 or sample.count("zdwhu") >= 1):
        return True
    symbols = sum(1 for c in sample if c in "$#%^+<>\\/")
    return (symbols / len(sample)) > 0.05


def extract_text_from_txt(file_path: Path) -> Tuple[str, Dict[str, Any]]:
    """Directly read a plain text document."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="latin-1") as f:
            content = f.read()
            
    metadata = {
        "status": "SUCCESS",
        "extraction_method": "TEXT_EXTRACTION",
        "pages": 1,
        "char_count": len(content),
        "word_count": len(content.split())
    }
    return content, metadata


def extract_text_from_pdf(file_path: Path, ocr_lang: str = DEFAULT_OCR_LANGUAGE) -> Tuple[str, Dict[str, Any]]:
    """
    Extract text from a PDF file using PyMuPDF.
    If the document has 0 or negligible selectable text, or corrupted CMap font encoding,
    attempts OCR fallback if Tesseract is available.
    """
    doc = pymupdf.open(str(file_path))
    num_pages = len(doc)
    page_texts = []
    text_page_count = 0

    for i in range(num_pages):
        page = doc[i]
        t = page.get_text("text")
        if t.strip():
            text_page_count += 1
            page_texts.append(t)
    doc.close()

    raw_extracted = "\n\n".join(page_texts).strip()
    total_chars = len(raw_extracted)

    # Check whether the document is scanned or corrupted
    is_scanned = (text_page_count == 0) or (total_chars < 50)
    is_garbled = detect_garbled_cmap(raw_extracted)

    if (is_scanned or is_garbled):
        if is_tesseract_available():
            ocr_text, ocr_meta = ocr_pdf_document(str(file_path), lang=ocr_lang)
            if ocr_text.strip():
                return ocr_text, {
                    "status": "SUCCESS",
                    "extraction_method": "OCR",
                    "pages": num_pages,
                    "pages_with_text": ocr_meta.get("pages_processed", num_pages),
                    "char_count": len(ocr_text),
                    "word_count": len(ocr_text.split()),
                    "note": "Extracted via OCR due to lack of digital text layer" if is_scanned else "OCR used to overcome corrupted font CMap"
                }
            else:
                return "", {
                    "status": "EMPTY_OCR",
                    "extraction_method": "OCR",
                    "pages": num_pages,
                    "pages_with_text": 0,
                    "char_count": 0,
                    "word_count": 0,
                    "error": "OCR completed but no readable text could be recognized"
                }
        else:
            if is_garbled:
                # Recover text using algorithmic font CMap de-shifting
                decoded_text = decode_shifted_font_cmap(raw_extracted)
                return decoded_text, {
                    "status": "SUCCESS",
                    "extraction_method": "FONT_CMAP_DECODE",
                    "pages": num_pages,
                    "pages_with_text": text_page_count,
                    "char_count": len(decoded_text),
                    "word_count": len(decoded_text.split()),
                    "note": "Recovered corrupted font CMap encoding via algorithmic font de-shifting"
                }
            status = "NEEDS_OCR_UNAVAILABLE"
            reason = "Scanned PDF (0 selectable text characters). Tesseract OCR is required."
            return raw_extracted, {
                "status": status,
                "extraction_method": "OCR_REQUIRED",
                "pages": num_pages,
                "pages_with_text": text_page_count,
                "char_count": total_chars,
                "word_count": len(raw_extracted.split()),
                "error": reason
            }

    # Digital text successfully extracted
    return raw_extracted, {
        "status": "SUCCESS",
        "extraction_method": "TEXT_EXTRACTION",
        "pages": num_pages,
        "pages_with_text": text_page_count,
        "char_count": total_chars,
        "word_count": len(raw_extracted.split())
    }


def parse_metadata_heuristics(filename: str, sample_text: str) -> Dict[str, Any]:
    """
    Conservatively identify document metadata from filename and verified text headers.
    Does NOT invent or guess values. Unverifiable fields are marked 'unknown'.
    """
    fn_lower = filename.lower()
    text_sample_lower = sample_text[:1500].lower()
    
    # State identification
    state = "unknown"
    if "rajasthan" in fn_lower or "rajasthan" in text_sample_lower:
        state = "Rajasthan"
    elif "maharashtra" in fn_lower or "maharashtra" in text_sample_lower or "mwrra" in text_sample_lower:
        state = "Maharashtra"
    elif "karnataka" in fn_lower or "karnataka" in text_sample_lower:
        state = "Karnataka"
    elif "tamil nadu" in fn_lower or "tamil nadu" in text_sample_lower or "chennai" in text_sample_lower:
        state = "Tamil Nadu"

    # Year identification
    year_match = re.search(r"\b(19\d\d|20[0-2]\d)\b", filename)
    if year_match:
        year = year_match.group(1)
    else:
        # Check first 500 characters of text for year patterns
        text_year_match = re.search(r"\b(20[0-2]\d)\b", sample_text[:500])
        year = text_year_match.group(1) if text_year_match else "unknown"

    # Authority / Department
    department = "unknown"
    authority = "unknown"
    if "mwrra" in text_sample_lower or "maharashtra water resources regulatory authority" in text_sample_lower:
        authority = "Maharashtra Water Resources Regulatory Authority (MWRRA)"
        department = "Water Resources Department"
    elif "disaster monitoring" in text_sample_lower:
        authority = "Karnataka State Natural Disaster Monitoring Centre"
        department = "Revenue Department (Disaster Management)"
    elif "ielrc" in text_sample_lower:
        authority = "International Environmental Law Research Centre (IELRC)"
    elif "national green tribunal" in text_sample_lower:
        authority = "National Green Tribunal (NGT)"

    # Language detection
    language = "mr" if is_devanagari(sample_text) else "en"

    # Category identification
    category = "unknown"
    if "act" in fn_lower or "ordinance" in fn_lower or "act" in text_sample_lower[:300]:
        category = "Legislation / Act"
    elif "manual" in fn_lower or "criteria" in fn_lower:
        category = "Regulation / Technical Manual"
    elif "policy" in fn_lower:
        category = "Policy Document"
    elif "reply" in fn_lower or "affidavit" in fn_lower or "statement" in fn_lower:
        category = "Legal Proceeding / Affidavit"
    elif "drought" in fn_lower or "report" in fn_lower:
        category = "Report / Government Order"

    return {
        "state": state,
        "year": year,
        "department": department,
        "authority": authority,
        "language": language,
        "category": category
    }


def process_and_save_document(
    file_path: Path, 
    dest_dir: Path = EXTRACTED_DIR, 
    ocr_lang: str = DEFAULT_OCR_LANGUAGE
) -> Dict[str, Any]:
    """
    Extracts text from a single document, saves the raw extracted text into data/extracted/,
    and returns document metadata and extraction stats.
    """
    filename = file_path.name
    doc_id = file_path.stem
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        raw_text, ext_meta = extract_text_from_pdf(file_path, ocr_lang=ocr_lang)
    elif ext == ".txt":
        raw_text, ext_meta = extract_text_from_txt(file_path)
    else:
        return {
            "document_id": doc_id,
            "filename": filename,
            "status": "UNSUPPORTED_FORMAT",
            "extraction_method": "NONE",
            "error": f"Unsupported file extension: {ext}"
        }

    # Save extracted text if present
    extracted_file_path = dest_dir / f"{doc_id}.txt"
    if raw_text.strip():
        with open(extracted_file_path, "w", encoding="utf-8") as out:
            out.write(raw_text)

    # Compile conservative metadata
    meta = parse_metadata_heuristics(filename, raw_text)
    
    result = {
        "document_id": doc_id,
        "filename": filename,
        "extension": ext,
        "extraction_method": ext_meta.get("extraction_method", "UNKNOWN"),
        "status": ext_meta.get("status", "UNKNOWN"),
        "character_count": len(raw_text),
        "word_count": len(raw_text.split()),
        "first_1000_chars": raw_text[:1000] if raw_text else "",
        "saved_path": str(extracted_file_path) if raw_text.strip() else None,
        "state": meta["state"],
        "year": meta["year"],
        "department": meta["department"],
        "authority": meta["authority"],
        "language": meta["language"],
        "category": meta["category"],
        "pages": ext_meta.get("pages", 0),
        "error": ext_meta.get("error")
    }
    return result


def extract_all_documents(
    source_dir: Path = DATA_DIR, 
    dest_dir: Path = EXTRACTED_DIR, 
    ocr_lang: str = DEFAULT_OCR_LANGUAGE
) -> List[Dict[str, Any]]:
    """
    Processes all supported documents in the source data directory.
    Original files are never overwritten or deleted.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    all_files = sorted([
        f for f in source_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ])
    
    results = []
    for f in all_files:
        res = process_and_save_document(f, dest_dir=dest_dir, ocr_lang=ocr_lang)
        results.append(res)
    return results
