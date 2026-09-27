"""
Configuration module for Water Policy NLP Pipeline.
All paths and model parameters are configurable here.
"""

from pathlib import Path
import os
import shutil

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXTRACTED_DIR = DATA_DIR / "extracted"
CLEANED_DIR = DATA_DIR / "cleaned"
RECOMMENDATIONS_DIR = DATA_DIR / "recommendations"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SRC_DIR = BASE_DIR / "src"

# Ensure runtime directories exist
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
CLEANED_DIR.mkdir(parents=True, exist_ok=True)
RECOMMENDATIONS_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

# Tesseract OCR Configuration
TESSERACT_COMMON_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
]

def find_tesseract_binary() -> str:
    """Auto-detect Tesseract executable or return 'tesseract' for PATH lookup."""
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd
    for p in TESSERACT_COMMON_PATHS:
        if os.path.isfile(p):
            return p
    return "tesseract"

TESSERACT_CMD = find_tesseract_binary()
DEFAULT_OCR_LANGUAGE = "eng"
OCR_DPI = 300

# Critical Water-Policy terms that MUST be preserved during cleaning and NLP preprocessing
PRESERVED_WATER_TERMS = [
    "water", "allocation", "entitlement", "distribution", "domestic",
    "industrial", "irrigation", "drought", "shortage", "restriction",
    "supply", "reservoir", "regulation", "penalty", "water resources",
    "water supply", "basin", "river", "scarcity", "tariff", "groundwater",
    "surface water", "weir", "dam", "canal", "kharif", "rabi"
]

# LDA Topic Modeling Settings
LDA_TOPIC_RANGE = [3, 4, 5, 6, 7, 8]
LDA_RANDOM_STATE = 42
LDA_PASSES = 15
LDA_ITERATIONS = 400
LDA_NO_BELOW = 1  # Minimum document frequency for small test corpora
LDA_NO_ABOVE = 0.95  # Maximum document frequency ratio

# Sentence Transformer & Chunking Settings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30
TOP_K_SEARCH_RESULTS = 5

# Supported Document Extensions
SUPPORTED_EXTENSIONS = [".pdf", ".txt"]
