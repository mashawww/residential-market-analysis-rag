"""general utility functions for the project"""

import sys
import csv
from pathlib import Path

# ---------------------------------------------------------
# 1. Path Checking
# ---------------------------------------------------------

def find_and_verify_project() -> Path:
    """Locates the project root and validates required directories."""
    root = Path.cwd()
    while not (root / "src" / "pdf_rag.py").is_file() and root != root.parent:
        root = root.parent

    src_dir = root / "src"
    data_dir = root / "data"

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing 'src' folder at {src_dir}")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing 'data' folder at {data_dir}")

    print("✅ src folder available")
    print("✅ data folder available")

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    return root

# Run the check immediately when this module is imported
PROJECT_ROOT = find_and_verify_project()

# ---------------------------------------------------------
# 2. Constants (Paths)
# ---------------------------------------------------------

PDF_DIR = PROJECT_ROOT / "data" / "raw" / "pdfs reports"
LEDGER_PATH = PROJECT_ROOT / "data" / "source_ledger.csv"


# ---------------------------------------------------------
# 3. PDF Validation & Processing Function
# ---------------------------------------------------------

def validate_and_process_pdfs():
    """
    Validates that PDFs match the ledger, then extracts pages and chunks them.
    Note: Requires `extract_pdf_pages`, `make_chunks`, and `DEFAULT_MODEL` 
    to be imported from their respective modules.
    """
    # --- Imports required for processing ---
    # (Imported here to avoid circular imports if those modules import utils)

    # --- 1. Read Ledger ---
    if not LEDGER_PATH.is_file():
        raise FileNotFoundError(f"Ledger not found at {LEDGER_PATH}")
        
    with LEDGER_PATH.open(encoding="utf-8-sig", newline="") as file:
        ledger_titles = {row["Title"].strip().casefold() for row in csv.DictReader(file)}

    # --- 2. Find PDFs ---
    if not PDF_DIR.is_dir():
        raise FileNotFoundError(f"PDF directory not found at {PDF_DIR}")

    return None