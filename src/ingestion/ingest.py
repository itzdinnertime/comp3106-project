"""Run extraction and cleanup on every PDF and save the cleaned pages to data/processed/."""

import json
from pathlib import Path

from src.config import CONFIG, ROOT
from src.ingestion.clean import clean_pages
from src.ingestion.extract import extract_pages

PDF_DIR = ROOT / CONFIG["paths"]["pdfs"]
PROCESSED_DIR = ROOT / CONFIG["paths"]["processed"]


# Extracts and cleans every PDF in pdf_dir, writes one <pdf name>.json per book to out_dir,
# and returns {pdf name: [{"page": int, "text": str}, ...]}.
def ingest_all(pdf_dir=PDF_DIR, out_dir=PROCESSED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    books = {}
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf))
        (out_dir / f"{pdf.stem}.json").write_text(
            json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        books[pdf.stem] = pages
    return books


# Loads the cleaned pages saved by ingest_all, as {pdf name: [{"page", "text"}, ...]}.
def load_processed(processed_dir=PROCESSED_DIR):
    return {
        f.stem: json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(Path(processed_dir).glob("*.json"))
    }


# Run directly to (re)build data/processed/ from data/pdfs/.
# Usage (from the project root): python -m src.ingestion.ingest
if __name__ == "__main__":
    for name, pages in ingest_all().items():
        print(f"{name}: {len(pages)} pages -> data/processed/{name}.json")
