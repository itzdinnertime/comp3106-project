"""Extract raw text from each PDF, one entry per page."""

import sys
from pathlib import Path

import pymupdf


# Opens one PDF and returns its raw text page by page,
# as [{"page": 1-based page number, "text": raw page text}, ...].
def extract_pages(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        return [{"page": i + 1, "text": page.get_text()} for i, page in enumerate(doc)]


# Run directly to extract every PDF in a folder and print one sample page from each.
# Usage: python src/ingestion/extract.py [pdf_dir] [sample_page]
if __name__ == "__main__":
    pdf_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    sample = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    for pdf in sorted(pdf_dir.glob("*.pdf")):
        pages = extract_pages(pdf)
        print(f"===== {pdf.stem}: {len(pages)} pages, showing page {sample} =====")
        print(pages[sample - 1]["text"])
