"""Extract raw text from each PDF, one entry per page."""

import sys
from pathlib import Path

import pymupdf


# Opens one PDF and returns its raw text page by page,
# as [{"page": 1-based page number, "text": raw page text}, ...].
# Each text block (usually one paragraph) is separated by a blank line.
def extract_pages(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        return [{"page": i + 1, "text": page_text(page)} for i, page in enumerate(doc)]


# Joins a page's text blocks with blank lines, skipping image blocks.
def page_text(page):
    blocks = page.get_text("blocks")
    return "\n\n".join(b[4].strip() for b in blocks if b[6] == 0)


# Run directly to print one raw sample page from each PDF.
# Usage (from the project root): python -m src.ingestion.extract [pdf_dir] [sample_page]
if __name__ == "__main__":
    pdf_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    sample = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    for pdf in sorted(pdf_dir.glob("*.pdf")):
        pages = extract_pages(pdf)
        print(f"===== {pdf.stem}: {len(pages)} pages, showing page {sample} =====")
        print(pages[sample - 1]["text"])
