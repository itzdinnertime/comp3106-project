"""Clean extracted page text: drop headers/footers and page numbers, rejoin broken lines."""

import re
import sys
from pathlib import Path

from src.ingestion.extract import extract_pages

# Lines that make up the footer on every page:
#   "150", "Access for free at openstax.org",
#   "5 • Structure and Function of Plasma Membranes", "5.1 • Components and Structure",
#   "7 • Review Questions     213", "214     7 • Critical Thinking Questions"
FOOTER_LINE = re.compile(
    r"^(\d+"
    r"|Access for free at openstax\.org"
    r"|(\d+\s+)?\d+(\.\d+)? • .+?(\s+\d+)?"
    r")$"
)

# Equation numbers like "6.1" left on their own when the equation itself did not extract.
EQUATION_NUMBER = re.compile(r"^\d+\.\d+$")

# Lines that start a new list item and must not be joined to the line before:
#   "• Explain ...", "2. The protein ...", "16 . The effect ..."
LIST_ITEM = re.compile(r"^(•|\d+\s?\.\s)")


# Returns True if every line of the block is footer text or a stray equation number.
def is_noise(block):
    lines = [l.strip() for l in block.split("\n") if l.strip()]
    return all(FOOTER_LINE.match(l) or EQUATION_NUMBER.match(l) for l in lines)


# Rejoins the lines of one block into flowing text, keeping list items on their own lines.
def join_lines(block):
    out = []
    for line in block.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if not out or LIST_ITEM.match(line):
            out.append(line)
        elif out[-1].endswith("-"):
            out[-1] += line          # "co-" + "transport" -> "co-transport"
        else:
            out[-1] += " " + line
    return "\n".join(out)


# Cleans one page of raw text: drops footer blocks and rejoins the rest.
def clean_page(text):
    blocks = [b for b in text.split("\n\n") if b.strip() and not is_noise(b)]
    return "\n\n".join(join_lines(b) for b in blocks)


# Cleans every page from extract_pages, keeping the same page numbers.
def clean_pages(pages):
    return [{"page": p["page"], "text": clean_page(p["text"])} for p in pages]


# Run directly to print one cleaned sample page from each PDF.
# Usage (from the project root): python -m src.ingestion.clean [pdf_dir] [sample_page]
if __name__ == "__main__":
    pdf_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    sample = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    for pdf in sorted(pdf_dir.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf))
        print(f"===== {pdf.stem}: page {sample} (cleaned) =====")
        print(pages[sample - 1]["text"])
