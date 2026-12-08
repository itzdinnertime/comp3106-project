"""Fixed-size chunking: split a book into windows of N words that overlap by M words."""


# Splits one book's cleaned pages into fixed-size word chunks.
# Chunks can cross page boundaries; page_start/page_end record which pages a chunk covers.
# Returns [{"chunk_id", "text", "source", "page_start", "page_end", "pipeline"}, ...].
def chunk_fixed(pages, source, size=180, overlap=40):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    # Every word in the book, paired with the page it came from.
    words, word_pages = [], []
    for p in pages:
        for w in p["text"].split():
            words.append(w)
            word_pages.append(p["page"])

    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        end = min(start + size, len(words))
        chunks.append({
            "chunk_id": f"fixed-{source}-{len(chunks):05d}",
            "text": " ".join(words[start:end]),
            "source": source,
            "page_start": word_pages[start],
            "page_end": word_pages[end - 1],
            "pipeline": "fixed",
        })
        if end == len(words):
            break
    return chunks
