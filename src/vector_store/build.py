"""Build a pipeline's vector index: ingest the PDFs, chunk them, embed the chunks, store them in Chroma."""

import argparse
import time

from src.chunking.fixed import chunk_fixed
from src.chunking.semantic import chunk_semantic
from src.embedding.embed import embed
from src.config import CONFIG
from src.ingestion.ingest import ingest_all
from src.vector_store.store import build_collection, get_client


# Chunks every book with the requested pipeline's chunker.
def make_chunks(books, chunking, cfg):
    chunks = []
    for source, pages in books.items():
        if chunking == "fixed":
            chunks += chunk_fixed(pages, source, cfg["fixed_size"], cfg["overlap"])
        elif chunking == "semantic":
            chunks += chunk_semantic(pages, source, cfg, CONFIG["models"]["embedding"])
        else:
            raise ValueError(f"unknown chunking: {chunking}")
    return chunks


# Runs the whole build for one pipeline and returns the number of chunks stored.
def build(chunking="fixed"):
    books = ingest_all()
    chunks = make_chunks(books, chunking, CONFIG["chunking"])
    embeddings = embed([c["text"] for c in chunks], CONFIG["models"]["embedding"])
    client = get_client(CONFIG["paths"]["chroma"])
    build_collection(client, chunking, chunks, embeddings, CONFIG["retrieval"]["distance"])
    return len(chunks)


# Run directly to build (or rebuild) one pipeline's collection.
# Usage (from the project root): python -m src.vector_store.build --chunking fixed
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build the Chroma index for one chunking pipeline")
    p.add_argument("--chunking", choices=["fixed", "semantic"], default="fixed")
    args = p.parse_args()
    t0 = time.perf_counter()
    n = build(args.chunking)
    print(f"Stored {n} {args.chunking} chunks in {time.perf_counter() - t0:.1f}s")
