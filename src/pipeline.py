"""The RAG pipeline: question -> retrieve chunks -> generate answer."""
import csv

from src.generation.generate import CONFIG, ROOT, answer


def retrieve(question, k=5):
    q_words = set(question.lower().split())
    chunks = []
    with open(ROOT / CONFIG["paths"]["questions"], encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["supporting_passage"]:
                continue
            overlap = len(q_words & set(row["supporting_passage"].lower().split()))
            if overlap > 0:
                chunks.append({
                    "chunk_id": row["id"],
                    "text": row["supporting_passage"],
                    "source": row["source_doc"],
                    "page_start": row["source_page"],
                    "page_end": row["source_page"],
                    "pipeline": "fixed",
                    "score": overlap,
                })
    chunks.sort(key=lambda c: c["score"], reverse=True)
    return chunks[:k]


def ask(question, config="baseline"):
    chunks = retrieve(question, k=CONFIG["retrieval"]["k"])
    text = answer(question, chunks)
    return {
        "answer": text,
        "refused": "Not covered in the course material." in text.lower(),
        "config": config,
        "chunks": chunks,
    }
