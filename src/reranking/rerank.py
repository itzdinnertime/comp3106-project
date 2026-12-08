"""Reranking: rescore retrieved chunks with a cross-encoder and keep the best k.

The retriever's bi-encoder embeds the question and each chunk separately, which is fast
but coarse. A cross-encoder reads the question and a chunk together, so it judges relevance
more precisely. It is too slow to run on every chunk in the collection, so the pipeline
retrieves a wider candidate set (retrieval.candidates in config.yaml) and reranks only those.
"""
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.config import CONFIG


# Loads the cross-encoder once and reuses it on later calls.
@lru_cache(maxsize=None)
def get_model(name):
    return CrossEncoder(name)


# Scores every (question, chunk) pair, sorts by that score (best first) and keeps the top k.
# Each returned chunk keeps its retrieval "score" and gains a "rerank_score" (higher is better),
# so the report can show how far reranking moved each chunk.
def rerank(question, chunks, k):
    if not chunks:
        return []
    model = get_model(CONFIG["models"]["reranker"])
    scores = model.predict([(question, c["text"]) for c in chunks])
    ranked = sorted(
        ({**c, "retrieval_rank": i + 1, "rerank_score": round(float(s), 4)}
         for i, (c, s) in enumerate(zip(chunks, scores))),
        key=lambda c: c["rerank_score"],
        reverse=True,
    )
    return ranked[:k]
