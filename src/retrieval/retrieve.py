"""Top-k retrieval: find the chunks most similar to a question in a pipeline's Chroma collection."""

from src.embedding.embed import embed
from src.config import CONFIG
from src.vector_store.store import get_client, get_collection


# Returns the k chunks most similar to the question, best first, as
# [{"chunk_id", "text", "source", "page_start", "page_end", "pipeline", "score"}, ...].
# score is cosine similarity (higher is better). chunking is "fixed" or "semantic".
def retrieve(question, chunking="fixed", rerank=False, k=None):
    if rerank:
        raise NotImplementedError("Reranking is not added yet (Day 3)")
    k = k or CONFIG["retrieval"]["k"]

    col = get_collection(get_client(CONFIG["paths"]["chroma"]), chunking)
    q_vec = embed([question], CONFIG["models"]["embedding"])
    res = col.query(query_embeddings=q_vec, n_results=k)

    return [
        {"chunk_id": cid, "text": text, **meta, "score": round(1 - dist, 4)}
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
