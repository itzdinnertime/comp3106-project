"""The RAG pipeline: question -> retrieve chunks -> (rerank) -> generate answer.

run_pipeline() is the single entry point. The web server (src/web/server.py) and the
evaluation runner (src/evaluation/run_eval.py) both call it, so the demo and the reported
results use the same code.
"""
import time

from src.config import CONFIG
from src.generation.generate import answer
from src.retrieval.retrieve import retrieve

REFUSAL = "Not covered in the course material."

# The four experimental configurations: name -> (chunking, rerank).
CONFIGS = {
    "baseline": ("fixed", False),
    "fixed_rerank": ("fixed", True),
    "semantic": ("semantic", False),
    "semantic_rerank": ("semantic", True),
}


# Rescores the candidates with the cross-encoder and keeps the top k (src/reranking/rerank.py).
# Imported only when reranking is on, so the cross-encoder is never loaded otherwise.
def rerank(question, chunks, k):
    from src.reranking.rerank import rerank as cross_encoder_rerank
    return cross_encoder_rerank(question, chunks, k)


# Runs one configuration on one question and times each stage.
# With rerank_on, retrieves retrieval.candidates chunks (20) and reranks them down to k.
# generate=False stops after retrieval (answer is None): used for fast retrieval-only runs.
def run_pipeline(question, chunking="fixed", rerank_on=False, k=None, generate=True):
    if chunking not in ("fixed", "semantic"):
        raise ValueError(f"chunking must be 'fixed' or 'semantic', not {chunking!r}")
    k = k or CONFIG["retrieval"]["k"]

    t0 = time.perf_counter()
    n_candidates = max(CONFIG["retrieval"]["candidates"], k) if rerank_on else k
    chunks = retrieve(question, chunking=chunking, k=n_candidates)
    if rerank_on:
        chunks = rerank(question, chunks, k)
    t1 = time.perf_counter()
    text = answer(question, chunks) if generate else None
    t2 = time.perf_counter()

    return {
        "chunking": chunking,
        "rerank": rerank_on,
        "answer": text,
        "refused": REFUSAL.lower() in text.lower() if text is not None else None,
        "chunks": chunks,
        "retrieval_ms": round((t1 - t0) * 1000),
        "generation_ms": round((t2 - t1) * 1000),
    }


# Same as run_pipeline, but takes a configuration name (used by the evaluation runner).
def ask(question, config="baseline", generate=True):
    chunking, rerank_on = CONFIGS[config]
    return {"config": config, **run_pipeline(question, chunking, rerank_on, generate=generate)}
