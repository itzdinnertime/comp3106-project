# Improving RAG for Educational Question Answering

Compares a fixed-size chunking RAG pipeline with semantic chunking plus reranking for answering questions from course textbooks.

## Setup

1. Create a virtual environment: `python -m venv .venv`
2. Activate it: `.venv\Scripts\activate`
3. Install dependencies: `pip install -r requirements.txt`
4. TODO: local LLM setup

## Web frontend

A minimal web UI to ask a question and compare pipelines side by side (fixed/semantic chunking, with or without reranking).

From the project root:

- `python -m src.web.server --mock` : fake chunks and answers, for working on the UI before retrieval exists
- `python -m src.web.server` : real pipeline (needs Ollama running and the retrieval module)

Then open http://localhost:8000. Use `--host` and `--port` to change the address.

The server calls `src.retrieval.retrieve.retrieve(question, chunking, rerank, k)` (`chunking` is `"fixed"` or `"semantic"`). It should return a list of chunk dicts with `chunk_id`, `text`, `source`, `page_start`, and optionally `score`. Answers come from `src.generation.generate.answer`.
