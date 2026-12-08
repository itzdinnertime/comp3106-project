# Improving RAG for Educational Question Answering

Compares a fixed-size chunking RAG pipeline with semantic chunking plus reranking for answering questions from course textbooks (OpenStax Biology 2e ch. 5–7 and University Physics Vol. 3 ch. 6–7).

## Setup

From the project root, in PowerShell:

1. Create and activate a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install the Python packages:
   ```
   python -m pip install -r requirements.txt
   ```
3. Install [Ollama](https://ollama.com) (`irm https://ollama.com/install.ps1 | iex`), then pull the answering model and the judge model named in `config/config.yaml`:
   ```
   ollama pull gemma4:e4b
   ollama pull gemma4:12b
   ```

The embedding model and the reranker (about 90 MB each) download from Hugging Face the first time they are used and are cached after that. To stay fully offline afterwards: `$env:HF_HUB_OFFLINE = "1"`.

**Windows Smart App Control:** if Windows blocks `pip.exe`, `uvicorn.exe` or similar launchers, run them through Python instead (`python -m pip ...`). If it blocks a DLL from the optional `kernels` package when importing `sentence_transformers`, uninstall it: `python -m pip uninstall -y kernels`.

## Building the indexes

Each chunking pipeline has its own Chroma collection in `data/chroma/`. Build both, and rebuild after changing any `chunking` setting in `config/config.yaml`:

```
python -m src.vector_store.build --chunking fixed
python -m src.vector_store.build --chunking semantic
```

## Web app

```
python -m src.web.server          # real pipeline (needs Ollama running)
python -m src.web.server --mock   # fake chunks and answers, for working on the UI
```

Then open http://localhost:8000. Ask a question (or click an example), tick the pipelines to compare, and each one's answer appears in its own card with its retrieved chunks, pages, scores and latency. Refused answers are marked "Not in the documents". Use `--host` and `--port` to change the address.

## Evaluation runs

`src/evaluation/run_eval.py` sends every question in `data/eval/questions.csv` through each configuration (`baseline`, `fixed_rerank`, `semantic`, `semantic_rerank`):

```
python -m src.evaluation.run_eval                              # all configs, all questions
python -m src.evaluation.run_eval --configs baseline --limit 5 # quick check
python -m src.evaluation.run_eval --no-llm                     # retrieval only (no Ollama needed)
python -m src.evaluation.run_eval --name final                 # save to results/final/
```

Each run writes `results/<name>/<config>.jsonl` (one line per question: answer, refusal, retrieved chunks with pages and scores, latency) and `run_info.json` (settings, models, git commit, average latency). Each configuration gets one untimed warm-up call first, so model loading doesn't inflate the latencies. A configuration whose collection isn't built yet is skipped and noted in `run_info.json`. Only `results/final/` is tracked in git.

## How the pipeline works

`run_pipeline()` in `src/pipeline.py` is the single path from question to answer; the web app and the evaluation runner both call it, so the demo and the reported results come from identical code.

```
question → retrieve (Chroma) → [rerank] → generate (Ollama) → answer + chunks + timings
```

- **Ingestion** (`src/ingestion/`): extracts each PDF page with PyMuPDF and removes headers, footers, page numbers and broken lines. Cleaned pages are saved to `data/processed/`.
- **Fixed chunking** (`src/chunking/fixed.py`): windows of `fixed_size` words overlapping by `overlap` words.
- **Semantic chunking** (`src/chunking/semantic.py`): splits the text into sentences, embeds each sentence with `semantic_window` neighbours on each side, and starts a new chunk where the similarity between consecutive sentence windows is in the lowest `semantic_breakpoint_percentile` percent (a topic shift). Chunks are never cut below `semantic_min_size` words and never exceed `semantic_max_size` words, so every chunk fits the embedding model's 256-token limit.
- **Retrieval** (`src/retrieval/retrieve.py`): `retrieve(question, chunking, k)` embeds the question and returns the `k` most similar chunks from that pipeline's collection. Each chunk has `chunk_id`, `text`, `source` (PDF name without `.pdf`), `page_start`, `page_end`, `pipeline` and `score` (cosine similarity).
- **Reranking** (`src/reranking/rerank.py`): with `rerank` on, the pipeline retrieves `retrieval.candidates` chunks (20), rescores each (question, chunk) pair with the cross-encoder, and keeps the top `k`. Reranked chunks also carry `rerank_score` and `retrieval_rank` (their position before reranking).
- **Generation** (`src/generation/`): the LLM answers only from the numbered chunks, cites them like [1], and replies "Not covered in the course material." when they don't contain the answer.
