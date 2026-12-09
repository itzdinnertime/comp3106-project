# Improving RAG for Educational Question Answering

Compares a fixed-size chunking RAG pipeline with semantic chunking plus reranking for answering questions from course textbooks (OpenStax Biology 2e ch. 5–7 and University Physics Vol. 3 ch. 6–7).

## Setup (once)

In PowerShell, from the project folder:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
ollama pull gemma4:e4b
ollama pull gemma4:12b
python -m src.vector_store.build --chunking fixed
python -m src.vector_store.build --chunking semantic
```

This needs [Ollama](https://ollama.com) installed. The last two lines turn the PDFs into the search indexes; rerun them after changing any `chunking` setting in `config/config.yaml`.

If Windows blocks a program from running, use `python -m pip ...` instead of `pip ...`, and if it blocks the `kernels` package, run `python -m pip uninstall -y kernels`.

## Run the web app

```
python -m src.web.server
```

Open http://localhost:8000. Ask a question (or click an example) and pick which pipelines to compare. Each answer shows its retrieved chunks, pages and timings, and the page also shows the latest evaluation scores.

## Reproduce the results

```
python -m src.evaluation.run_eval --name final
python -m src.evaluation.score --run final
```

The first runs all 45 questions through the 4 pipelines; the second scores them (metric definitions in `docs/metrics.md`). Scores are saved in `results/final/scores/` (`report.md` has every table) and appear on the web page.

## How it works

```
question → retrieve (Chroma) → [rerank] → generate (Ollama) → answer
```

- **Chunking:** fixed chunks are 180-word windows with 40 words of overlap. Semantic chunks are split where the topic changes (a drop in similarity between neighbouring sentences), kept between 60 and 180 words.
- **Retrieval:** the 5 chunks most similar to the question.
- **Reranking:** retrieves 20 chunks, rescores each against the question with a cross-encoder, and keeps the best 5.
- **Generation:** the LLM answers only from those chunks, cites them like [1], and replies "Not covered in the course material." when they don't contain the answer.

All settings are in `config/config.yaml`. The code is in `src/`: `ingestion`, `chunking`, `vector_store`, `retrieval`, `reranking`, `generation`, `pipeline.py` (connects them), `evaluation` and `web`.
