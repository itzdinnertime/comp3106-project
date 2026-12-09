"""Web frontend for the RAG bot.
A small HTTP server. Serves the single-page UI in src/web/static/index.html.
"""

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

# Project root, the folder holding index.html, and the settings from config/config.yaml.
ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))

# Set by --mock: use fake retrieval and answers instead of the real pipeline.
MOCK = False


## Return k fake chunks shaped like real retrieval output, for testing the UI.
def mock_retrieve(question, chunking, k):
    return [
        {
            "chunk_id": f"mock-{chunking}-{i}",
            "text": f"Placeholder {chunking} chunk #{i} for: {question}",
            "source": "Biology2e_ch5-7",
            "page_start": 100 + i,
            "page_end": 100 + i,
            "score": round(1 - i * 0.1, 3),
            "pipeline": chunking,
        }
        for i in range(1, k + 1)
    ]


## Summary numbers from the newest scored run (results/<run>/scores/summary.csv), or None.
def latest_scores():
    files = sorted((ROOT / "results").glob("*/scores/summary.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    with files[-1].open(encoding="utf-8") as f:
        return {"run": files[-1].parent.parent.name, "rows": list(csv.DictReader(f))}


## Run one RAG configuration on a question.
## chunking is "fixed" or "semantic"; rerank turns the reranker on or off; k is how many
## chunks the LLM sees. The real work happens in src/pipeline.py (shared with the evaluation
## runner); with --mock this returns fake chunks and a placeholder answer instead.
def run_pipeline(question, chunking, rerank, k):
    if MOCK:
        chunks = mock_retrieve(question, chunking, k)
        return {
            "chunking": chunking, "rerank": rerank,
            "answer": "(mock) This is where the LLM answer would appear, citing [1][2].",
            "refused": False, "chunks": chunks,
            "retrieval_ms": 0, "generation_ms": 0,
        }
    # Imported here so --mock works without Ollama or the pipeline's dependencies.
    from src.pipeline import run_pipeline as real_run_pipeline
    return real_run_pipeline(question, chunking=chunking, rerank_on=rerank, k=k)

## Handles every HTTP request the server receives.
class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, ctype="application/json"):
        """Send a response with the given status code.

        Bytes are sent as-is; any other body is encoded as JSON.
        """
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    ## Serve the HTML page at "/", the settings the page needs at /api/config (default top-k,
    ## LLM name, whether mock mode is on) and the latest evaluation scores at /api/scores.
    ## Anything else is a 404.
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/config":
            self._send(200, {"k": CONFIG["retrieval"]["k"], "mock": MOCK,
                             "llm": CONFIG["models"]["llm"]})
        elif self.path == "/api/scores":
            self._send(200, latest_scores())
        else:
            self._send(404, {"error": "not found"})

    ## Handle POST /api/ask: run the question through each requested pipeline.
    ## Request body: {"question": str, "k": int, "configs": [{"chunking", "rerank"}, ...]}
    ## Response: {"question": str, "results": [one run_pipeline() dict per config]}
    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            question = str(req.get("question", "")).strip()
            if not question:
                return self._send(400, {"error": "question is required"})
            k = int(req.get("k") or CONFIG["retrieval"]["k"])
            configs = req.get("configs") or [{"chunking": "fixed", "rerank": False}]
            results = []
            for c in configs:
                chunking = c.get("chunking", "fixed")
                if chunking not in ("fixed", "semantic"):
                    return self._send(400, {"error": f"bad chunking: {chunking}"})
                results.append(run_pipeline(question, chunking, bool(c.get("rerank")), k))
            self._send(200, {"question": question, "results": results})
        except Exception as e:  # surface errors in the UI instead of a dropped connection
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    ## Print one line per request, prefixed with [web].
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}")


## Parse command-line options (--host, --port, --mock) and run the server until Ctrl+C.
def main():
    global MOCK
    p = argparse.ArgumentParser(description="RAG bot web frontend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mock", action="store_true", help="use fake retrieval and answers")
    args = p.parse_args()
    MOCK = args.mock
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving on http://{args.host}:{args.port}{'  (mock mode)' if MOCK else ''}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
