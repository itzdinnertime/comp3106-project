"""Web frontend for the RAG bot.
A small HTTP server. Serves the single-page UI in src/web/static/index.html.
"""

import argparse
import csv
import json
import subprocess
import sys
import threading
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


## Background job for the "Run evaluation" and "Score" buttons. Only one runs at a time.
## The page polls /api/job to show the current step and the job's latest output line.
JOB = {"running": False, "step": "", "last_line": "", "error": None}
JOBS = {
    "evaluate": [("Answering all questions", ["src.evaluation.run_eval", "--name", "final"]),
                 ("Scoring", ["src.evaluation.score", "--run", "final"])],
    "score": [("Scoring", ["src.evaluation.score", "--run", "final"])],
}


## Runs each step as `python -m <module> ...` and records its progress. Stops at the first failure.
def run_job(steps):
    for label, args in steps:
        JOB["step"] = label
        proc = subprocess.Popen([sys.executable, "-u", "-m", *args], cwd=ROOT, text=True, encoding="utf-8",
                                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            if line.strip():
                JOB["last_line"] = line.strip()
        if proc.wait() != 0:
            JOB["error"] = f"{label} failed: {JOB['last_line']}"
            break
    JOB["running"] = False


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
    ## LLM name, whether mock mode is on), the latest evaluation scores at /api/scores and the
    ## background job's progress at /api/job.
    ## Anything else is a 404.
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/config":
            self._send(200, {"k": CONFIG["retrieval"]["k"], "mock": MOCK,
                             "llm": CONFIG["models"]["llm"]})
        elif self.path == "/api/scores":
            self._send(200, latest_scores())
        elif self.path == "/api/job":
            self._send(200, JOB)
        else:
            self._send(404, {"error": "not found"})

    ## Handle POST /api/job ({"action": "evaluate" or "score"}): start a background job.
    ## Handle POST /api/ask: run the question through each requested pipeline.
    ## Request body: {"question": str, "k": int, "configs": [{"chunking", "rerank"}, ...]}
    ## Response: {"question": str, "results": [one run_pipeline() dict per config]}
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/job":
            if JOB["running"]:
                return self._send(409, {"error": "a job is already running"})
            if req.get("action") not in JOBS:
                return self._send(400, {"error": "action must be 'evaluate' or 'score'"})
            JOB.update(running=True, step="Starting", last_line="", error=None)
            threading.Thread(target=run_job, args=(JOBS[req["action"]],), daemon=True).start()
            return self._send(200, JOB)
        if self.path != "/api/ask":
            return self._send(404, {"error": "not found"})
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
    server.serve_forever()


if __name__ == "__main__":
    main()
