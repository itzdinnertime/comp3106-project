"""Batch evaluation runner: every question through every configuration, logged for scoring.
"""
import argparse
import csv
import json
import subprocess
import time
from datetime import datetime

from src.config import CONFIG, ROOT
from src.pipeline import CONFIGS, ask


# Loads the evaluation questions from the CSV named in config.yaml.
def load_questions():
    with open(ROOT / CONFIG["paths"]["questions"], encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Returns the current git commit, so each run records exactly which code produced it.
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


# Runs every question through one configuration and writes one JSON line per question.
# Returns a short summary (questions run, average latencies), or the error if the config failed.
def run_config(name, questions, out_dir, generate):
    path = out_dir / f"{name}.jsonl"
    totals = {"retrieval_ms": 0, "generation_ms": 0}
    # Untimed warm-up: the first call loads the embedding model, the reranker, the Chroma
    # collection and the LLM into memory. Without it the first question's latency is inflated
    # by several seconds of loading, which would skew the latency comparison between configs.
    ask(questions[0]["question"], name, generate=generate)
    with path.open("w", encoding="utf-8") as f:
        for n, q in enumerate(questions, 1):
            result = ask(q["question"], name, generate=generate)
            record = {
                "id": q["id"],
                "book": q.get("book", ""),
                "type": q.get("type", ""),
                "in_scope": q["in_scope"].strip().lower() == "true",
                "question": q["question"],
                **{k: result[k] for k in ("config", "chunking", "rerank", "answer", "refused",
                                          "retrieval_ms", "generation_ms")},
                "chunks": result["chunks"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            totals["retrieval_ms"] += result["retrieval_ms"]
            totals["generation_ms"] += result["generation_ms"]
            print(f"  [{n}/{len(questions)}] {q['id']}  "
                  f"{result['retrieval_ms']} ms + {result['generation_ms']} ms", end="\r")
    print()
    return {"questions": len(questions),
            "avg_retrieval_ms": round(totals["retrieval_ms"] / len(questions)),
            "avg_generation_ms": round(totals["generation_ms"] / len(questions))}


def main():
    p = argparse.ArgumentParser(description="Run the evaluation questions through each RAG configuration")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--limit", type=int, help="only the first N questions (for quick checks)")
    p.add_argument("--name", help="results folder name (default: a timestamp)")
    p.add_argument("--no-llm", action="store_true", help="retrieval only: skip answer generation")
    args = p.parse_args()

    questions = load_questions()[:args.limit] if args.limit else load_questions()
    run_name = args.name or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / CONFIG["paths"]["results"] / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    t0 = time.perf_counter()
    for name in args.configs:
        print(f"\n=== {name}: {len(questions)} questions ===")
        try:
            summary[name] = run_config(name, questions, out_dir, generate=not args.no_llm)
        except Exception as e:  # e.g. the semantic collection isn't built yet: skip it, keep going
            summary[name] = {"error": f"{type(e).__name__}: {e}"}
            (out_dir / f"{name}.jsonl").unlink(missing_ok=True)  # don't leave a partial file behind
            print(f"  skipped: {summary[name]['error']}")

    info = {
        "run": run_name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "generation": not args.no_llm,
        "settings": {k: CONFIG[k] for k in ("chunking", "retrieval", "models", "generation")},
        "summary": summary,
        "total_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_dir}")
    for name, s in summary.items():
        print(f"  {name:16} {s}")


if __name__ == "__main__":
    main()
