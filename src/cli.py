"""Command line: ask one question, or run the first N dataset questions end to end."""

import argparse
import csv
import time

from src.config import CONFIG, ROOT
from src.retrieval.retrieve import retrieve


# Loads the evaluation questions from the CSV named in config.yaml.
def load_questions():
    with open(ROOT / CONFIG["paths"]["questions"], encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Runs one question through retrieval (and generation unless no_llm), prints the result,
# and returns True if a retrieved chunk covers the question's expected page (None if it has none).
def run(question, chunking, k, no_llm, expected=None):
    t0 = time.perf_counter()
    chunks = retrieve(question, chunking=chunking, k=k)
    t1 = time.perf_counter()

    print(f"\nQ: {question}")
    hit = None
    if expected:
        src, page = expected
        hit = any(c["source"] == src and c["page_start"] <= page <= c["page_end"] for c in chunks)
        print(f"   expected: {src} p.{page} -> {'HIT' if hit else 'MISS'}")
    for i, c in enumerate(chunks, 1):
        print(f"   [{i}] {c['score']:.3f}  {c['source']} p.{c['page_start']}-{c['page_end']}  "
              f"{c['text'][:90]}...")
    print(f"   retrieval: {(t1 - t0) * 1000:.0f} ms")

    if not no_llm:
        from src.generation.generate import answer  # imported here so --no-llm works without Ollama
        text = answer(question, chunks)
        print(f"A: {text}\n   generation: {(time.perf_counter() - t1) * 1000:.0f} ms")
    return hit


# Parses options and runs either a single question or the first N dataset questions.
# Usage (from the project root):
#   python -m src.cli "What does the sodium-potassium pump do?"
#   python -m src.cli --questions 5 [--no-llm] [--chunking fixed] [--k 5]
def main():
    p = argparse.ArgumentParser(description="Ask the RAG bot a question")
    p.add_argument("question", nargs="?", help="a question to ask")
    p.add_argument("--questions", type=int, help="run the first N questions from the dataset")
    p.add_argument("--chunking", choices=["fixed", "semantic"], default="fixed")
    p.add_argument("--k", type=int, default=CONFIG["retrieval"]["k"])
    p.add_argument("--no-llm", action="store_true", help="show retrieval only, skip the LLM")
    args = p.parse_args()

    if args.question:
        run(args.question, args.chunking, args.k, args.no_llm)
    elif args.questions:
        hits = []
        for q in load_questions()[:args.questions]:
            expected = (q["source_doc"], int(q["source_page"])) if q["source_page"] else None
            hits.append(run(q["question"], args.chunking, args.k, args.no_llm, expected))
        scored = [h for h in hits if h is not None]
        print(f"\nExpected page retrieved for {sum(scored)}/{len(scored)} questions")
    else:
        p.error("give a question or --questions N")


# Run directly to use the command line (see main above for usage).
if __name__ == "__main__":
    main()
