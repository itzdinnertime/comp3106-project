"""Score an evaluation run. Metric definitions: docs/metrics.md.
"""
import argparse
import csv
import json
import random
import re

import numpy as np

from src.config import CONFIG, ROOT

PIPELINES = ["baseline", "fixed_rerank", "semantic", "semantic_rerank"]
THRESHOLD = CONFIG["evaluation"]["match_threshold"]
SEED = CONFIG["generation"]["seed"]
STOPWORDS = set("""a an the of and or to in on at for by with from as is are was were be been being it its this
that these those which who whom what when where why how not no but if then than so such into over under about
can may might will would should could do does did have has had their there they them we you your our i he she
his her""".split())


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 3) if values else None



def content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


# Share of the supporting passage's content words found in a chunk (0 to 1).
def coverage(passage, chunk_text):
    words = content_words(passage)
    return len(words & content_words(chunk_text)) / len(words) if words else 0.0


# A chunk is relevant if it holds >= THRESHOLD of the supporting passage's content words.
def retrieval_scores(chunks, passage):
    covs = [coverage(passage, c["text"]) for c in chunks]
    first = next((i + 1 for i, c in enumerate(covs) if c >= THRESHOLD), None)
    scores = {f"recall@{k}": float(first is not None and first <= k) for k in (1, 3, 5)}
    scores["mrr"] = 1 / first if first else 0.0
    scores["coverage"] = max(covs, default=0.0)
    return scores



JUDGE_PROMPT = """Grade the SYSTEM ANSWER. Reply with JSON only:
{{"correctness": <1-5>, "faithfulness": <1-5>}}

correctness: agreement with the REFERENCE ANSWER. 5 fully correct, 4 missing a minor detail,
3 partially correct, 2 mostly incorrect, 1 incorrect.
faithfulness: are all claims supported by the CONTEXT? 5 all supported, 4 one tiny unsupported
detail, 3 some unsupported claims, 2 mostly unsupported, 1 contradicts or ignores the context.

QUESTION: {question}
REFERENCE ANSWER: {reference}
CONTEXT:
{context}
SYSTEM ANSWER: {answer}"""


# Reads a 1-5 score from the judge's reply (None if missing or unreadable).
def read_score(reply, key):
    match = re.search(rf'"{key}"\s*:\s*"?(\d)', reply)
    return min(5, max(1, int(match.group(1)))) if match else None


# Scores answers with the judge model and caches each verdict in judgements.jsonl.
class Judge:
    def __init__(self, cache_path):
        from src.generation.llm import OllamaLLM
        self.llm = OllamaLLM(CONFIG["models"]["judge"], **CONFIG["generation"])
        self.cache_path = cache_path
        self.cache = {}
        if cache_path.exists():
            for line in open(cache_path, encoding="utf-8"):
                v = json.loads(line)
                if "question" in v:  # skip entries written by an older version of this script
                    self.cache[(v["question"], v["answer"])] = v

    def grade(self, question, reference, chunks, answer):
        key = (question, answer)
        if key not in self.cache:
            context = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))
            reply = self.llm.chat("You are a strict grader.", JUDGE_PROMPT.format(
                question=question, reference=reference, context=context, answer=answer), json_mode=True)
            self.cache[key] = {"question": question, "answer": answer,
                               "correctness": read_score(reply, "correctness"),
                               "faithfulness": read_score(reply, "faithfulness")}
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.cache[key]) + "\n")
        return self.cache[key]


# Scores every answer in every pipeline: one row per (pipeline, question).
def score_all(run_dir, judge):
    questions = {q["id"]: q for q in read_csv(ROOT / CONFIG["paths"]["questions"])}
    rows = []
    for pipeline in PIPELINES:
        path = run_dir / f"{pipeline}.jsonl"
        if not path.exists():
            continue
        print(f"Scoring {pipeline}...")
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            q = questions[r["id"]]
            row = {"pipeline": pipeline, "id": r["id"], "book": q["book"], "in_scope": r["in_scope"],
                   "refused": r["refused"], "retrieval_ms": r["retrieval_ms"], "generation_ms": r["generation_ms"],
                   "recall@1": None, "recall@3": None, "recall@5": None, "mrr": None, "coverage": None,
                   "correctness": None, "faithfulness": None}
            if r["in_scope"]:
                row.update(retrieval_scores(r["chunks"], q["supporting_passage"]))
                if judge and r["refused"]:
                    row["correctness"] = 1  # refusing an answerable question counts as wrong
                elif judge:
                    v = judge.grade(q["question"], q["reference_answer"], r["chunks"], r["answer"])
                    row["correctness"], row["faithfulness"] = v["correctness"], v["faithfulness"]
            rows.append(row)
    return rows


# One row of metrics for one pipeline's question rows.
def summarize(rows):
    answerable = [r for r in rows if r["in_scope"]]
    unanswerable = [r for r in rows if not r["in_scope"]]
    faithfulness = [r["faithfulness"] for r in answerable if r["faithfulness"] is not None]
    return {
        "pipeline": rows[0]["pipeline"],
        **{m: average([r[m] for r in answerable]) for m in ("recall@1", "recall@3", "recall@5", "mrr", "coverage")},
        "correctness": average([r["correctness"] for r in answerable]),
        "faithfulness": average(faithfulness),
        "unsupported_rate": average([float(f <= 2) for f in faithfulness]),
        "oos_refusal_rate": average([float(r["refused"]) for r in unanswerable]),
        "false_refusal_rate": average([float(r["refused"]) for r in answerable]),
        "retrieval_ms": average([r["retrieval_ms"] for r in rows]),
        "generation_ms": average([r["generation_ms"] for r in rows]),
    }


# Mean per-question difference from the baseline, with a 95% bootstrap confidence interval.
def compare_to_baseline(rows, pipeline, metric):
    base = {r["id"]: r[metric] for r in rows if r["pipeline"] == "baseline" and r["in_scope"]}
    diffs = np.array([r[metric] - base[r["id"]] for r in rows
                      if r["pipeline"] == pipeline and r["in_scope"] and r[metric] is not None
                      and base.get(r["id"]) is not None])
    if len(diffs) == 0:
        return None
    samples = np.random.default_rng(SEED).choice(diffs, (CONFIG["evaluation"]["bootstrap_samples"], len(diffs)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return {"pipeline": pipeline, "metric": metric, "difference": round(float(diffs.mean()), 3),
            "ci_low": round(float(low), 3), "ci_high": round(float(high), 3),
            "significant": "yes" if low > 0 or high < 0 else "no"}


def markdown_table(rows):
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join("-" if v is None else str(v) for v in r.values()) + " |" for r in rows]
    return "\n".join(lines)



# Blind sample for hand-grading: the sheet shows only the question, reference and answer.
def write_grading_sheet(rows, run_dir, out_dir, per_pipeline=10):
    questions = {q["id"]: q for q in read_csv(ROOT / CONFIG["paths"]["questions"])}
    answers = {(p, json.loads(line)["id"]): json.loads(line)["answer"]
               for p in PIPELINES if (run_dir / f"{p}.jsonl").exists()
               for line in open(run_dir / f"{p}.jsonl", encoding="utf-8")}
    rng = random.Random(SEED)
    sample = []
    for p in PIPELINES:
        graded = [r for r in rows if r["pipeline"] == p and r["faithfulness"] is not None]
        sample += rng.sample(graded, min(per_pipeline, len(graded)))
    rng.shuffle(sample)
    write_csv(out_dir / "grading_sheet.csv", [
        {"item": i, "question": questions[r["id"]]["question"],
         "reference_answer": questions[r["id"]]["reference_answer"], "answer": answers[(r["pipeline"], r["id"])],
         "human_correctness": "", "human_faithfulness": ""} for i, r in enumerate(sample, 1)])
    write_csv(out_dir / "grading_key.csv", [
        {"item": i, "pipeline": r["pipeline"], "id": r["id"],
         "judge_correctness": r["correctness"], "judge_faithfulness": r["faithfulness"]}
        for i, r in enumerate(sample, 1)])


# How often your hand grades match the judge's.
def agreement(out_dir):
    sheet = {r["item"]: r for r in read_csv(out_dir / "grading_sheet.csv")}
    key = read_csv(out_dir / "grading_key.csv")
    for metric in ("correctness", "faithfulness"):
        pairs = [(int(k[f"judge_{metric}"]), int(sheet[k["item"]][f"human_{metric}"])) for k in key
                 if k[f"judge_{metric}"] and sheet[k["item"]][f"human_{metric}"].strip()]
        if pairs:
            gaps = np.abs(np.subtract(*np.array(pairs).T))
            print(f"{metric}: {len(pairs)} graded, exact match {np.mean(gaps == 0):.0%}, "
                  f"within 1 point {np.mean(gaps <= 1):.0%}")


def main():
    parser = argparse.ArgumentParser(description="Score an evaluation run")
    parser.add_argument("--run", required=True, help="results folder name, e.g. final")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--agreement", action="store_true", help="compare hand grades with the judge")
    args = parser.parse_args()

    run_dir = ROOT / CONFIG["paths"]["results"] / args.run
    out_dir = run_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.agreement:
        return agreement(out_dir)

    judge = None if args.no_judge else Judge(out_dir / "judgements.jsonl")
    rows = score_all(run_dir, judge)
    if not rows:
        raise SystemExit(f"No evaluation results in {run_dir} yet. Run the evaluation first.")
    pipelines = [p for p in PIPELINES if any(r["pipeline"] == p for r in rows)]

    summary = [summarize([r for r in rows if r["pipeline"] == p]) for p in pipelines]
    by_book = [{"book": b, **summarize([r for r in rows if r["pipeline"] == p and r["book"] == b])}
               for b in sorted({r["book"] for r in rows}) for p in pipelines]
    metrics = ["recall@5", "mrr"] + ([] if args.no_judge else ["correctness"])
    comparison = [c for p in pipelines[1:] for m in metrics if (c := compare_to_baseline(rows, p, m))]

    write_csv(out_dir / "summary.csv", summary)
    write_csv(out_dir / "per_question.csv", rows)
    report = [f"# Scores: run {args.run}", "", "## All questions", "", markdown_table(summary), "",
              "## By book", "", markdown_table(by_book), ""]
    if comparison:
        report += ["## Difference from baseline (95% bootstrap CI)", "", markdown_table(comparison), ""]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    if judge:
        write_grading_sheet(rows, run_dir, out_dir)

    print("\n" + markdown_table(summary) + f"\n\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
