"""Semantic chunking: split a book where the topic shifts, instead of every N words.

Output uses the same chunk format as fixed chunking, with pipeline "semantic".
"""
import re

import numpy as np

from src.embedding.embed import embed

# Abbreviations that end in a period but do not end a sentence.
ABBREVIATIONS = {"e.g", "i.e", "etc", "fig", "figs", "eq", "eqs", "vs", "approx", "ca", "dr", "mr", "mrs", "ms",
                 "st", "no", "vol", "ch", "sec", "al"}

# A sentence ends at . ! or ? followed by whitespace and a capital letter, digit, quote or bracket.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'“(\[A-Z0-9])")


# Splits one block of text into sentences, without breaking after abbreviations or single letters.
def split_sentences(text):
    sentences = []
    for part in SENTENCE_END.split(text):
        part = part.strip()
        if not part:
            continue
        if sentences:
            last_word = sentences[-1].rsplit(" ", 1)[-1].rstrip(".").lower()
            if last_word in ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word):
                sentences[-1] += " " + part
                continue
        sentences.append(part)
    return sentences


# Turns a book's cleaned pages into [(sentence, page), ...].
# Line breaks left by cleaning (between blocks and list items) also end a sentence.
# A "sentence" longer than max_size words (rare: tables, run-on lists) is cut into max_size pieces.
def book_sentences(pages, max_size):
    out = []
    for p in pages:
        for line in p["text"].split("\n"):
            for s in split_sentences(line):
                words = s.split()
                for i in range(0, len(words), max_size):
                    out.append((" ".join(words[i:i + max_size]), p["page"]))
    return out


# Returns the indexes i where a new chunk may start before sentence i: the places where the
# similarity between sentence windows i-1 and i is in the lowest `percentile` percent.
def find_breakpoints(vectors, percentile):
    if len(vectors) < 2:
        return set()
    vectors = np.asarray(vectors)
    sims = (vectors[:-1] * vectors[1:]).sum(axis=1)  # cosine similarity (vectors are normalized)
    cutoff = np.percentile(sims, percentile)
    return {i + 1 for i, s in enumerate(sims) if s < cutoff}


# Splits one book's cleaned pages into semantic chunks.
# cfg is the "chunking" section of config.yaml; model_name is the embedding model.
# Returns [{"chunk_id", "text", "source", "page_start", "page_end", "pipeline"}, ...].
def chunk_semantic(pages, source, cfg, model_name):
    min_size, max_size = cfg["semantic_min_size"], cfg["semantic_max_size"]
    window = cfg["semantic_window"]

    sentences = book_sentences(pages, max_size)
    if not sentences:
        return []
    texts = [s for s, _ in sentences]
    windows = [" ".join(texts[max(0, i - window): i + window + 1]) for i in range(len(texts))]
    breaks = find_breakpoints(embed(windows, model_name), cfg["semantic_breakpoint_percentile"])

    # Group sentences: start a new chunk at a topic shift (once the current chunk has
    # min_size words), or whenever adding the next sentence would pass max_size.
    groups, current, n_words = [], [], 0
    for i, (sentence, page) in enumerate(sentences):
        n = len(sentence.split())
        topic_shift = i in breaks and n_words >= min_size
        too_big = current and n_words + n > max_size
        if current and (topic_shift or too_big):
            groups.append(current)
            current, n_words = [], 0
        current.append((sentence, page))
        n_words += n
    if current:
        # A short last chunk joins the previous one if the result still fits.
        tail = sum(len(s.split()) for s, _ in current)
        if groups and tail < min_size and sum(len(s.split()) for s, _ in groups[-1]) + tail <= max_size:
            groups[-1].extend(current)
        else:
            groups.append(current)

    return [
        {
            "chunk_id": f"semantic-{source}-{i:05d}",
            "text": " ".join(s for s, _ in group),
            "source": source,
            "page_start": group[0][1],
            "page_end": group[-1][1],
            "pipeline": "semantic",
        }
        for i, group in enumerate(groups)
    ]
