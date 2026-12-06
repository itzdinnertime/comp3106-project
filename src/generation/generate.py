"""Generate output via OLLAMA wrapper"""

from src.generation.llm import OllamaLLM
import yaml

from pathlib import Path


# generate.py is in src/generation/, so the project root is three levels up
ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))

SYSTEM_PROMPT = f"""You are a teaching assistant answering questions about course material.
Answer ONLY using the numbered context passages. Do not use outside knowledge.
If the passages do not contain the answer, reply exactly: Not covered in the course material.
Keep answers to 1-4 sentences and cite passages like [1] or [2][3]."""

llm = OllamaLLM(CONFIG["models"]["llm"])

def format_context(chunks):
    return "\n\n".join(
        f"[{i}] ({c['source']}, p.{c['page_start']})\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )

def answer(question, chunks):
    user = f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {question}"
    return llm.chat(SYSTEM_PROMPT, user, json_mode=False)