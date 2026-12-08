"""Generate output via OLLAMA wrapper"""

from src.config import CONFIG
from src.generation.llm import OllamaLLM


SYSTEM_PROMPT = """You are a teaching assistant answering questions about course material.
Answer ONLY using the numbered context passages. Do not use outside knowledge.
If the passages do not contain the answer, reply exactly: Not covered in the course material.
Keep answers to 1-4 sentences and cite passages like [1] or [2][3].
Write symbols and formulas as plain text (for example ΔG, Na+, K+, E = hf), never LaTeX."""

llm = OllamaLLM(CONFIG["models"]["llm"], **CONFIG["generation"])


# Numbers the chunks [1]..[k] with their source and page, so the model can cite them.
def format_context(chunks):
    return "\n\n".join(
        f"[{i}] ({c['source']}, p.{c['page_start']})\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )


# Asks the LLM to answer the question using only the given chunks.
def answer(question, chunks):
    user = f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {question}"
    return llm.chat(SYSTEM_PROMPT, user, json_mode=False)
