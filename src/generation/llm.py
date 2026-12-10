"""Ollama wrapper"""

import ollama


class OllamaLLM:

    ## Wraps one Ollama model. temperature/seed keep runs reproducible; num_ctx is the
    ## context window in tokens, set from config.yaml so 5 retrieved chunks are never cut off.
    ## think=False turns off "thinking" on models that support it (faster, cleaner answers).
    def __init__(self, model, temperature=0.0, seed=42, num_ctx=8192, think=False):
        self.model, self.temperature, self.seed = model, temperature, seed
        self.num_ctx, self.think = num_ctx, think

    def chat(self, system, user, json_mode=False):
        resp = ollama.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            options={"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx},
            format="json" if json_mode else "",
            think=self.think,
        )
        return resp["message"]["content"].strip()
