"""Ollama wrapper"""


import ollama

class OllamaLLM:

    ## This is an Ollama wrapper
    def __init__(self, model, temperature = 0.0, seed = 42):
        self.model, self.temperature, self.seed = model, temperature, seed

    def chat(self, system, user, json_mode):
        
        resp = ollama.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            options={"temperature": self.temperature, "seed": self.seed},
            format="json" if json_mode else "",
        )


        return resp["message"]["content"].strip()
