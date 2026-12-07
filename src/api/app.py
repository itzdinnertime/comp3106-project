"""FastAPI endpoints"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.pipeline import ask  


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],  
                   allow_methods=["*"], allow_headers=["*"])

class AskRequest(BaseModel):
    question: str
    config: str = "baseline"

@app.post("/ask")
def ask_endpoint(req: AskRequest):
    return ask(req.question, req.config)

@app.post("/compare")
def compare(req: AskRequest):
    return {c: ask(req.question, c) for c in ("baseline", "semantic_rerank")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.app:app", reload=True)