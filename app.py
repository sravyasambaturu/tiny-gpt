"""Web API around the model."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from generate import generate, load

app = FastAPI(title="Tiny GPT")
model, tok = load()


class Request(BaseModel):
    prompt: str = Field(max_length=500)
    length: int = Field(200, ge=1, le=1000)
    temperature: float = Field(0.8, gt=0, le=2)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate")
def make_text(req: Request):
    return {"text": generate(model, tok, req.prompt, req.length, req.temperature)}
