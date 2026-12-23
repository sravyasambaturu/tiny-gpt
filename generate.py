"""Load a trained model and continue a prompt."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from bigram import Bigram
from model import GPT
from tokenizer import CharTokenizer


def load(run="runs/gpt"):
    run = Path(run)
    info = json.loads((run / "config.json").read_text())
    cls = Bigram if info["model"] == "bigram" else GPT
    model = cls(**info["config"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, CharTokenizer(info["chars"])


@torch.no_grad()
def generate(model, tok, prompt, length=300, temperature=0.8, top_k=40):
    ids = tok.encode(prompt) or tok.encode("\n") or [0]
    idx = torch.tensor([ids])
    for _ in range(length):
        logits, _loss = model(idx[:, -model.block_size:])
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        best = torch.topk(logits, min(top_k, logits.shape[-1])).values
        logits[logits < best[:, [-1]]] = float("-inf")
        next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, next_id], dim=1)
    return tok.decode(idx[0].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="It is a truth")
    p.add_argument("--run", default="runs/gpt")
    p.add_argument("--length", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    a = p.parse_args()
    print(generate(*load(a.run), a.prompt, a.length, a.temperature, a.top_k))
