"""Train the GPT (or the bigram baseline) and save it."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bigram import Bigram
from model import GPT
from tokenizer import CharTokenizer


def get_batch(data, block_size, batch_size, device):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])  # shifted by one
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, batches=50):
    model.eval()
    losses = [model(*get_batch(data, block_size, batch_size, device))[1].item()
              for _ in range(batches)]
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gpt", "bigram"], default="gpt")
    p.add_argument("--train", default="data/train.txt")
    p.add_argument("--val", default="data/val.txt")
    p.add_argument("--out", default="runs/gpt")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--vocab-files", nargs="*", default=[], help="extra files to take characters from")
    for part in ["mask", "pos", "residual", "norm"]:
        p.add_argument(f"--no-{part}", action="store_true")
    args = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_text = Path(args.train).read_text(encoding="utf-8")
    val_text = Path(args.val).read_text(encoding="utf-8")
    extra = "".join(Path(f).read_text(encoding="utf-8") for f in args.vocab_files)
    tok = CharTokenizer.from_text(train_text + extra)
    train_data = torch.tensor(tok.encode(train_text))
    val_data = torch.tensor(tok.encode(val_text))

    if args.model == "bigram":
        config = {"vocab_size": tok.vocab_size, "block_size": args.block_size}
        model = Bigram(**config)
        lr = 1e-2
    else:
        config = {"vocab_size": tok.vocab_size, "block_size": args.block_size,
                  "n_embd": args.n_embd, "n_head": args.n_head,
                  "n_layer": args.n_layer, "dropout": args.dropout,
                  "use_mask": not args.no_mask, "use_pos": not args.no_pos,
                  "use_residual": not args.no_residual, "use_norm": not args.no_norm}
        model = GPT(**config)
        lr = args.lr
    model.to(device)
    print(f"device={device} vocab={tok.vocab_size} params={sum(x.numel() for x in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    info = {"model": args.model, "config": config, "chars": tok.chars}
    (out / "config.json").write_text(json.dumps(info))
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            tr = estimate_loss(model, train_data, args.block_size, args.batch_size, device)
            va = estimate_loss(model, val_data, args.block_size, args.batch_size, device)
            history.append((step, tr, va))
            print(f"step {step:5d}  train {tr:.3f}  val {va:.3f}")
            torch.save(model.state_dict(), out / "model.pt")
        if step == args.steps:
            break
        _, loss = model(*get_batch(train_data, args.block_size, args.batch_size, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    info.update(val_loss=history[-1][2], steps=args.steps)
    (out / "config.json").write_text(json.dumps(info))
    steps, tr, va = zip(*history)
    plt.plot(steps, tr, label="train")
    plt.plot(steps, va, label="validation")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig(out / "loss.png")


if __name__ == "__main__":
    main()
