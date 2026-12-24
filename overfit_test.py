"""Sanity test: the model must be able to memorise one tiny batch."""
import torch

from model import GPT

torch.manual_seed(0)
x = torch.randint(20, (4, 32))
y = torch.randint(20, (4, 32))
model = GPT(vocab_size=20, block_size=32)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(301):
    _, loss = model(x, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(step, round(loss.item(), 4))
