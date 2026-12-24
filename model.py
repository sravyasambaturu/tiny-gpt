"""A small decoder-only Transformer (GPT)."""
import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """One head of masked self-attention."""

    def __init__(self, n_embd, head_size, block_size, dropout, use_mask=True):
        super().__init__()
        self.use_mask = use_mask
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                      # batch, time (characters), channels
        k, q, v = self.key(x), self.query(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        if self.use_mask:                      # hide the future
            scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return self.dropout(weights) @ v


class MultiHead(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout, use_mask=True):
        super().__init__()
        assert n_embd % n_head == 0
        self.heads = nn.ModuleList(
            [Head(n_embd, n_embd // n_head, block_size, dropout, use_mask) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class Block(nn.Module):
    """Attention (characters share information), then feed-forward (each one processes it)."""

    def __init__(self, n_embd, n_head, block_size, dropout,
                 use_mask=True, use_residual=True, use_norm=True):
        super().__init__()
        self.use_residual = use_residual
        norm = nn.LayerNorm if use_norm else (lambda _: nn.Identity())
        self.ln1 = norm(n_embd)
        self.attn = MultiHead(n_embd, n_head, block_size, dropout, use_mask)
        self.ln2 = norm(n_embd)
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        keep = 1.0 if self.use_residual else 0.0
        x = keep * x + self.attn(self.ln1(x))  # residual connection
        x = keep * x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.0,
                 use_mask=True, use_pos=True, use_residual=True, use_norm=True):
        super().__init__()
        self.block_size = block_size
        self.use_pos = use_pos          # the use_* switches are for the ablation experiments
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout, use_mask, use_residual, use_norm)
              for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.token_emb(idx)
        if self.use_pos:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        logits = self.head(self.ln_f(self.blocks(x)))      # (batch, time, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss
