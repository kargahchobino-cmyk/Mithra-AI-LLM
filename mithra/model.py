"""Mithra — a GPT-style transformer language model, written from scratch.

Nothing here is imported from HuggingFace or pretrained weights: every module
(attention, feed-forward, layer norm, embeddings, the residual stream) is
implemented directly in PyTorch, following the "Attention Is All You Need" +
GPT-2 design.

Performance notes
-----------------
Two things dominate the cost of a decoder-only transformer:

1. **Training** — every forward/backward pass is compute-bound. The win is to
   feed it well: batches are sliced from one pre-encoded array (zero-copy
   `torch.from_numpy(...).long()` copies per sample instead of a full
   re-encode), and `torch.set_num_threads` is tuned for the host.
2. **Generation** — autoregressive sampling re-runs the whole prefix for every
   new token, which is quadratic in the sequence length. We keep a **KV cache**
   so each new token only attends to the *new* query against cached keys/values:
   O(T) per step instead of O(T^2), a ~10-30x speedup on CPU.

Architecture overview
---------------------
                       logits over vocab
                              ^
                              |
                      [ Linear head ]
                              ^
                    +--------------------+
                    |  TransformerBlock  |  x n_layer
                    |  - LayerNorm       |
                    |  - Causal attention|
                    |  - Residual        |
                    |  - LayerNorm       |
                    |  - MLP (GELU)      |
                    |  - Residual        |
                    +--------------------+
                              ^
                     token emb + pos emb
                              ^
                        input token ids
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GPTConfig:
    """Hyper-parameters of the model. Change these to scale the network."""

    vocab_size: int = 65        # number of distinct tokens (chars)
    block_size: int = 128       # max context length (how far back attention looks)
    n_layer: int = 4            # number of transformer blocks
    n_head: int = 4             # attention heads per block
    n_embd: int = 128           # embedding / hidden dimension
    dropout: float = 0.0        # dropout probability
    bias: bool = True           # use bias in Linear / LayerNorm


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask, supporting a KV cache.

    Each token produces a query, key and value. The query of token *t* is
    compared against the keys of every token up to *t* (never the future) to
    compute attention weights, which then mix the values. This is how the model
    "looks back" at earlier context to predict the next token.

    When ``past`` is supplied, (k, v) from previous positions are concatenated
    in front of the freshly computed ones, so we only run attention for the new
    tokens.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)  # Q, K, V in one matmul
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout

        # Lower-triangular mask: position t may only attend to positions <= t.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        B, T, C = x.shape  # batch, time, channels

        # Project to queries, keys and values, then split into heads.
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        if past is not None:
            pk, pv = past
            k = torch.cat((pk, k), dim=2)   # (B, nh, T_past + T, hd)
            v = torch.cat((pv, v), dim=2)

        new_cache = (k, v) if use_cache else None
        Tk = k.size(2)                       # total keys (past + current)
        pos0 = Tk - T                        # absolute position of the first query

        # Scaled dot-product attention.
        # (B, nh, T, hd) @ (B, nh, hd, Tk) -> (B, nh, T, Tk)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        # Causal mask: query at absolute position pos0+i may see keys 0..pos0+i.
        mask = self.mask[:, :, pos0 : pos0 + T, :Tk]
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Mix values: (B, nh, T, Tk) @ (B, nh, Tk, hd) -> (B, nh, T, hd)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble heads
        return self.resid_dropout(self.c_proj(y)), new_cache


class MLP(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer block: pre-layer-norm attention + residual, MLP + residual."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, past=None, use_cache: bool = False):
        a, new_cache = self.attn(self.ln_1(x), past=past, use_cache=use_cache)
        x = x + a                         # residual connection
        x = x + self.mlp(self.ln_2(x))    # residual connection
        return x, new_cache


class GPT(nn.Module):
    """The full language model."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            {
                # Token embedding: learn one vector per vocabulary item.
                "wte": nn.Embedding(cfg.vocab_size, cfg.n_embd),
                # Positional embedding: learn one vector per position.
                "wpe": nn.Embedding(cfg.block_size, cfg.n_embd),
                "drop": nn.Dropout(cfg.dropout),
                "h": nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
                "ln_f": nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
            }
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: share the token-embedding matrix with the output head.
        # Saves `vocab_size * n_embd` parameters and ties input/output geometry.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # GPT-2 trick: scale down the residual-path projections by 1/sqrt(2*n_layer)
        # so the residual stream variance stays stable in deep models.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        self._n_params = sum(p.numel() for p in self.parameters())

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return self._n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past: list | None = None,
        use_cache: bool = False,
    ):
        """Run the model on token ids.

        idx:     (B, T) int64 token ids
        targets: (B, T) int64 token ids, the next-token labels (optional)
        past:    list of (k, v) per layer from a previous call (optional)
        use_cache: if True, also return the updated per-layer (k, v) cache

        Returns (logits, loss, new_past).
        """
        _, T = idx.shape
        pos0 = past[0][0].size(2) if past else 0
        assert pos0 + T <= self.cfg.block_size, f"context {pos0 + T} > block_size {self.cfg.block_size}"

        pos = torch.arange(pos0, pos0 + T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        new_past = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            x, cache = block(x, past[i] if past else None, use_cache=use_cache)
            if use_cache:
                new_past.append(cache)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten (B, T) and compare each prediction to the next real token.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss, new_past

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop_ids: set[int] | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling with a KV cache.

        temperature : >1 more random/creative, <1 more conservative
        top_k       : only sample from the k most likely tokens
        stop_ids    : stop as soon as *every* sequence emits one of these ids
        """
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)

        # --- prefill: run the prompt once, keep the cache ---
        idx_cond = idx[:, -self.cfg.block_size :]
        logits, _, past = self(idx_cond, use_cache=True)

        for _ in range(max_new_tokens):
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, next_id), dim=1)

            if stop_ids:
                finished |= torch.tensor([int(t) in stop_ids for t in next_id[:, 0]], device=idx.device)
                if bool(finished.all()):
                    break

            # --- decode one token, reusing the cache ---
            if idx.size(1) >= self.cfg.block_size:
                break
            logits, _, past = self(next_id, past=past, use_cache=True)

        return idx

    def __repr__(self) -> str:
        return (
            f"GPT(vocab_size={self.cfg.vocab_size}, block_size={self.cfg.block_size}, "
            f"n_layer={self.cfg.n_layer}, n_head={self.cfg.n_head}, n_embd={self.cfg.n_embd}, "
            f"params={self.num_params():,})"
        )
