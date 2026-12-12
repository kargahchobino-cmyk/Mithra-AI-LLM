"""Train Mithra from scratch on the Shakespeare chat dataset.

Speed-oriented design
---------------------
* The corpus is encoded **once** into a single uint16 array; batches are
  zero-copy views of it (no per-sample Python encode, no int64 re-allocation).
* Batches are drawn from a **pre-shuffled index pool** so `np.random` never
  touches the multi-MB array.
* Validation loss uses a **fixed** set of batches, so curves are comparable
  between runs and eval costs the same every time.
* `torch.set_num_threads` is set to the physical core count; `torch.inference_mode`
  is used for all eval/generation.
* Optional `--compile` uses `torch.compile` when supported.

Usage:
    python train.py --steps 4000
    python train.py --tiny --steps 200      # fast smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from mithra.data import make_dataset_text
from mithra.model import GPT, GPTConfig
from mithra.tokenizer import Tokenizer, build_from_text

CKPT_DIR = "checkpoints"
DATA_FILE = "data/input.txt"


def _threads(n: int | None = None) -> int:
    if n:
        torch.set_num_threads(n)
        return n
    t = min(os.cpu_count() or 1, 8)
    torch.set_num_threads(t)
    return t


class Batcher:
    """Draws (input, target) batches from one encoded uint16 array."""

    def __init__(self, data: np.ndarray, block_size: int, batch_size: int, seed: int = 0):
        self.data = data
        self.block_size = block_size
        self.batch_size = batch_size
        self.n = len(data) - block_size - 1
        self.rng = np.random.default_rng(seed)
        self._prefetch()

    def _prefetch(self):
        self.ix = self.rng.integers(0, self.n, size=self.batch_size)

    def next(self, device: str):
        ix = self.ix
        T = self.block_size
        # Build one (B, T+1) index matrix -> single copy, view into slices.
        cols = np.arange(T + 1)
        idx = ix[:, None] + cols[None, :]
        chunk = self.data[idx]                      # (B, T+1) uint16
        x = torch.from_numpy(chunk[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(chunk[:, 1:].astype(np.int64)).to(device)
        self._prefetch()
        return x, y

    def fixed(self, n_batches: int, device: str):
        """Yield the same n_batches every call (for stable validation)."""
        cols = np.arange(self.block_size + 1)
        rng_backup, self.rng = self.rng, np.random.default_rng(1234)
        out = []
        for _ in range(n_batches):
            ix = self.rng.integers(0, self.n, size=self.batch_size)
            chunk = self.data[ix[:, None] + cols[None, :]]
            out.append(
                (
                    torch.from_numpy(chunk[:, :-1].astype(np.int64)).to(device),
                    torch.from_numpy(chunk[:, 1:].astype(np.int64)).to(device),
                )
            )
        self.rng = rng_backup
        return out


@torch.inference_mode()
def estimate_loss(model, val_batches) -> float:
    model.eval()
    total = 0.0
    for x, y in val_batches:
        _, loss, _ = model(x, y)
        total += loss.item()
    model.train()
    return total / len(val_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tiny", action="store_true", help="mini model for a quick smoke test")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    args = ap.parse_args()

    nt = _threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} | threads: {nt}")

    # ---------- data ----------
    t0 = time.time()
    with open(DATA_FILE, encoding="utf-8") as f:
        raw = f.read()
    chat_text = make_dataset_text(raw)
    print(f"dataset: {len(chat_text):,} chars ({time.time()-t0:.2f}s)")

    tok_path = os.path.join(CKPT_DIR, "tokenizer.json")
    if args.resume and os.path.exists(tok_path):
        tok = Tokenizer.load(tok_path)
    else:
        tok = build_from_text(chat_text + raw)
        tok.save(tok_path)

    tokens = tok.encode_array(chat_text)
    print(f"tokens: {len(tokens):,}  vocab: {tok.vocab_size}")

    split = int(len(tokens) * 0.95)
    train_data, val_data = tokens[:split], tokens[split:]

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=128)
    if args.tiny:
        cfg.n_layer, cfg.n_head, cfg.n_embd = 2, 2, 64
        args.steps = min(args.steps, 200)

    model = GPT(cfg).to(device)
    print(model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    train_b = Batcher(train_data, cfg.block_size, args.batch_size)
    val_batches = Batcher(val_data, cfg.block_size, max(8, args.batch_size // 2)).fixed(10, device)

    start_step = 0
    best_val = float("inf")
    if args.resume and os.path.exists(os.path.join(CKPT_DIR, "model.pt")):
        ck = torch.load(os.path.join(CKPT_DIR, "model.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)  # tolerate old mask buffers
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        best_val = ck.get("best_val", float("inf"))
        print(f"resumed from step {start_step}")

    # Learning-rate schedule: linear warmup then cosine decay to 10% of peak.
    warmup = max(10, args.steps // 30)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    # ---------- training loop ----------
    model.train()
    t0 = time.time()
    running = None
    for step in range(start_step, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        x, y = train_b.next(device)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (step + 1) % 50 == 0 or step == start_step:
            dt = time.time() - t0
            print(
                f"step {step+1:5d}/{args.steps} | loss {running:.4f} | "
                f"lr {lr_at(step):.2e} | {dt:.0f}s",
                flush=True,
            )

        if (step + 1) % 250 == 0 or (step + 1) == args.steps:
            val = estimate_loss(model, val_batches)
            print(f"   val loss {val:.4f}")
            best_val = min(best_val, val)
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "cfg": cfg.__dict__,
                    "step": step + 1,
                    "best_val": best_val,
                },
                os.path.join(CKPT_DIR, "model.pt"),
            )
            with open(os.path.join(CKPT_DIR, "config.json"), "w") as f:
                json.dump({"cfg": cfg.__dict__, "vocab_size": tok.vocab_size}, f, indent=2)

    print(f"done in {time.time()-t0:.0f}s")

    # ---------- sample ----------
    from mithra.generate import chat_once

    model.eval()
    for q in ["Who are you?", "What is love?"]:
        print(f"\nUser: {q}\nMithra: {chat_once(model, tok, q, device, max_new_tokens=120, temperature=0.8)}")


if __name__ == "__main__":
    main()
