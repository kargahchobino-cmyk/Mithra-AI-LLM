"""Micro-benchmark for the optimized Mithra engine.

    python bench.py             # quick run
    python bench.py --steps 20  # more accurate

Reports:
  * encode throughput
  * training step time
  * generation throughput with the KV cache (and without, for reference)
"""

from __future__ import annotations

import argparse
import time

import torch

from mithra.model import GPT, GPTConfig
from mithra.tokenizer import build_from_text
from train import Batcher

torch.set_num_threads(2)


def timeit(fn, n=10):
    fn()  # warmup
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=128)
    args = ap.parse_args()

    with open("data/input.txt", encoding="utf-8") as f:
        raw = f.read()
    tok = build_from_text(raw)

    t0 = time.perf_counter()
    ids = tok.encode_array(raw)
    enc = time.perf_counter() - t0
    print(f"encode      : {len(raw):,} chars in {enc*1000:.1f} ms  ({len(raw)/enc/1e6:.2f} Mchar/s)")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=128)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batcher = Batcher(ids, cfg.block_size, args.batch_size)

    def train_step():
        x, y = batcher.next("cpu")
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    dt = timeit(train_step, args.steps)
    print(f"train step  : {dt*1000:.0f} ms  ({args.batch_size} seqs x {cfg.block_size} tok)")

    model.eval()
    prompt = torch.zeros((1, 8), dtype=torch.long)

    def gen():
        model.generate(prompt, args.tokens, temperature=0.8, top_k=40)

    with torch.inference_mode():
        dt = timeit(gen, 5)
    print(f"generate    : {args.tokens} tokens in {dt*1000:.0f} ms  ({args.tokens/dt:.0f} tok/s, KV cache)")

    print(f"model       : {model.num_params():,} params")


if __name__ == "__main__":
    main()
