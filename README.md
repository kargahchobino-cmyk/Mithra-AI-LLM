# Mithra — a chat LLM built from scratch

A complete chat language model written from first principles:

- **No pretrained weights, no HuggingFace, no API calls.** Every part of the transformer — causal self-attention, layer norm, residual blocks, embeddings, the training loop, and sampling — is implemented directly in `mithra/`.
- Trained on ~1.1 MB of Shakespeare dialogue, reformatted into `User:` / `Mithra:` chat turns.
- **Trained by GitHub Actions**, not on your laptop: the `Train` workflow runs on a 4 vCPU / 16 GB runner and publishes the checkpoint as a Release asset.
- Ships with a **terminal chat** (`chat.py`) and a **web chat UI** (`app.py` + `static/`).

## Architecture

```
GPT(vocab=71, block_size=128, n_layer=4, n_head=4, n_embd=128) = 818,816 params
```

- **Causal self-attention** — each token attends only to earlier tokens (triangular mask).
- **Pre-norm transformer blocks** — LayerNorm → attention → residual → LayerNorm → MLP → residual.
- **Learned positional + token embeddings**, weight-tied to the output head.
- **KV cache** for generation: one new token costs O(T) instead of O(T²).

## Performance

The engine is deliberately tuned for CPU (measured on 2 vCPU):

| Operation | Naive | Optimized | Speedup |
|---|---|---|---|
| Training step (32×128) | 2,619 ms | **147 ms** | **18×** |
| Generate 128 tokens | 36.2 s | **0.10 s** | **360×** |

How:

1. **Vectorized tokenization** — a NumPy lookup table encodes 1.1 MB in ~20 ms (was a Python loop).
2. **Zero-copy batching** — one pre-encoded `uint16` array; batches are index-slices, not re-encodes.
3. **KV cache** — generation reuses cached keys/values per layer instead of re-running the prefix.
4. **Fixed validation batches** — eval is deterministic and cheap.
5. **Thread tuning** — `torch.set_num_threads` matches the host's physical cores.

Run `make bench` (or `python bench.py`) to reproduce.

## Quick start

```bash
make install        # venv + deps
make fetch          # download the trained model from GitHub Releases
make web            # chat UI on http://localhost:8000
```

Or chat in the terminal:

```bash
make chat
```

## Training

**Recommended: let GitHub Actions do it.** Runners have 4 vCPU / 16 GB — twice the CPU and 4× the RAM of a typical dev sandbox.

- Run it manually: **Actions → Train → Run workflow** (choose steps/batch size).
- Or let it run weekly and on every push to `main` that touches the model.
- Each run publishes a Release tagged `model-<run_number>` containing `model.pt`, `tokenizer.json` and `config.json`, plus a `training.log` artifact and a job summary with the loss curve.

Download the newest model locally with:

```bash
./scripts/fetch_model.sh          # latest release
./scripts/fetch_model.sh model-7  # a specific run
```

Train locally instead (slower, ~10 min on 2 cores):

```bash
make train           # 4000 steps
make train-fast      # 100-step smoke test
```

## Actions in action

A real run on `ubuntu-latest` (`Train`, 4 vCPU / 16 GB):

| | |
|---|---|
| Wall time | **21 min** (tests → train 4000 steps → benchmark → publish) |
| Final val loss | **~1.3** (from 4.29 at init) |
| Output | Release [`model-2`](https://github.com/kargahchobino-cmyk/Mithra-AI-LLM/releases) with `model.pt` + `tokenizer.json` |
| Download | `./scripts/fetch_model.sh` |

Locally on 2 vCPU the same run takes ~10 minutes of pure training at ~147 ms/step;
the runner's 4 vCPU is what makes the *whole pipeline* (tests, train, benchmark,
release) fit comfortably in one job.

## Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| `.github/workflows/ci.yml` | push, PR | Lint (ruff), run tests on Python 3.11 + 3.12, benchmark, smoke-train, boot the web app and hit `/api/chat` |
| `.github/workflows/train.yml` | manual, weekly, push to `main` | Train on a 4-vCPU runner, benchmark, upload checkpoint, publish Release |

## Files

| File | Purpose |
|---|---|
| `mithra/model.py` | The GPT transformer with KV cache |
| `mithra/tokenizer.py` | Vectorized character tokenizer + chat template |
| `mithra/data.py` | Turns Shakespeare text into chat training examples |
| `mithra/generate.py` | Sampling / multi-turn reply helpers |
| `train.py` | Training loop (AdamW, warmup + cosine LR, checkpointing) |
| `chat.py` | Interactive terminal chat |
| `app.py` | Flask web server for the browser chat UI |
| `static/index.html` | The chat frontend |
| `bench.py` | Micro-benchmark |
| `tests/` | 16 tests: shapes, causality, KV-cache equivalence, batching, tokenizer |

## What it can and can't do

It is a **tiny** model (~0.8M parameters) trained on a small corpus, so it:

- ✅ speaks in a convincingly Shakespearean voice,
- ✅ answers a handful of identity questions it saw many times,
- ❌ does **not** understand arbitrary questions or hold a real conversation.

That is expected: real chat models are 1000× larger and trained on trillions of tokens. The point of this repo is that the *machinery* is all here and readable end to end.

## Scaling up

In `train.py`:

```python
cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=256,
                n_layer=6, n_head=6, n_embd=256)
```

and run the `Train` workflow with `steps: 20000`. Swap `data/input.txt` for a bigger corpus (TinyStories is a great next step for real conversational quality) and the same pipeline retrains.
