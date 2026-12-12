"""Tests for the data pipeline and the training harness."""

import numpy as np
import torch

from mithra.data import IDENTITY_PAIRS, make_dataset_text, parse_speeches
from mithra.model import GPT, GPTConfig
from train import Batcher, estimate_loss

SAMPLE = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
"""


def test_parse_speeches():
    sp = parse_speeches(SAMPLE)
    assert len(sp) >= 2
    assert any("hear me speak" in s for _, s in sp)


def test_dataset_contains_chat_template():
    text = make_dataset_text(SAMPLE, repeat_identity=2)
    assert "User: " in text and "Mithra: " in text
    assert IDENTITY_PAIRS[0][0] in text


def test_batcher_shapes_and_shift():
    data = np.arange(0, 500, dtype=np.uint16)  # deterministic ramp
    b = Batcher(data, block_size=16, batch_size=4)
    x, y = b.next("cpu")
    assert x.shape == (4, 16) and y.shape == (4, 16)
    # targets are inputs shifted by one
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_batcher_fixed_is_deterministic():
    data = np.arange(0, 500, dtype=np.uint16)
    b = Batcher(data, block_size=16, batch_size=4)
    f1 = b.fixed(3, "cpu")
    f2 = b.fixed(3, "cpu")
    for (x1, y1), (x2, y2) in zip(f1, f2, strict=True):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_loss_decreases_on_one_batch():
    """A model must be able to overfit a single batch -> gradients flow."""
    torch.manual_seed(0)
    data = np.arange(0, 200, dtype=np.uint16) % 32
    b = Batcher(data, block_size=16, batch_size=8)
    x, y = b.next("cpu")
    model = GPT(GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(30):
        _, loss, _ = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < first


def test_estimate_loss_runs():
    data = np.random.default_rng(0).integers(0, 32, size=400).astype(np.uint16)
    b = Batcher(data, block_size=16, batch_size=4)
    model = GPT(GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=32))
    val = estimate_loss(model, b.fixed(2, "cpu"))
    assert val > 0 and np.isfinite(val)
