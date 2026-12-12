"""Fast correctness tests: shapes, causal masking, KV cache, tokenizer."""

import numpy as np
import pytest
import torch

from mithra.model import GPT, GPTConfig
from mithra.tokenizer import Tokenizer, build_from_text, format_history, format_prompt

CFG = {"vocab_size": 32, "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(**CFG))


def test_forward_shapes(model):
    x = torch.randint(0, CFG["vocab_size"], (2, 16))
    logits, loss, _ = model(x, x)
    assert logits.shape == (2, 16, CFG["vocab_size"])
    assert loss.item() == pytest.approx(np.log(CFG["vocab_size"]), abs=1.5)


def test_parameter_count_stable(model):
    assert model.num_params() > 0
    # weight tying must not double-count wte/lm_head
    assert model.num_params() == sum(p.numel() for p in model.parameters())


def test_causality(model):
    """Changing a future token must not change earlier predictions."""
    x = torch.randint(0, CFG["vocab_size"], (1, 16))
    x2 = x.clone()
    x2[0, 10] = (x2[0, 10] + 1) % CFG["vocab_size"]  # only position 10 changes
    with torch.no_grad():
        a, _, _ = model(x)
        b, _, _ = model(x2)
    # positions 0..9 must be identical, position 10 may differ
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10], b[:, 10])


def test_kv_cache_matches_full_forward(model):
    """Incremental decoding with the KV cache == one full forward pass."""
    model.eval()
    x = torch.randint(0, CFG["vocab_size"], (1, 12))
    with torch.no_grad():
        full, _, _ = model(x)

        # prefill on the first 6 tokens, then decode one at a time
        logits, _, past = model(x[:, :6], use_cache=True)
        outs = [logits]
        for t in range(6, 12):
            logits, _, past = model(x[:, t : t + 1], past=past, use_cache=True)
            outs.append(logits)
        inc = torch.cat(outs, dim=1)
    torch.testing.assert_close(full, inc, atol=1e-4, rtol=1e-4)


def test_generate_respects_block_size(model):
    idx = torch.zeros((1, 4), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=100, temperature=1.0, top_k=5)
    assert out.shape[0] == 1
    assert out.shape[1] <= CFG["block_size"]


def test_generate_stop_ids(model):
    idx = torch.zeros((1, 2), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=50, stop_ids={0})
    assert int(out[0, -1]) == 0


def test_tokenizer_roundtrip():
    text = "To be, or not to be: that is the question."
    tok = build_from_text(text)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.vocab_size == len(set(text)) + 3  # + BOS/EOS/END


def test_tokenizer_encodings_match():
    text = "hello world\nO Romeo, Romeo!"
    tok = build_from_text(text)
    assert tok.encode(text) == tok.encode_array(text).tolist()


def test_tokenizer_save_load(tmp_path):
    tok = build_from_text("abc def")
    p = tmp_path / "tok.json"
    tok.save(str(p))
    tok2 = Tokenizer.load(str(p))
    assert tok2.encode("abc") == tok.encode("abc")
    assert tok2.vocab_size == tok.vocab_size


def test_chat_format_roundtrip():
    prompt = format_prompt("Hello")
    assert prompt.startswith("\x01User: Hello")
    assert prompt.endswith("Mithra: ")
    hist = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    s = format_history(hist + [{"role": "user", "content": "Bye"}])
    assert "User: Hello" in s and "Mithra: Hi" in s and s.rstrip().endswith("Mithra:")


def test_clean_strips_control_tokens_and_followup_turns():
    from mithra.generate import _clean

    assert _clean("hello\x02there") == "hellothere"
    assert _clean("a fine answer\nUser: next question") == "a fine answer"
    assert _clean("\x01\x02\x03") == "..."
