"""Inference helpers shared by the CLI and the web app."""

from __future__ import annotations

import os

import torch

from mithra.model import GPT, GPTConfig
from mithra.tokenizer import Tokenizer, format_history, format_prompt

_JUNK = str.maketrans({"\x01": "", "\x02": "", "\x03": ""})


def load_model(ckpt_dir: str = "checkpoints", device: str | None = None):
    """Load a trained checkpoint (model + tokenizer)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = os.path.join(ckpt_dir, "model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No checkpoint at {path}.\n"
            "Get a trained model with:  ./scripts/fetch_model.sh\n"
            "Or train one yourself with:  python train.py --steps 4000"
        )
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["cfg"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    tok = Tokenizer.load(os.path.join(ckpt_dir, "tokenizer.json"))
    return model, tok, device


def _clean(text: str) -> str:
    text = text.translate(_JUNK)
    # A reply ends when the model starts a new user turn.
    for marker in ("\nUser:", "User: "):
        if marker in text:
            text = text.split(marker)[0]
    return text.strip() or "..."


@torch.no_grad()
def chat_multi_turn(
    model: GPT,
    tok: Tokenizer,
    history: list[dict],
    device: str = "cpu",
    max_new_tokens: int = 200,
    temperature: float = 0.85,
    top_k: int = 40,
) -> str:
    """Reply given a chat history (list of {'role','content'})."""
    prompt = format_history(history)
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_ids=tok.stop_ids,
    )
    return _clean(tok.decode(out[0].tolist())[len(prompt):])


@torch.no_grad()
def chat_once(
    model: GPT,
    tok: Tokenizer,
    user_message: str,
    device: str = "cpu",
    max_new_tokens: int = 200,
    temperature: float = 0.85,
    top_k: int = 40,
) -> str:
    """Generate one reply to a user message."""
    prompt = format_prompt(user_message)
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_ids=tok.stop_ids,
    )
    return _clean(tok.decode(out[0].tolist())[len(prompt):])
