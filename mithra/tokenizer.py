"""Character-level tokenizer.

A tokenizer maps text <-> integers. Real LLMs use sub-word tokenizers (BPE) with
tens of thousands of tokens; a character-level one is the simplest thing that
works and makes the whole pipeline easy to inspect: every character is a token.

Encoding is vectorized with NumPy: one lookup table indexed by code point turns
the whole 1 MB corpus into ids in a few milliseconds (vs. a Python loop).

We also reserve a few special control tokens used by the chat format.
"""

from __future__ import annotations

import json
import os

import numpy as np

# Special control tokens. They are code points that do not occur in normal
# text, so they never collide with real characters.
BOS_CHAR = "\x01"   # beginning of a conversation
EOS_CHAR = "\x02"   # end of a conversation / turn
END_CHAR = "\x03"   # stop generation immediately

SPECIAL_CHARS = (BOS_CHAR, EOS_CHAR, END_CHAR)
UNK_ID = 0


class Tokenizer:
    def __init__(self, chars: str):
        vocab = "".join(SPECIAL_CHARS) + "".join(sorted(set(chars)))
        self.itos = dict(enumerate(vocab))
        self.stoi = {ch: i for i, ch in self.itos.items()}
        self.vocab_size = len(vocab)
        self._lut = None  # lazily built numpy lookup table

    # --- fast encode/decode -----------------------------------------------
    def _build_lut(self) -> np.ndarray:
        """uint16 table of size (max_code_point+1,) mapping ord(ch) -> id.

        Unknown code points map to UNK_ID (which is the BOS id, index 0); the
        encode path filters those out so they are dropped, not substituted.
        """
        max_cp = max(ord(c) for c in self.stoi) if self.stoi else 0
        lut = np.zeros(max_cp + 1, dtype=np.uint16)   # 0 = unknown (dropped)
        for ch, i in self.stoi.items():
            lut[ord(ch)] = i + 1                        # shift by 1: 0 means "unknown"
        self._lut = lut
        return lut

    def encode(self, text: str) -> list[int]:
        lut = self._lut if self._lut is not None else self._build_lut()
        cp = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
        if cp.size == 0:
            return []
        valid = cp <= (len(lut) - 1)
        mapped = lut[cp[valid]].astype(np.int64) - 1    # undo the +1 shift
        return mapped[mapped >= 0].tolist()

    def encode_array(self, text: str) -> np.ndarray:
        """Same as encode() but returns a numpy array (what training wants)."""
        lut = self._lut if self._lut is not None else self._build_lut()
        cp = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
        if cp.size == 0:
            return np.zeros(0, dtype=np.uint16)
        valid = cp <= (len(lut) - 1)
        mapped = lut[cp[valid]].astype(np.int32) - 1
        return mapped[mapped >= 0].astype(np.uint16)

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos)

    # --- properties --------------------------------------------------------
    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_CHAR]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_CHAR]

    @property
    def end_id(self) -> int:
        return self.stoi[END_CHAR]

    @property
    def stop_ids(self) -> set[int]:
        return {self.eos_id, self.end_id}

    # --- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": {str(k): v for k, v in self.itos.items()}}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> Tokenizer:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        itos = {int(k): v for k, v in data["itos"].items()}
        obj = cls.__new__(cls)
        obj.itos = itos
        obj.stoi = {ch: i for i, ch in itos.items()}
        obj.vocab_size = len(itos)
        obj._lut = None
        return obj


def build_from_text(text: str) -> Tokenizer:
    return Tokenizer(text)


# --- chat formatting -------------------------------------------------------
# The model is trained on this exact template, so inference must use it too.
USER_PREFIX = "User: "
BOT_PREFIX = "Mithra: "


def format_conversation(turns: list[tuple[str, str]]) -> str:
    """Render a conversation as one training string.

    turns: list of (user_message, bot_message) pairs
    """
    parts = [BOS_CHAR]
    for user, bot in turns:
        parts.append(f"{USER_PREFIX}{user.strip()}\n{BOT_PREFIX}{bot.strip()}{EOS_CHAR}\n")
    parts.append(END_CHAR)
    return "".join(parts)


def format_prompt(user_message: str) -> str:
    """The prefix the model must complete during chat."""
    return f"{BOS_CHAR}{USER_PREFIX}{user_message.strip()}\n{BOT_PREFIX}"


def format_history(history: list[dict]) -> str:
    """Render prior chat turns + the open user turn (assistant replies closed)."""
    parts = [BOS_CHAR]
    for msg in history:
        if msg["role"] == "user":
            parts.append(f"{USER_PREFIX}{msg['content'].strip()}\n{BOT_PREFIX}")
        elif msg["role"] == "assistant":
            parts.append(f"{msg['content'].strip()}{EOS_CHAR}\n")
    return "".join(parts)
