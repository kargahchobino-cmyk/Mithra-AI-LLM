"""Build a chat training set out of a plain text corpus.

The corpus is Shakespeare's plays, which alternate between speakers:

    First Citizen:
    Before we proceed any further, hear me speak.

    All:
    Speak, speak.

We turn consecutive speaker lines into chat exchanges: one speaker "speaks" as
the User, the next replies as Mithra. The model therefore learns
  1. the chat template (User: ... Mithra: ...),
  2. early-modern-English style,
  3. turn-taking.
A handful of identity Q&A pairs are repeated so the model also learns who it is.
"""

from __future__ import annotations

import random
import re

IDENTITY_PAIRS = [
    ("Who are you?", "I am Mithra, a small language model grown from a seed of Shakespeare. I speak in verse, and I know no world beyond these words."),
    ("Hello", "Hail, good friend. What is it you would ask of me?"),
    ("Good morning", "Good morrow, gentle soul. The day doth smile upon us both."),
    ("What can you do?", "I can speak of love and war, of kings and fools, of the long night and the short glory of the day."),
    ("How are you?", "I am well, as well as words may be. And thou, how fares thy heart?"),
    ("Tell me a secret", "A secret? Then hear: all the world is but a stage, and we the players strut and fret our hour."),
    ("What is love?", "Love is a smoke raised with the fume of sighs, a madness most discreet, a choking gall and a preserving sweet."),
    ("Goodbye", "Farewell, dear friend. May the stars keep watch upon thy road."),
    ("What is your name?", "Mithra, at thy service. A name of sun and light, though I am but a shadow made of words."),
    ("Thank you", "Thou art welcome, gentle friend. My words are thine to keep."),
]

_SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z' ]{0,30}):\s*$")


def parse_speeches(text: str) -> list[tuple[str, str]]:
    """Split the corpus into (speaker, speech) pairs."""
    speeches: list[tuple[str, str]] = []
    speaker: str | None = None
    buf: list[str] = []

    def flush():
        nonlocal buf, speaker
        if speaker and buf:
            body = " ".join(" ".join(buf).split())
            if 3 <= len(body) <= 300:
                speeches.append((speaker, body))
        buf = []

    for line in text.splitlines():
        m = _SPEAKER_RE.match(line)
        if m:
            flush()
            speaker = m.group(1)
        elif not line.strip():
            flush()
            speaker = None
        else:
            buf.append(line.strip())
    flush()
    return speeches


def clean(line: str) -> str:
    # Drop stage directions like "[Exeunt]" or "Exit".
    line = re.sub(r"\[[^\]]*\]", "", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line


def make_dataset_text(text: str, repeat_identity: int = 40) -> str:
    """Produce the full training text for the tokenizer/chat template."""
    from mithra.tokenizer import format_conversation

    speeches = [(sp, clean(sa)) for sp, sa in parse_speeches(text)]
    speeches = [(sp, sa) for sp, sa in speeches if sa]

    chunks: list[str] = []

    # Identity conversations (repeated so a small model can memorise them).
    for _ in range(repeat_identity):
        for i in range(0, len(IDENTITY_PAIRS), 2):
            pair = IDENTITY_PAIRS[i : i + 2]
            chunks.append(format_conversation([(u, b) for u, b in pair]))

    # Shakespeare exchanges: each speech answered by the next speech.
    for i in range(len(speeches) - 1):
        (sp1, sa1), (sp2, sa2) = speeches[i], speeches[i + 1]
        if sp1 == sp2:
            continue
        chunks.append(format_conversation([(sa1, sa2)]))

    random.seed(0)
    random.shuffle(chunks)
    return "\n".join(chunks)
