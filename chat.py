"""Interactive terminal chat with Mithra.

    python chat.py
    python chat.py --temperature 0.9 --tokens 200
"""

from __future__ import annotations

import argparse

from mithra.generate import chat_multi_turn, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    model, tok, device = load_model()
    print(f"Loaded {model}")
    print("Chat with Mithra (type 'quit' to exit)\n")

    history: list[dict] = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit"}:
            break

        history.append({"role": "user", "content": user})
        reply = chat_multi_turn(
            model,
            tok,
            history,
            device=device,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"Mithra: {reply}\n")
        history.append({"role": "assistant", "content": reply})

        # Keep the context inside the model's window.
        if len(history) > 8:
            history = history[-8:]


if __name__ == "__main__":
    main()
