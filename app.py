"""Web chat UI for Mithra.

    python app.py                 # serves on http://0.0.0.0:8000
    PORT=9000 python app.py

Loads ./checkpoints/model.pt once, then serves the chat UI in static/.
"""

from __future__ import annotations

import os
import threading

import torch
from flask import Flask, jsonify, request, send_from_directory

from mithra.generate import chat_multi_turn, load_model

# CPU inference: use all cores, allow intra-op parallelism.
torch.set_num_threads(min(os.cpu_count() or 1, 8))

app = Flask(__name__, static_folder="static", static_url_path="")

_lock = threading.Lock()
MODEL = TOK = DEVICE = None


def get_model():
    global MODEL, TOK, DEVICE
    if MODEL is None:
        MODEL, TOK, DEVICE = load_model()
    return MODEL, TOK, DEVICE


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/health")
def health():
    try:
        model, _, _ = get_model()
        return jsonify(ok=True, params=model.num_params(), arch=repr(model))
    except (OSError, RuntimeError, KeyError) as e:  # checkpoint missing / broken
        return jsonify(ok=False, error=str(e)), 503


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True, silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify(error="empty message"), 400

    history = (data.get("history") or [])[-8:]
    history.append({"role": "user", "content": message})

    try:
        model, tok, device = get_model()
    except (OSError, RuntimeError, KeyError) as e:
        return jsonify(error=f"model not loaded: {e}"), 503

    with _lock:  # one generation at a time keeps CPU timing stable
        reply = chat_multi_turn(
            model,
            tok,
            history,
            device=device,
            max_new_tokens=int(data.get("max_tokens", 200)),
            temperature=float(data.get("temperature", 0.85)),
            top_k=int(data.get("top_k", 40)),
        )
    return jsonify(reply=reply)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
