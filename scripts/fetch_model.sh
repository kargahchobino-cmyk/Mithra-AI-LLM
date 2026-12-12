#!/usr/bin/env bash
# Download the latest trained Mithra checkpoint from GitHub Releases.
#
#   ./scripts/fetch_model.sh                    # latest release
#   ./scripts/fetch_model.sh model-42           # a specific tag
#   REPO=you/fork ./scripts/fetch_model.sh
set -euo pipefail

REPO="${REPO:-kargahchobino-cmyk/Mithra-AI-LLM}"
TAG="${1:-latest}"
DEST="${DEST:-checkpoints}"

if [ "$TAG" = "latest" ]; then
  BASE="https://github.com/${REPO}/releases/latest/download"
else
  BASE="https://github.com/${REPO}/releases/download/${TAG}"
fi

mkdir -p "$DEST"
echo "Fetching Mithra checkpoint from ${REPO} (${TAG})..."

for f in model.pt tokenizer.json config.json; do
  if ! curl -fsSL -o "${DEST}/${f}" "${BASE}/${f}"; then
    echo "  ✗ ${f} not found at ${BASE}/${f}" >&2
    exit 1
  fi
  echo "  ✓ ${DEST}/${f}"
done

echo "Done. Try: python chat.py"
