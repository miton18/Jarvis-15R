#!/usr/bin/env bash
# Télécharge LFM2.5-1.2B (GGUF Q4_K_M) + tokenizer, convertit en .bin JARV.
# Usage : ./scripts/fetch_model.sh [dir_sortie]   (défaut: ./model)
set -euo pipefail
OUT="${1:-./model}"
mkdir -p "$OUT"

REPO="lmstudio-community/LFM2.5-1.2B-GGUF"
GGUF="LFM2.5-1.2B-Q4_K_M.gguf"
BASE="https://huggingface.co/$REPO/resolve/main"

echo "== téléchargement du modèle (~800 Mo)"
curl -sSL --retry 3 -o "$OUT/model.gguf" "$BASE/$GGUF"

echo "== téléchargement du tokenizer"
curl -sSL --retry 3 -o "$OUT/tokenizer.json" \
  "https://huggingface.co/LiquidAI/LFM2.5-1.2B/resolve/main/tokenizer.json"

echo "== conversion GGUF -> .bin (Q4 maison)"
cargo run --release --bin convert -- "$OUT/model.gguf" "$OUT/model.bin"

echo "== config extraite: $OUT/model.bin.json"
echo "Terminé. Lancer le chat: cargo run --release --features llm --bin chat -- $OUT/model.bin $OUT/tokenizer.json $OUT/model.bin.json"
