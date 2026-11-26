#!/usr/bin/env bash
# Assemble a Hugging Face Space folder from this repo.
#   deploy/huggingface/build_space.sh [OUT_DIR] [EXAMPLE_IMAGES...]
# Then: cd OUT_DIR && git init && git remote add origin https://huggingface.co/spaces/<user>/xraytarteeb
#       git add . && git commit -m "XrayTarteeb demo" && git push origin main
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$REPO/dist/hf_space}"
shift || true

rm -rf "$OUT"
mkdir -p "$OUT/examples"
cp "$HERE/app.py" "$HERE/README.md" "$HERE/requirements.txt" "$OUT/"
cp -r "$REPO/src" "$OUT/src"
find "$OUT/src" -name "__pycache__" -type d -prune -exec rm -rf {} +
rm -rf "$OUT"/src/*.egg-info
for f in "$@"; do cp "$f" "$OUT/examples/"; done
echo "Space assembled in $OUT ($(ls "$OUT/examples" | wc -l) example images)"
