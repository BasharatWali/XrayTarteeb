#!/usr/bin/env bash
# Assemble a Hugging Face Space folder from this repo.
#   deploy/huggingface/build_space.sh [OUT_DIR] [EXAMPLE_IMAGES...]
# Then upload (a plain git push is rejected because the example images are binary):
#   hf upload <user>/XrayTarteeb OUT_DIR . --repo-type space
# Works on CPU or ZeroGPU hardware (app.py detects ZeroGPU).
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
