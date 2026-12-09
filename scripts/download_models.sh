#!/usr/bin/env bash
# Скачивает модели в models/ (один раз, при установке). Во время работы сервер в сеть не ходит.
#   inswapper_128.onnx — зеркало на Hugging Face (оригинальный файл InsightFace, sha256 сверяется)
#   buffalo_l.zip      — официальный релиз InsightFace на GitHub (берём det_10g + w600k_r50)
# ВНИМАНИЕ: inswapper_128 и buffalo_l распространяются InsightFace только для
# некоммерческого исследовательского использования.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="${FS_MODELS_DIR:-models}"
mkdir -p "$DIR/buffalo_l"

INSWAPPER_URL="${INSWAPPER_URL:-https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx}"
INSWAPPER_SHA="e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"
BUFFALO_URL="${BUFFALO_URL:-https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip}"
BUFFALO_SHA="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"

sha() { sha256sum "$1" | cut -d' ' -f1; }

fetch() { # url dest sha
  local url=$1 dest=$2 want=$3
  if [[ -f "$dest" && "$(sha "$dest")" == "$want" ]]; then echo "✓ $dest уже есть"; return; fi
  echo "↓ $url"
  curl -fL --retry 3 -o "$dest.part" "$url"
  local got; got=$(sha "$dest.part")
  if [[ "$got" != "$want" ]]; then
    echo "✗ контрольная сумма не совпала для $dest: $got (ожидалось $want)" >&2
    rm -f "$dest.part"; exit 1
  fi
  mv "$dest.part" "$dest"; echo "✓ $dest (sha256 ок)"
}

fetch "$INSWAPPER_URL" "$DIR/inswapper_128.onnx" "$INSWAPPER_SHA"

if [[ -f "$DIR/buffalo_l/det_10g.onnx" && -f "$DIR/buffalo_l/w600k_r50.onnx" ]]; then
  echo "✓ buffalo_l уже распакован"
else
  fetch "$BUFFALO_URL" "$DIR/buffalo_l.zip" "$BUFFALO_SHA"
  python3 - "$DIR" <<'PY'
import sys, zipfile, os
d = sys.argv[1]
with zipfile.ZipFile(os.path.join(d, "buffalo_l.zip")) as z:
    for n in ("det_10g.onnx", "w600k_r50.onnx"):
        z.extract(n, os.path.join(d, "buffalo_l"))
PY
  rm -f "$DIR/buffalo_l.zip"
  echo "✓ buffalo_l: det_10g.onnx, w600k_r50.onnx"
fi
ls -la "$DIR" "$DIR/buffalo_l"
