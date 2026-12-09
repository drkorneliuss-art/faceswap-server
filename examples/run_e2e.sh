#!/usr/bin/env bash
# Полный пример end-to-end на этой машине (CPU или GPU):
#   1) CLI: видео + фото -> out_cli.mp4
#   2) API: запускает uvicorn, POST /api/swap через curl, опрашивает статус, скачивает результат
# Использование: examples/run_e2e.sh путь/к/video.mp4 путь/к/face.jpg [папка_результатов]
#   SKIP_CLI=1 — пропустить шаг CLI; PORT=8765 — порт временного сервера
set -euo pipefail
cd "$(dirname "$0")/.."
VIDEO=${1:?видео}; FACE=${2:?фото}; OUT=${3:-e2e-run}; PORT=${PORT:-8765}
PY=${PYTHON:-python}
mkdir -p "$OUT"
[[ -f models/inswapper_128.onnx ]] || scripts/download_models.sh

has_audio() { ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$1" | head -1; }

if [[ "${SKIP_CLI:-0}" != "1" ]]; then
  echo "== CLI =="
  t=$(date +%s)
  $PY -m app.cli --video "$VIDEO" --face "$FACE" --out "$OUT/out_cli.mp4"
  echo "CLI: $(( $(date +%s) - t )) с, $(du -h "$OUT/out_cli.mp4" | cut -f1), звук: $(has_audio "$OUT/out_cli.mp4" || echo нет)"
fi

echo "== API =="
FS_DATA_DIR="$OUT/server-data" $PY -m uvicorn app.main:app --port "$PORT" --no-access-log > "$OUT/server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -fs "localhost:$PORT/api/health" >/dev/null && break; sleep 1; done
curl -fs "localhost:$PORT/api/health"; echo
AUTH=(); [[ -n "${FS_API_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $FS_API_TOKEN")
t=$(date +%s)
RESP=$(curl -fs "${AUTH[@]}" -F "video=@$VIDEO" -F "face=@$FACE" -F consent=true -F mode=all "localhost:$PORT/api/swap")
echo "$RESP"
JID=$(echo "$RESP" | $PY -c 'import sys,json;print(json.load(sys.stdin)["id"])')
while true; do
  S=$(curl -fs "${AUTH[@]}" "localhost:$PORT/api/jobs/$JID")
  ST=$(echo "$S" | $PY -c 'import sys,json;j=json.load(sys.stdin);print(j["status"], round(j["progress"]*100))')
  printf '\r%s%%   ' "$ST"
  case "$ST" in done*) break;; error*) echo; echo "$S"; exit 1;; esac
  sleep 2
done
echo
echo "$S"
curl -fs "${AUTH[@]}" -o "$OUT/out_api.mp4" "localhost:$PORT/api/jobs/$JID/result"
echo "API: $(( $(date +%s) - t )) с (вкл. загрузку моделей), $(du -h "$OUT/out_api.mp4" | cut -f1), звук: $(has_audio "$OUT/out_api.mp4" || echo нет)"
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,duration -of compact "$OUT/out_api.mp4"
