#!/usr/bin/env bash
# Bangun demo statis (GitHub Pages) ke folder output (default: _site/).
#   1. ekspor model.pt → web/model/model.onnx + model.json (Grad-CAM di dalam graph, cek paritas)
#   2. vendor ONNX Runtime Web dari npm (tanpa CDN pihak ketiga saat runtime)
#   3. salin web/ (tanpa file pengembangan) ke output
# Model diambil dari --model / KATARAK_MODEL_PATH / KATARAK_MODEL_URL+KATARAK_MODEL_SHA256.
# Butuh: pip install -e ".[export]", npm.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-_site}"
ORT_WEB_VERSION="${ORT_WEB_VERSION:-1.31.1}"
MODEL_ARG=()
[[ $# -ge 1 ]] && MODEL_ARG=(--model "$1")

katarak export-onnx "${MODEL_ARG[@]}" --output web/model

if [[ ! -f "web/vendor/ort/.version" || "$(cat web/vendor/ort/.version)" != "$ORT_WEB_VERSION" ]]; then
  tmp="$(mktemp -d)"
  (cd "$tmp" && npm pack "onnxruntime-web@${ORT_WEB_VERSION}" --silent >/dev/null)
  tar -xzf "$tmp"/onnxruntime-web-*.tgz -C "$tmp"
  rm -rf web/vendor/ort && mkdir -p web/vendor/ort
  cp "$tmp"/package/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} \
     web/vendor/ort/
  cp "$tmp"/package/LICENSE web/vendor/ort/LICENSE 2>/dev/null || true
  echo "$ORT_WEB_VERSION" > web/vendor/ort/.version
  rm -rf "$tmp"
fi

rm -rf "$OUT" && mkdir -p "$OUT"
cp -r web/index.html web/css web/js web/examples web/model web/vendor "$OUT"/
touch "$OUT/.nojekyll"
du -sh "$OUT"
