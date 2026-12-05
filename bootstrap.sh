#!/usr/bin/env bash
set -euo pipefail

BASE="${VANI_BASE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
TOKEN_FILE="${HF_TOKEN_FILE:-$BASE/.secrets/hf_token}"
VLLM_PACKAGE="${VLLM_PACKAGE:-vllm==0.31.0}"
: "${UV_TORCH_BACKEND:=auto}"
command -v uv >/dev/null || { echo 'Install uv before running bootstrap.' >&2; exit 1; }
[[ -r "$TOKEN_FILE" ]] || { echo 'Set HF_TOKEN_FILE to a private file with an approved Hugging Face read token.' >&2; exit 1; }
# Resolve the token path before changing working directories.
TOKEN_FILE="$(realpath "$TOKEN_FILE")"
mkdir -p "$BASE/venvs" "$BASE/models" "$BASE/logs"
cd "$BASE"

echo "[bootstrap] installing orchestrator deps"
uv python install 3.11
[[ -x "$BASE/venvs/orchestrator/bin/python" ]] || uv venv --python 3.11 "$BASE/venvs/orchestrator"
uv pip install --python "$BASE/venvs/orchestrator/bin/python" --torch-backend "$UV_TORCH_BACKEND" \
  "$VLLM_PACKAGE" fastapi 'uvicorn[standard]' websockets httpx python-multipart 'av>=14,<19'

echo "[bootstrap] installing maya venv"
[[ -x "$BASE/venvs/maya/bin/python" ]] || uv venv --python 3.11 "$BASE/venvs/maya"
uv pip install --python "$BASE/venvs/maya/bin/python" --torch-backend cu128 \
  'maya3[server] @ git+https://github.com/MayaResearch/maya2-native' huggingface-hub

echo "[bootstrap] downloading models"
HF="$BASE/venvs/maya/bin/hf"
"$HF" download google/gemma-4-12B-it-qat-w4a16-ct --local-dir "$BASE/models/gemma-4-12b-qat-w4a16-ct"
"$HF" download maya-research/maya2-native --local-dir "$BASE/models/maya2-native"
"$HF" download kyutai/mimi config.json preprocessor_config.json model.safetensors --local-dir "$BASE/models/mimi"
"$HF" download speechbrain/spkrec-ecapa-voxceleb --include '*.ckpt' --include '*.yaml' --include '*.txt' \
  --local-dir "$BASE/models/speaker-encoder"

echo "[bootstrap] installing official ASR service"
cd "$BASE/indicconformer-realtime-asr"
uv sync --frozen --extra official-gpu --no-group dev
"$BASE/indicconformer-realtime-asr/.venv/bin/python" -m scripts.download_vad_model --output-dir "$BASE/models/silero"
"$BASE/indicconformer-realtime-asr/.venv/bin/python" -m scripts.download_model \
  --repository ai4bharat/indic-conformer-600m-multilingual \
  --revision e9b71b369c048e2c6b634d4c131061c34e441179 \
  --token-file "$TOKEN_FILE" \
  --output-dir "$BASE/models/indicconformer"

echo "[bootstrap] BOOTSTRAP_DONE"
