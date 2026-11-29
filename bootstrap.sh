#!/usr/bin/env bash
set -euo pipefail

BASE=/root/voice-agent
mkdir -p "$BASE/venvs" "$BASE/models" "$BASE/logs"
cd "$BASE"

echo "[bootstrap] installing orchestrator deps"
python3 -m pip install -U "vllm==0.31.0" fastapi "uvicorn[standard]" websockets scipy numpy soundfile librosa

echo "[bootstrap] installing maya venv"
python3 -m venv "$BASE/venvs/maya"
"$BASE/venvs/maya/bin/pip" install -U pip setuptools wheel
"$BASE/venvs/maya/bin/pip" install "maya3[server] @ git+https://github.com/MayaResearch/maya2-native" --extra-index-url https://download.pytorch.org/whl/cu128

echo "[bootstrap] downloading models"
export HF_TOKEN="$(cat $BASE/.secrets/hf_token)"
export HF_HUB_ENABLE_HF_TRANSFER=1
hf download google/gemma-4-12B-it-qat-w4a16-ct --local-dir "$BASE/models/gemma-4-12b-qat-w4a16-ct"
hf download maya-research/maya2-native --local-dir "$BASE/models/maya2-native"

echo "[bootstrap] installing official ASR service"
cd "$BASE/indicconformer-realtime-asr"
uv python install 3.11
uv sync --frozen --extra official-gpu --no-group dev
uv run python scripts/download_model.py \
  --repository ai4bharat/indic-conformer-600m-multilingual \
  --revision e9b71b369c048e2c6b634d4c131061c34e441179 \
  --token-file "$BASE/.secrets/hf_token" \
  --output-dir "$BASE/models/indicconformer"

echo "[bootstrap] BOOTSTRAP_DONE"
