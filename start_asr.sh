#!/usr/bin/env bash
set -euo pipefail
cd /root/voice-agent/indicconformer-realtime-asr

ASR_VENV_SITE=/root/voice-agent/indicconformer-realtime-asr/.venv/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
for d in "$ASR_VENV_SITE"/nvidia/*/lib; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"
done

export ASR_ENVIRONMENT=development
export ASR_ENGINE=official
export ASR_HOST=127.0.0.1
export ASR_PORT=8000
export ASR_MODEL_DIR=/root/voice-agent/models/indicconformer
export ASR_MODEL_REPO_ID=ai4bharat/indic-conformer-600m-multilingual
export ASR_MODEL_REVISION=e9b71b369c048e2c6b634d4c131061c34e441179
export ASR_MODEL_MANIFEST=/root/voice-agent/models/indicconformer/model-manifest.json
export ASR_OFFLINE=true
export ASR_REQUIRE_CUDA=true
export ASR_VAD_PROVIDER=webrtc
export ASR_VAD_SPEECH_END_MS=500
export ASR_VAD_WEBRTC_MODE=1

exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
