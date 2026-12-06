#!/usr/bin/env bash
set -euo pipefail
BASE="${VANI_BASE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "$BASE"
export GEMMA_MODEL="$BASE"/models/gemma-4-12b-qat-w4a16-ct
# Reserve headroom for the ASR and Maya CUDA workloads on a shared 24 GiB GPU.
export VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.43}"
export VLLM_MAX_LEN="${VLLM_MAX_LEN:-2048}"
export VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-2}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export ASR_WS=ws://127.0.0.1:8000/v1/realtime/native
export MAYA_WS=ws://127.0.0.1:8080/v1/tts/stream
export MAYA_HTTP=http://127.0.0.1:8080
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-9000}"
export AGENT_API_KEY="${AGENT_API_KEY:-$(cat "$BASE/.secrets/agent_api_key")}"
entry="$BASE/main.py"
[[ -f "$entry" ]] || entry="$BASE/app/main.py"
python="${VANI_ORCHESTRATOR_PYTHON:-$BASE/venvs/orchestrator/bin/python}"
[[ -x "$python" ]] || python=python3
exec "$python" "$entry"
