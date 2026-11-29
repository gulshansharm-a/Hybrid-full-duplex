#!/usr/bin/env bash
set -euo pipefail
cd /root/voice-agent
export GEMMA_MODEL=/root/voice-agent/models/gemma-4-12b-qat-w4a16-ct
export VLLM_GPU_UTIL=0.48
export VLLM_MAX_LEN=2048
export VLLM_MAX_SEQS=2
export VLLM_USE_FLASHINFER_SAMPLER=0
export ASR_WS=ws://127.0.0.1:8000/v1/realtime/native
export MAYA_WS=ws://127.0.0.1:8080/v1/tts/stream
export MAYA_HTTP=http://127.0.0.1:8080
export HOST=0.0.0.0
export PORT=9000
export AGENT_API_KEY=$(cat /root/voice-agent/.secrets/agent_api_key)
exec python3 /root/voice-agent/app/main.py
