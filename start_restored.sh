#!/usr/bin/env bash
set -euo pipefail
base=/root/Hybrid-full-duplex
cd "$base"
export VANI_BASE="$base" CC=/usr/bin/gcc CXX=/usr/bin/g++ HF_HUB_OFFLINE=1
export VANI_ORCHESTRATOR_PYTHON="$base/venvs/maya/bin/python"
export ASR_MODEL_DIR="$base/models/indicconformer-pinned"
export ASR_VAD_MODEL_PATH="$base/models/silero-pinned/silero_vad.onnx"
if [[ "${1:-}" != --check && "${1:-}" != "" ]]; then exit 2; fi
for command in curl nvidia-smi setsid "$CC" "$CXX"; do command -v "$command" >/dev/null; done
[[ -x /usr/local/bin/cloudflared ]]
[[ -r "$ASR_MODEL_DIR/model-manifest.json" && -r "$ASR_VAD_MODEL_PATH" ]]
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$VANI_ORCHESTRATOR_PYTHON" -c 'from ctypes import CDLL; from audio_frontend import APM_PATH; CDLL(str(APM_PATH)); import av, httpx, vllm, maya3'
indicconformer-realtime-asr/.venv/bin/python -c 'import onnxruntime; assert "CUDAExecutionProvider" in onnxruntime.get_available_providers()'
[[ "${1:-}" != --check ]] || exit 0
for port in 8000 8080 9000; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    printf 'Port %s is already in use; existing services were not changed.\n' "$port" >&2
    exit 1
  fi
done
umask 077
mkdir -p logs .secrets
if [[ ! -s .secrets/agent_api_key ]]; then
  "$VANI_ORCHESTRATOR_PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))' > .secrets/agent_api_key
fi
setsid bash start_orchestrator.sh </dev/null >logs/orchestrator-restored.log 2>&1 &
wait_ready() {
  local url=$1 i
  for ((i=0; i<100; i++)); do
    if curl -fs --max-time 3 "$url" >/dev/null; then return 0; fi
    sleep 2
  done
  printf 'Timed out waiting for %s. See %s/logs.\n' "$url" "$base" >&2
  return 1
}
wait_ready http://127.0.0.1:9000/health
setsid bash start_asr.sh </dev/null >logs/asr-restored.log 2>&1 &
setsid env PYTHONPATH="$base/venvs/maya-compat" bash start_maya.sh </dev/null >logs/maya-restored.log 2>&1 &
wait_ready http://127.0.0.1:8000/health/ready
wait_ready http://127.0.0.1:8080/health
setsid /usr/local/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:9000 </dev/null >logs/cloudflared-restored.log 2>&1 &
for ((i=0; i<45; i++)); do
  url=$(grep -m 1 -oE 'https://[a-z0-9-]+\.trycloudflare\.com' logs/cloudflared-restored.log || true)
  if [[ -n "$url" ]] && curl -fs --max-time 5 "$url/health"; then
    printf '\nURL=%s\nAgent key file: %s/.secrets/agent_api_key\n' "$url" "$base"
    exit 0
  fi
  sleep 2
done
printf 'Local services are ready. Cloudflare did not become reachable; see logs/cloudflared-restored.log.\n' >&2
exit 1
