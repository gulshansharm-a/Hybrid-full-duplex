#!/usr/bin/env bash
set -euo pipefail
cd /root/voice-agent
exec /root/voice-agent/venvs/maya/bin/python -m maya3.server \
  --ckpt /root/voice-agent/models/maya2-native \
  --host 127.0.0.1 \
  --port 8080 \
  --max-seats 1
