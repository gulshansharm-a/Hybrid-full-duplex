#!/usr/bin/env bash
set -euo pipefail
BASE="${VANI_BASE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "$BASE"
export HF_HUB_OFFLINE=1
export MAYA3_MIMI_DIR="$BASE/models/mimi"
export MAYA3_ECAPA_DIR="$BASE/models/speaker-encoder"
exec "$BASE"/venvs/maya/bin/python -m maya3.server \
  --ckpt "$BASE"/models/maya2-native \
  --host 127.0.0.1 \
  --port 8080 \
  --max-seats 1
