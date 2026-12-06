#!/usr/bin/env bash
# Stream a trusted, same-host-layout snapshot to stdout. Never save it to the live disk.
set -euo pipefail
base=/root/Hybrid-full-duplex
cd "$base"
[[ ! -t 1 ]] || { printf 'Redirect this stream to a backup or a new VPS.\n' >&2; exit 1; }
runtime=(
  venvs/maya venvs/maya-compat indicconformer-realtime-asr/.venv
  models/gemma-4-12b-qat-w4a16-ct models/maya2-native models/mimi models/speaker-encoder
  models/indicconformer-pinned models/silero-pinned models/audio-dsp
)
python_dir=$(readlink -f /root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu)
[[ -x "$python_dir/bin/python3.11" ]]
for path in "${runtime[@]}"; do [[ -d "$path" ]] || { printf 'Missing %s\n' "$path" >&2; exit 1; }; done
# Include the live working-tree code, not just HEAD. Local credentials, logs,
# caches and the git directory are never included.
{
  git ls-files -z | while IFS= read -r -d '' path; do
    [[ -f "$path" && ! -L "$path" ]] || continue
    printf '%s\0' "${base#/}/$path"
  done
  for path in export_runtime.sh start_restored.sh upload_runtime.py restore_runtime.py MIGRATION.md "${runtime[@]}"; do
    printf '%s\0' "${base#/}/$path"
  done
  printf '%s\0' "${python_dir#/}" root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu usr/local/bin/cloudflared
} | nice -n 19 ionice -c 3 tar -C / --create --file=- --null \
  --exclude=.git --exclude=.cache --exclude=.secrets --exclude=__pycache__ --exclude='*.pyc' \
  --exclude=.netrc --exclude=pip.conf --exclude=.ssh \
  --exclude='*.incomplete' --exclude='*.token' --exclude=.env --exclude='.env.*' \
  --exclude='*hf_token*' --exclude='*agent_api_key*' --exclude=logs --files-from=-
