#!/usr/bin/env bash
set -u
cd /root/voice-agent
mkdir -p logs
for name in maya asr; do
  pidfile="logs/$name.pid"
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  fi
done
rm -f logs/maya.log logs/asr.log
setsid nohup /root/voice-agent/start_maya.sh </dev/null >logs/maya.log 2>&1 &
echo $! > logs/maya.pid
setsid nohup /root/voice-agent/start_asr.sh </dev/null >logs/asr.log 2>&1 &
echo $! > logs/asr.pid
sleep 5
echo STARTED
cat logs/maya.pid logs/asr.pid
echo GPU
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
