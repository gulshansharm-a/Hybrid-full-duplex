#!/usr/bin/env bash
set -u
echo PIDS
for name in orchestrator maya asr; do
  pidfile="/root/voice-agent/logs/$name.pid"
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "$name $pid alive"
    else
      echo "$name $pid dead"
    fi
  else
    echo "$name no-pidfile"
  fi
done
echo PROCS
ps -eo pid,ppid,cmd | grep -E "maya3.server|uvicorn app.main:app|/root/voice-agent/app/main.py" | grep -v grep || true
echo MAYA_LOG
tail -n 40 /root/voice-agent/logs/maya.log 2>/dev/null || true
echo ASR_LOG
tail -n 40 /root/voice-agent/logs/asr.log 2>/dev/null || true
echo GPU
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo HEALTH
curl -sS -m 3 http://127.0.0.1:9000/health || true
echo MAYA_HEALTH
curl -sS -m 3 http://127.0.0.1:8080/health || true
echo ASR_READY
curl -sS -m 3 http://127.0.0.1:8000/health/ready || true
