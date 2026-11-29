#!/usr/bin/env bash
set -u
cd /root/voice-agent
python3 -m py_compile /root/voice-agent/app/main.py || exit 1
pidfile=logs/orchestrator.pid
if [ -f "$pidfile" ]; then
  pid=$(cat "$pidfile" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
fi
rm -f logs/orchestrator.log
setsid nohup /root/voice-agent/start_orchestrator.sh </dev/null >logs/orchestrator.log 2>&1 &
echo $! > "$pidfile"
for i in $(seq 1 120); do
  if curl -fsS -m 2 http://127.0.0.1:9000/health 2>/dev/null | grep -q '"gemma":true'; then
    echo READY
    break
  fi
  sleep 2
done
echo PID
cat "$pidfile"
echo LOG
tail -n 60 logs/orchestrator.log
echo GPU
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
