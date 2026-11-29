#!/usr/bin/env bash
set -u
echo DATE=$(date)
echo PIDS
for f in orchestrator maya asr cloudflared; do
  if [ -f /root/voice-agent/logs/$f.pid ]; then
    p=$(cat /root/voice-agent/logs/$f.pid)
    if kill -0 "$p" 2>/dev/null; then echo "$f $p ALIVE"; else echo "$f $p DEAD"; fi
  else
    echo "$f NO_PIDFILE"
  fi
done
url=$(grep -oE 'https://[^ ]+\.trycloudflare\.com' /root/voice-agent/logs/cloudflared.log | head -n 1)
echo URL=$url
echo LOCAL_HEALTH=$(curl -s --max-time 5 http://127.0.0.1:9000/health)
echo PUBLIC_HEALTH=$(curl -s --max-time 10 "$url/health")
echo ORCH_TAIL
tail -n 45 /root/voice-agent/logs/orchestrator.log
echo CLOUDFLARED_TAIL
tail -n 35 /root/voice-agent/logs/cloudflared.log
