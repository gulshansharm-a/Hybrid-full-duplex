#!/usr/bin/env bash
set -u
url=$(grep -oE 'https://[^ ]+\.trycloudflare\.com' /root/voice-agent/logs/cloudflared.log | head -n 1)
pid=$(cat /root/voice-agent/logs/cloudflared.pid)
echo "PID=$pid"
if kill -0 "$pid" 2>/dev/null; then
  echo ALIVE
else
  echo DEAD
fi
echo "URL=$url"
curl -s --max-time 10 "$url/health"
