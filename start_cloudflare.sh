#!/usr/bin/env bash
set -u
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -L --fail https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi
if [ -f /root/voice-agent/logs/cloudflared.pid ]; then
  old_pid=$(cat /root/voice-agent/logs/cloudflared.pid)
  if kill -0 "$old_pid" 2>/dev/null; then
    kill "$old_pid" 2>/dev/null || true
    sleep 2
  fi
fi
setsid nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:9000 > /root/voice-agent/logs/cloudflared.log 2>&1 < /dev/null &
echo $! > /root/voice-agent/logs/cloudflared.pid
sleep 10
url=$(grep -oE 'https://[^ ]+\.trycloudflare\.com' /root/voice-agent/logs/cloudflared.log | head -n 1)
echo "URL=$url"
if [ -n "$url" ]; then
  echo "HEALTH=$(curl -s --max-time 10 "$url/health")"
fi
