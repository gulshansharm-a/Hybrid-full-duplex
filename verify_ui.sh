#!/usr/bin/env bash
set -u
python3 -m py_compile /root/voice-agent/app/main.py || exit 1
bash /root/voice-agent/restart_orchestrator.sh > /root/voice-agent/logs/ui_restart.log 2>&1 || { tail -n 40 /root/voice-agent/logs/ui_restart.log; exit 1; }
echo LOCAL_UI=$(curl -s -o /root/voice-agent/logs/ui.html -w '%{http_code} %{size_download}' http://127.0.0.1:9000/)
grep -o '<title>[^<]*</title>' /root/voice-agent/logs/ui.html
url=$(grep -oE 'https://[^ ]+\.trycloudflare\.com' /root/voice-agent/logs/cloudflared.log | head -n 1)
echo PUBLIC_UI=$(curl -s -o /root/voice-agent/logs/ui_public.html -w '%{http_code} %{size_download}' "$url/")
grep -o '<title>[^<]*</title>' /root/voice-agent/logs/ui_public.html
echo HEALTH=$(curl -s "$url/health")
