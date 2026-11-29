#!/usr/bin/env bash
set -u
url=$(grep -oE 'https://[^ ]+\.trycloudflare\.com' /root/voice-agent/logs/cloudflared.log | head -n 1)
key=$(cat /root/voice-agent/.secrets/agent_api_key)
python3 /root/voice-agent/test_client.py "wss://${url#https://}/ws/converse" /root/voice-agent/test_hi.wav hi "$key" > /root/voice-agent/logs/cloudflare_smoke.log 2>&1 || true
grep -v '"type":"tts.audio"' /root/voice-agent/logs/cloudflare_smoke.log | head -n 30
