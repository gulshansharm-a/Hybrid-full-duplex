#!/usr/bin/env bash
set -u
bash /root/voice-agent/restart_orchestrator.sh > /root/voice-agent/logs/restart_verify.log 2>&1
bash /root/voice-agent/smoke_test.sh > /root/voice-agent/logs/verify_smoke_full.log 2>&1 || true
grep -v '"type":"tts.audio"' /root/voice-agent/logs/verify_smoke_full.log | head -n 30
