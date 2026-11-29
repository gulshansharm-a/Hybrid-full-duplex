#!/bin/bash
printf '%s\n' "--- SLOTS ---"
curl -sS --max-time 10 http://127.0.0.1:8081/slots | head -c 400
printf '\n'
printf '%s\n' "--- SMALL CHAT ---"
curl -sS --max-time 150 -o /tmp/vsmall.json -w 'http=%{http_code} time=%{time_total}\n' -X POST http://127.0.0.1:5000/api/ai/chat -H 'Content-Type: application/json' -d '{"message":"namaste","voice":false}'
head -c 300 /tmp/vsmall.json; printf '\n'
printf '%s\n' "--- PDF CHAT ---"
curl -sS --max-time 150 -o /tmp/vpdf.json -w 'http=%{http_code} time=%{time_total}\n' -X POST http://127.0.0.1:5000/api/ai/chat -H 'Content-Type: application/json' -d '{"message":"is pdf me kya likha hai?","voice":false}'
head -c 300 /tmp/vpdf.json; printf '\n'
printf '%s\n' "--- CLOUDFLARE CHAT ---"
curl -sS --max-time 150 -o /tmp/vcf.json -w 'http=%{http_code} time=%{time_total}\n' -X POST https://sub-ide-nested-contributing.trycloudflare.com/api/ai/chat -H 'Content-Type: application/json' -d '{"message":"namaste","voice":false}'
head -c 300 /tmp/vcf.json; printf '\n'
printf '%s\n' "--- SLOTS AFTER ---"
curl -sS --max-time 10 http://127.0.0.1:8081/slots | head -c 400
printf '\n'
printf '%s\n' "--- ERRORS ---"
journalctl -u spbooks-backend -n 30 --no-pager | grep -iE 'error|timeout|traceback' | tail -10 || true
rm -f /tmp/vsmall.json /tmp/vpdf.json /tmp/vcf.json
