import os
import time

import paramiko

remote = r'''
import json
import os
import subprocess
import threading
import time
import urllib.request

base = "http://127.0.0.1:5000"
cid = "6b08d33efc44938ca4ed9cd1"
pid = int(subprocess.check_output(["pgrep", "-f", "llama-server -m /root/spbooksAi/models/qwen3.5-2b-Q4_K_M.gguf"]).split()[0])
hz = os.sysconf("SC_CLK_TCK")
started = time.monotonic()
first_token = [None]

def read_cpu():
    with open("/proc/stat") as f:
        parts = f.readline().split()[1:]
    idle = int(parts[3]) + int(parts[4])
    total = sum(int(v) for v in parts)
    with open("/proc/%d/stat" % pid) as f:
        fields = f.read().rsplit(") ", 1)[1].split()
    return total, idle, int(fields[11]) + int(fields[12])

samples = []
stop = threading.Event()

def monitor():
    prev = read_cpu()
    prev_t = time.monotonic()
    while not stop.is_set():
        time.sleep(0.5)
        cur = read_cpu()
        now = time.monotonic()
        dt = total_delta = cur[0] - prev[0]
        idle_delta = cur[1] - prev[1]
        proc_delta = cur[2] - prev[2]
        interval = now - prev_t
        if dt > 0 and interval > 0:
            samples.append(((1 - idle_delta / total_delta) * 100, proc_delta / hz / interval * 100))
        prev, prev_t = cur, now

threading.Thread(target=monitor, daemon=True).start()
payload = json.dumps({"message": "Is PDF ka short summary do with important points", "chapterId": cid}).encode()
req = urllib.request.Request(base + "/api/ai/chat/stream", data=payload, headers={"Content-Type": "application/json"}, method="POST")
answer = ""
pdf_count = 0
error = ""
with urllib.request.urlopen(req, timeout=300) as response:
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = json.loads(line[5:].strip())
        if data.get("token"):
            if first_token[0] is None:
                first_token[0] = time.monotonic() - started
            answer += data["token"]
        if data.get("pdfCount") is not None:
            pdf_count = data["pdfCount"]
        if data.get("error"):
            error = data["error"]
stop.set()
elapsed = time.monotonic() - started
print("first_token_sec=", round(first_token[0] or 0, 2))
print("elapsed_sec=", round(elapsed, 2))
print("answer_chars=", len(answer))
print("pdfCount=", pdf_count)
print("error=", error)
if samples:
    print("system_busy_avg=", round(sum(s[0] for s in samples) / len(samples), 1))
    print("llama_cores_avg=", round(sum(s[1] for s in samples) / len(samples) / 100, 2))
    print("llama_cores_peak=", round(max(s[1] for s in samples) / 100, 2))
print("answer_start=", answer[:700].replace("\n", " | "))
'''

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('165.99.223.79', port=3052, username='root',
               password=os.environ['DEPLOY_PASS'], timeout=30,
               look_for_keys=False, allow_agent=False)
sftp = client.open_sftp()
with sftp.open('/tmp/spbooks_stream_test.py', 'w') as fh:
    fh.write(remote)
sftp.close()
stdin, stdout, stderr = client.exec_command('python3 /tmp/spbooks_stream_test.py', timeout=400)
print(stdout.read().decode())
error = stderr.read().decode()
if error.strip():
    print('ERR:', error)
client.close()
