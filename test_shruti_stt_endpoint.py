import os

import paramiko

script = r'''
set -e
cd /root/spbooksAi/ServerPython
source venv/bin/activate
pip install -q numpy
python - <<'PY'
import numpy as np
from pathlib import Path
audio = np.load('/root/spbooksAi/models/shruti/shruti_test_hi.npy')
pcm = (audio * 32767.0).astype('<i2').tobytes()
Path('/tmp/shruti_test_hi.pcm').write_bytes(pcm)
print('clip_seconds=' + str(round(len(audio) / 16000, 2)))
PY
echo '--- endpoint ---'
curl -sS -X POST -H 'Content-Type: application/octet-stream' --data-binary @/tmp/shruti_test_hi.pcm http://127.0.0.1:5000/api/ai/stt
echo
'''

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('165.99.223.79', port=3052, username='root', password=os.environ['DEPLOY_PASS'], timeout=30, look_for_keys=False, allow_agent=False)
sftp = client.open_sftp()
sftp.put(
    r'C:\Users\NRIINF~1\AppData\Local\Temp\opencode\shruti_test_hi.npy',
    '/root/spbooksAi/models/shruti/shruti_test_hi.npy',
)
sftp.close()
stdin, stdout, stderr = client.exec_command('bash -s', timeout=600)
stdin.write(script)
stdin.channel.shutdown_write()
print(stdout.read().decode())
err = stderr.read().decode()
if err.strip():
    print('ERR:', err)
client.close()
