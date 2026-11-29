import json
import time
import urllib.request

url = 'http://165.99.223.79:5000/api/ai/chat/stream'
payload = {
    'message': 'Write a very detailed explanation of the main ideas in the PDFs. Keep writing until you have covered the topic thoroughly.',
    'history': [],
}
data = json.dumps(payload).encode()
req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json', 'Origin': 'http://165.99.223.79'})
start = time.time()
first = None
chunks = 0
text = ''
with urllib.request.urlopen(req, timeout=900) as response:
    print('HTTP', response.status, response.headers.get('Content-Type'))
    for raw in response:
        line = raw.decode('utf-8', 'replace').strip()
        if not line.startswith('data: '):
            continue
        token = json.loads(line[6:]).get('token', '')
        if token:
            if first is None:
                first = time.time() - start
            chunks += 1
            text += token
print('first_token_sec', round(first or 0, 2))
print('total_sec', round(time.time() - start, 2))
print('chunks', chunks)
print('chars', len(text))
print('words', len(text.split()))
print('preview', text[:300].replace('\n', ' '))
print('tail', text[-300:].replace('\n', ' '))
