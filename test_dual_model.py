import json
import time
import urllib.request

chapter_id = '6b08d33efc44938ca4ed9cd1'
for model in ('2b', '4b'):
    payload = {
        'message': 'Is PDF ka naam kya hai? Sirf PDF ke text se jawab do.',
        'chapterId': chapter_id,
        'pdfId': '6b08d33efc44938ca4ed9cd0',
        'model': model,
    }
    req = urllib.request.Request(
        'http://165.99.223.79:5000/api/ai/chat/stream',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'Origin': 'http://165.99.223.79'},
    )
    start = time.time()
    first = None
    answer = ''
    used_model = ''
    with urllib.request.urlopen(req, timeout=900) as response:
        for raw in response:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            data = json.loads(line[5:].strip())
            if data.get('token'):
                if first is None:
                    first = time.time() - start
                answer += data['token']
            used_model = data.get('model') or used_model
    print(model, 'used', used_model, 'first', round(first or 0, 2), 'total', round(time.time() - start, 2), 'chars', len(answer))
    print('answer', answer[:400].replace('\n', ' '))
