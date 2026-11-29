import json
import time
from websockets.sync.client import connect

PROMPTS = ["hi who are you", "नमस्ते, आप कौन हैं?"]

with connect("ws://127.0.0.1:8765", open_timeout=10) as ws:
    for prompt in PROMPTS:
        ws.send(json.dumps({"type": "reset"}))
        time.sleep(0.3)
        ws.send(json.dumps({"type": "user_text", "text": prompt}))
        start = time.time()
        first_token = None
        tokens = []
        while True:
            msg = json.loads(ws.recv(timeout=120))
            kind = msg.get("type")
            if kind == "bot_token":
                if first_token is None:
                    first_token = time.time() - start
                tokens.append(msg.get("text", ""))
            elif kind == "bot_end":
                print(json.dumps({
                    "prompt": prompt,
                    "first_token_s": round(first_token or 0, 2),
                    "token_events": len(tokens),
                    "reply": msg.get("text", ""),
                }, ensure_ascii=False))
                break
            elif kind == "error":
                print(json.dumps({"prompt": prompt, "error": msg.get("text", "")}, ensure_ascii=False))
                break
