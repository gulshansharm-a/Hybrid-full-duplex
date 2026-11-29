import base64
import json
import time
from websockets.sync.client import connect

with connect("ws://127.0.0.1:8765", open_timeout=10) as ws:
    ws.send(json.dumps({"type": "reset"}))
    time.sleep(0.3)
    ws.send(json.dumps({"type": "user_text", "text": "hi who are you"}))
    start = time.time()
    events = []
    audio = []
    sr = None
    order = []
    while True:
        msg = json.loads(ws.recv(timeout=120))
        kind = msg.get("type")
        order.append(kind)
        if kind == "tts_audio":
            sr = msg.get("sr") or sr
            audio.append(base64.b64decode(msg.get("pcm", "")))
        elif kind in ("bot_end", "tts_audio_end", "error"):
            events.append((kind, round(time.time() - start, 2), msg.get("text", "")))
        if kind == "tts_audio_end":
            break
    total = sum(len(x) for x in audio)
    duration = total / 2 / sr if sr else 0
    print(json.dumps({
        "events": events,
        "order_tail": order[-8:],
        "audio_chunks": len(audio),
        "audio_bytes": total,
        "sample_rate": sr,
        "audio_seconds": round(duration, 2),
        "wall_seconds": round(time.time() - start, 2),
        "first_audio_index": order.index("tts_audio") if "tts_audio" in order else None,
        "bot_end_index": order.index("bot_end") if "bot_end" in order else None,
    }, ensure_ascii=False))
