import asyncio
import base64
import json
import time

import websockets

URI = "ws://127.0.0.1:8765"


async def main():
    start = time.perf_counter()
    text = ""
    audio = bytearray()
    sr = None
    first_audio = None
    tts_chunks = 0
    voices = None
    tts_state = None
    bot_end = False
    tts_end = False
    errors = []
    notices = []
    async with websockets.connect(URI, max_size=None) as ws:
        for _ in range(10):
            msg = json.loads(await asyncio.wait_for(ws.recv(), 20))
            if msg.get("type") == "voices":
                voices = msg
            elif msg.get("type") == "tts_state":
                tts_state = msg
            if voices and tts_state:
                break
        await ws.send(json.dumps({"type": "set_tts", "enabled": True}))
        await ws.send(json.dumps({"type": "set_voice", "id": "Aarav"}))
        await ws.send(json.dumps({"type": "reset"}))
        await ws.send(json.dumps({"type": "user_text", "text": "hi bhai, ek chhota jawab do."}))
        while not (bot_end and tts_end):
            msg = json.loads(await asyncio.wait_for(ws.recv(), 180))
            kind = msg.get("type")
            if kind == "bot_token":
                text += msg.get("text", "")
            elif kind == "tts_audio":
                if first_audio is None:
                    first_audio = time.perf_counter() - start
                sr = msg.get("sr") or sr
                audio.extend(base64.b64decode(msg.get("pcm", "")))
                tts_chunks += 1
            elif kind == "tts_audio_end":
                tts_end = True
            elif kind == "bot_end":
                bot_end = True
            elif kind == "error":
                errors.append(msg.get("text", ""))
            elif kind == "notice":
                notices.append(msg.get("text", ""))
        elapsed = time.perf_counter() - start
        print(json.dumps({
            "voices": [v["label"] for v in voices.get("voices", [])] if voices else [],
            "tts_enabled": tts_state.get("enabled") if tts_state else None,
            "reply": text[:200],
            "first_audio_s": round(first_audio or 0, 2),
            "tts_chunks": tts_chunks,
            "audio_bytes": len(audio),
            "sample_rate": sr,
            "audio_s": round(len(audio) / 2 / sr, 2) if sr else None,
            "elapsed_s": round(elapsed, 2),
            "rtf": round(elapsed / (len(audio) / 2 / sr), 2) if sr and audio else None,
            "notices": notices,
            "errors": errors,
        }, ensure_ascii=False))


asyncio.run(main())
