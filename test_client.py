import asyncio
import base64
import json
import os
import sys

import soundfile as sf
import websockets

WS = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:9000/ws/converse"
WAV = sys.argv[2] if len(sys.argv) > 2 else "/root/voice-agent/test_hi.wav"
LANG = sys.argv[3] if len(sys.argv) > 3 else "hi"
KEY = sys.argv[4] if len(sys.argv) > 4 else os.getenv("AGENT_API_KEY", "")
if KEY:
    WS += ("&" if "?" in WS else "?") + "key=" + KEY


async def main():
    audio, sr = sf.read(WAV, dtype="int16", always_2d=True)
    if sr != 16000:
        raise SystemExit(f"expected 16k wav, got {sr}")
    pcm = audio[:, 0].tobytes()
    async with websockets.connect(WS, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": LANG, "mode": "latency", "voice": "plain"}))
        async def receiver():
            async for raw in ws:
                print(raw, flush=True)
        r = asyncio.create_task(receiver())
        for i in range(0, len(pcm), 640):
            frame = pcm[i:i + 640]
            if len(frame) < 640:
                frame += b"\x00" * (640 - len(frame))
            await ws.send(frame)
            await asyncio.sleep(0.02)
        await ws.send(json.dumps({"type": "input.commit"}))
        await asyncio.sleep(45)
        r.cancel()


asyncio.run(main())
