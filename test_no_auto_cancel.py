import asyncio
import json

import soundfile as sf
import websockets

key = open("/root/voice-agent/.secrets/agent_api_key", encoding="utf-8").read().strip()
url = "ws://127.0.0.1:9000/ws/converse?key=" + key
silence = b"\x00" * 640

async def main():
    events = []
    async with websockets.connect(url, max_size=None, open_timeout=10) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": "hi", "mode": "latency", "voice": "plain"}))

        async def receiver():
            try:
                async for raw in ws:
                    try:
                        events.append(json.loads(raw).get("type", "unknown"))
                    except Exception:
                        pass
            except asyncio.CancelledError:
                pass

        reader = asyncio.create_task(receiver())
        for _ in range(30):
            await ws.send(silence)
            await asyncio.sleep(0.02)
        audio, sr = sf.read("/root/voice-agent/test_hi.wav", dtype="int16", always_2d=True)
        pcm = audio[:, 0].tobytes()
        for i in range(0, len(pcm), 640):
            frame = pcm[i:i + 640]
            if len(frame) < 640:
                frame += b"\x00" * (640 - len(frame))
            await ws.send(frame)
            await asyncio.sleep(0.02)
        await ws.send(json.dumps({"type": "input.commit"}))
        await asyncio.sleep(3)
        for _ in range(120):
            await ws.send(silence)
            await asyncio.sleep(0.02)
        await asyncio.sleep(2)
        reader.cancel()
    print("EVENTS", [e for e in events if e != "tts.audio"])
    print("TTS_CANCELLED", events.count("tts.cancelled"))
    print("TTS_END", events.count("tts.end"))

asyncio.run(main())
