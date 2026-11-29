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
                        msg = json.loads(raw)
                        events.append((msg.get("type"), msg.get("text", ""), msg.get("stable", "")))
                    except Exception:
                        pass
            except asyncio.CancelledError:
                pass

        reader = asyncio.create_task(receiver())
        for _ in range(20):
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
        await asyncio.sleep(1.5)
        await ws.send(json.dumps({"type": "input.commit"}))
        await asyncio.sleep(6)
        reader.cancel()

    print("EVENTS")
    for ev in events:
        print(ev)
    types = [e[0] for e in events]
    print("DRAFT_STARTED", "draft.start" in types)
    print("DRAFT_BEFORE_FINAL", "draft.start" in types and "asr.final" in types and types.index("draft.start") < types.index("asr.final"))
    print("DRAFT_UPDATES", types.count("response.draft"))
    print("CANCELS", types.count("tts.cancelled"))

asyncio.run(main())
