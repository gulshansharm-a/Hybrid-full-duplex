import asyncio
import json
import ssl
import websockets

url = "wss://miracle-united-themselves-sarah.trycloudflare.com/ws/converse?key=definitely-wrong-key"

async def main():
    try:
        async with websockets.connect(url, open_timeout=15) as ws:
            await ws.send(json.dumps({"type": "session.start", "language": "hi", "mode": "latency", "voice": "plain"}))
            await asyncio.sleep(2)
    except websockets.exceptions.ConnectionClosed as exc:
        print("close", exc.code, exc.reason)
    except Exception as exc:
        print("error", type(exc).__name__, str(exc)[:200])

asyncio.run(main())
