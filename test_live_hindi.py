"""Optional GPU smoke test with all three VANI services already running."""

import asyncio
import json
import os
import subprocess

import httpx
import websockets


async def main() -> None:
    maya = os.getenv("MAYA_HTTP", "http://127.0.0.1:8080")
    uri = os.getenv("VANI_WS", "ws://127.0.0.1:9000/ws/converse")
    text = os.getenv("VANI_TEXT", "नमस्ते, आप कैसे हैं?")
    async with httpx.AsyncClient(timeout=60) as client:
        speech = await client.post(f"{maya}/v1/audio/speech", json={
            "input": text, "language": "hi",
            "voice": "Ahana", "response_format": "pcm",
        })
        speech.raise_for_status()
    pcm = subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "-",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-",
    ], input=speech.content, capture_output=True, check=True).stdout
    pcm += bytes(32_000 + (-len(pcm) % 640))
    key = os.getenv("AGENT_API_KEY")
    headers = {"x-api-key": key} if key else {}
    async with websockets.connect(uri, additional_headers=headers) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": "hi", "voice": "Ahana"}))
        event = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if event["type"] != "session.ready":
            raise RuntimeError(event.get("message", event["type"]))

        async def feed() -> None:
            for offset in range(0, len(pcm), 640):
                await ws.send(pcm[offset:offset + 640])
                await asyncio.sleep(0.02)

        producer = asyncio.create_task(feed())
        saw_final = False
        final_revision = None
        reply_id = None
        reply_text = None
        audio_replies = set()
        asr_revisions = set()
        model_revisions = set()
        live_contexts = set()
        applied = []
        try:
            async with asyncio.timeout(90):
                while not (saw_final and live_contexts and applied
                           and reply_id in audio_replies and reply_text is not None):
                    event = json.loads(await ws.recv())
                    match event["type"]:
                        case "error":
                            raise RuntimeError(event.get("message", "unexpected server error"))
                        case "asr.final":
                            saw_final |= bool(event.get("text"))
                            if event.get("text"):
                                asr_revisions.add(event["revision"])
                                final_revision = event["revision"]
                        case "asr.partial":
                            asr_revisions.add(event["revision"])
                        case "decision.context":
                            live_contexts.add(event["revision"])
                            assert "current_time_ms" in event["context"]
                            assert "state" in event["context"] and "timeline" in event["context"]
                        case "decision.input":
                            model_revisions.add(event["revision"])
                        case "decision":
                            if event["status"] == "applied":
                                applied.append(event["action"])
                            print(f"Revision {event['revision']}: {event['action']} ({event['status']})", flush=True)
                        case "response.start" if event.get("action") in ("REPLY", "INTERRUPT"):
                            reply_id = event["reply_id"]
                        case "response.text":
                            reply_text = event.get("text", "")
                            print(f"Reply ({len(reply_text)} chars): {reply_text}", flush=True)
                        case "tts.audio" if event.get("label") == "final" and event.get("audio"):
                            audio_replies.add(event["reply_id"])
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
    print(f"Live Hindi smoke passed: {len(asr_revisions)} ASR revisions, "
          f"{len(model_revisions)} Gemma decisions, {len(live_contexts)} live contexts, "
          f"actions {applied}, reply {reply_text!r}, matching Maya audio.")


if __name__ == "__main__":
    asyncio.run(main())
